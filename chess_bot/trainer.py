"""Continual learning trainer: ReplayBuffer, Self-Play, Human-Game Learning & Evaluation."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import random
import threading
import time
from typing import Any
import uuid

import chess
import chess.pgn
import numpy as np
import torch
import torch.nn.functional as F

from .baseline import choose_baseline_move, material_balance
from .coach import TeacherCoach
from .config import BotConfig
from .encoding import NUM_ACTIONS, board_to_planes, move_to_action
from .mcts import MCTS
from .model import ChessResNet


@dataclass
class ReplaySample:
    state: np.ndarray          # float16 (18, 8, 8)
    actions: np.ndarray        # int16 (K,)
    probs: np.ndarray          # float32 (K,)
    value: float               # float in [-1, 1]


class ReplayBuffer:
    """Memory-efficient ring buffer storing sparse policy targets and board planes."""

    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self.buffer: deque[ReplaySample] = deque(maxlen=capacity)

    def __len__(self) -> int:
        return len(self.buffer)

    def add_dense(self, state: np.ndarray, pi: np.ndarray, value: float) -> None:
        nz = np.nonzero(pi > 1e-6)[0]
        if len(nz) == 0:
            return
        probs = pi[nz].astype(np.float32)
        probs = probs / probs.sum()
        self.buffer.append(
            ReplaySample(
                state=state.astype(np.float16),
                actions=nz.astype(np.int16),
                probs=probs,
                value=float(value),
            )
        )

    def sample_batch(
        self, batch_size: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n = min(batch_size, len(self.buffer))
        samples = random.sample(self.buffer, n)

        states = np.stack([s.state for s in samples]).astype(np.float32)
        policies = np.zeros((n, NUM_ACTIONS), dtype=np.float32)
        values = np.empty(n, dtype=np.float32)

        for i, s in enumerate(samples):
            policies[i, s.actions] = s.probs
            values[i] = s.value

        return (
            torch.from_numpy(states),
            torch.from_numpy(policies),
            torch.from_numpy(values),
        )

    def save(self, path: Path) -> None:
        if not self.buffer:
            return
        states = np.stack([s.state for s in self.buffer])
        values = np.array([s.value for s in self.buffer], dtype=np.float32)
        lengths = np.array([len(s.actions) for s in self.buffer], dtype=np.int16)
        flat_actions = np.concatenate([s.actions for s in self.buffer])
        flat_probs = np.concatenate([s.probs for s in self.buffer])
        np.savez_compressed(
            path.with_suffix(".npz"),
            states=states,
            values=values,
            lengths=lengths,
            flat_actions=flat_actions,
            flat_probs=flat_probs,
        )

    def load(self, path: Path) -> int:
        npz_path = path.with_suffix(".npz")
        if not npz_path.exists():
            return 0
        data = np.load(npz_path)
        states = data["states"]
        values = data["values"]
        lengths = data["lengths"]
        flat_actions = data["flat_actions"]
        flat_probs = data["flat_probs"]

        self.buffer.clear()
        offset = 0
        for i in range(len(values)):
            k = int(lengths[i])
            self.buffer.append(
                ReplaySample(
                    state=states[i],
                    actions=flat_actions[offset : offset + k],
                    probs=flat_probs[offset : offset + k],
                    value=float(values[i]),
                )
            )
            offset += k
        return len(self.buffer)


def board_to_pgn(
    moves: list[chess.Move],
    white_name: str,
    black_name: str,
    result: str,
    start_fen: str = chess.STARTING_FEN,
) -> str:
    game = chess.pgn.Game()
    game.headers["Event"] = "TrainingChestBot Continual Learning"
    game.headers["Date"] = datetime.now(timezone.utc).strftime("%Y.%m.%d")
    game.headers["White"] = white_name
    game.headers["Black"] = black_name
    game.headers["Result"] = result
    if start_fen != chess.STARTING_FEN:
        game.setup(chess.Board(start_fen))

    node = game
    for mv in moves:
        node = node.add_variation(mv)
    exporter = chess.pgn.StringExporter(headers=True, variations=False, comments=False)
    return game.accept(exporter)


class ChessBotTrainer:
    """Manages the AlphaZero-mini model, replay buffer, self-play loop, and human-game learning."""

    def __init__(self, config: BotConfig | None = None) -> None:
        self.config = config or BotConfig()
        self.config.ensure_dirs()

        self._lock = threading.RLock()
        self.train_device = self.config.device
        # Single-board MCTS inference is lower latency on CPU for small CNNs
        self.infer_device = "cpu"

        self.model = ChessResNet(
            input_planes=self.config.input_planes,
            channels=self.config.channels,
            num_res_blocks=self.config.num_res_blocks,
        ).to(self.train_device)

        self.infer_model = ChessResNet(
            input_planes=self.config.input_planes,
            channels=self.config.channels,
            num_res_blocks=self.config.num_res_blocks,
        ).to(self.infer_device)
        self.infer_model.eval()

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )
        self.replay = ReplayBuffer(capacity=self.config.replay_capacity)
        self.coach = TeacherCoach(
            stockfish_path=self.config.stockfish_path,
            time_limit=self.config.coach_time_limit,
        )

        self.generation: int = 0
        self.total_games: int = 0
        self.selfplay_games: int = 0
        self.human_games: int = 0
        self.total_train_steps: int = 0
        self.elo_estimate: float = self.config.initial_elo
        self.baseline_win_rate: float | None = None
        self.eval_tier_label: str = "Tier 1 (~600 Elo)"
        self.history: list[dict[str, Any]] = []
        self.recent_games: list[dict[str, Any]] = []
        self.knowledge_book: dict[str, dict[str, Any]] = {}
        self._review_cache: dict[str, dict[str, Any]] = {}

        # Background self-play thread controls
        self._bg_thread: threading.Thread | None = None
        self._bg_stop = threading.Event()
        self.is_training: bool = False
        self.training_status_msg: str = "Idle"
        self.target_selfplay_games: int | None = None
        self.session_games_done: int = 0

        self._load_state()
        self._sync_infer_model()

    def _sync_infer_model(self) -> None:
        with self._lock:
            cpu_state = {k: v.detach().cpu() for k, v in self.model.state_dict().items()}
            self.infer_model.load_state_dict(cpu_state)
            self.infer_model.eval()

    def _latest_ckpt_path(self) -> Path:
        return self.config.checkpoint_dir / "latest.pt"

    def _load_state(self) -> None:
        ckpt_path = self._latest_ckpt_path()
        if ckpt_path.exists():
            ckpt = torch.load(ckpt_path, map_location=self.train_device, weights_only=False)
            self.model.load_state_dict(ckpt["model_state_dict"])
            if "optimizer_state_dict" in ckpt:
                self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            self.generation = int(ckpt.get("generation", 0))
            self.total_games = int(ckpt.get("total_games", 0))
            self.selfplay_games = int(ckpt.get("selfplay_games", 0))
            self.human_games = int(ckpt.get("human_games", 0))
            self.total_train_steps = int(ckpt.get("total_train_steps", 0))
            self.elo_estimate = float(ckpt.get("elo_estimate", self.config.initial_elo))
            self.baseline_win_rate = ckpt.get("baseline_win_rate")

        self.replay.load(self.config.replay_path)

        if self.config.metrics_path.exists():
            try:
                data = json.loads(self.config.metrics_path.read_text(encoding="utf-8"))
                self.history = data.get("history", [])
                self.recent_games = data.get("recent_games", [])
                if "elo_estimate" in data:
                    self.elo_estimate = float(data["elo_estimate"])
                if "baseline_win_rate" in data:
                    self.baseline_win_rate = data["baseline_win_rate"]
            except Exception:
                pass

        if self.config.knowledge_path.exists():
            try:
                kb = json.loads(self.config.knowledge_path.read_text(encoding="utf-8"))
                if isinstance(kb, dict):
                    self.knowledge_book = kb
            except Exception:
                self.knowledge_book = {}

    def save_state(self, save_replay: bool = True) -> None:
        with self._lock:
            ckpt = {
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "generation": self.generation,
                "total_games": self.total_games,
                "selfplay_games": self.selfplay_games,
                "human_games": self.human_games,
                "total_train_steps": self.total_train_steps,
                "elo_estimate": self.elo_estimate,
                "baseline_win_rate": self.baseline_win_rate,
            }
            torch.save(ckpt, self._latest_ckpt_path())
            if save_replay:
                self.replay.save(self.config.replay_path)
            metrics = {
                "generation": self.generation,
                "total_games": self.total_games,
                "selfplay_games": self.selfplay_games,
                "human_games": self.human_games,
                "total_positions": len(self.replay),
                "memory_count": len(self.knowledge_book),
                "tactical_skill": min(100, round(self._tactical_weight() / 0.55 * 100)),
                "total_train_steps": self.total_train_steps,
                "elo_estimate": round(self.elo_estimate, 1),
                "baseline_win_rate": self.baseline_win_rate,
                "eval_tier": self.eval_tier_label,
                "history": self.history[-500:],
                "recent_games": self.recent_games[-30:],
            }
            self.config.metrics_path.write_text(
                json.dumps(metrics, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            self.config.knowledge_path.write_text(
                json.dumps(self.knowledge_book, ensure_ascii=False),
                encoding="utf-8",
            )

    def _tactical_weight(self) -> float:
        """Progressively ramp MCTS tactical awareness from 0.0 (Gen 0) to 0.55 (Gen 20+)."""
        return min(0.55, 0.55 * (self.generation / 20.0))

    def lookup_book_move(self, board: chess.Board) -> tuple[chess.Move | None, dict[str, Any] | None]:
        """Look up an exact learned trap-counter or opening move from `knowledge_book`."""
        with self._lock:
            entry = self.knowledge_book.get(board.epd())
            if not entry:
                return None, None
            try:
                mv = chess.Move.from_uci(entry["uci"])
            except Exception:
                return None, None
            if mv not in board.legal_moves:
                return None, None
            return mv, dict(entry)

    def _store_knowledge_entries(self, updates: list[tuple[str, dict[str, Any]]]) -> int:
        if not updates:
            return 0
        added = 0
        with self._lock:
            for epd, payload in updates:
                if epd not in self.knowledge_book:
                    added += 1
                self.knowledge_book[epd] = payload
            overflow = len(self.knowledge_book) - self.config.max_knowledge_entries
            if overflow > 0:
                for old_key in list(self.knowledge_book.keys())[:overflow]:
                    del self.knowledge_book[old_key]
        return added

    def make_mcts(self) -> MCTS:
        return MCTS(
            model=self.infer_model,
            device=self.infer_device,
            c_puct=self.config.c_puct,
            dirichlet_alpha=self.config.dirichlet_alpha,
            dirichlet_epsilon=self.config.dirichlet_epsilon,
            tactical_weight=self._tactical_weight(),
        )

    def select_move(
        self,
        board: chess.Board,
        num_simulations: int | None = None,
        temperature: float = 0.0,
        root_node: Any | None = None,
    ) -> dict[str, Any]:
        """Run MCTS using the latest synced inference model + recalled KnowledgeBook memory."""
        sims = num_simulations or self.config.mcts_sims_play
        mcts = self.make_mcts()
        book_mv, book_info = self.lookup_book_move(board)
        res = mcts.search(
            board,
            num_simulations=sims,
            temperature=temperature,
            add_dirichlet=False,
            root_node=root_node,
            book_move=book_mv,
        )
        res["memory_recalled"] = bool(res.get("used_book"))
        res["memory_info"] = book_info if res.get("used_book") else None
        return res

    def _run_gradient_steps(self, num_steps: int) -> dict[str, float]:
        if len(self.replay) < 8:
            return {"policy_loss": 0.0, "value_loss": 0.0, "total_loss": 0.0}

        with self._lock:
            self.model.train()
            p_losses: list[float] = []
            v_losses: list[float] = []
            t_losses: list[float] = []

            for _ in range(num_steps):
                states, target_pis, target_vs = self.replay.sample_batch(self.config.batch_size)
                states = states.to(self.train_device)
                target_pis = target_pis.to(self.train_device)
                target_vs = target_vs.to(self.train_device)

                logits, pred_vs = self.model(states)
                log_probs = F.log_softmax(logits, dim=1)
                policy_loss = -(target_pis * log_probs).sum(dim=1).mean()
                value_loss = F.mse_loss(pred_vs.squeeze(-1), target_vs)
                loss = policy_loss + value_loss

                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip_norm)
                self.optimizer.step()

                p_losses.append(float(policy_loss.item()))
                v_losses.append(float(value_loss.item()))
                t_losses.append(float(loss.item()))
                self.total_train_steps += 1

            self.model.eval()
            self._sync_infer_model()

        return {
            "policy_loss": round(sum(p_losses) / len(p_losses), 4),
            "value_loss": round(sum(v_losses) / len(v_losses), 4),
            "total_loss": round(sum(t_losses) / len(t_losses), 4),
        }

    def _coach_review_game(
        self,
        moves: list[chess.Move],
        planes_list: list[np.ndarray],
        pis_list: list[np.ndarray | None],
        white_z: float,
        focus_color: chess.Color | None = None,
        start_fen: str = chess.STARTING_FEN,
        record_memory: bool = True,
    ) -> tuple[list[tuple[np.ndarray, np.ndarray, float]], int, list[tuple[str, dict[str, Any]]], list[str]]:
        """Use coach to grade moves, create training targets, and extract KnowledgeBook memories."""
        n = len(moves)
        if n == 0:
            return [], 0, [], []

        candidate_indices = list(range(n))
        b = chess.Board(start_fen)
        turns: list[chess.Color] = []
        for mv in moves:
            turns.append(b.turn)
            b.push(mv)

        if focus_color is not None:
            focused = [i for i in candidate_indices if turns[i] == focus_color]
            if focused:
                candidate_indices = focused

        max_pos = self.config.coach_max_positions_per_game
        if len(candidate_indices) > max_pos:
            step_idxs = np.linspace(0, len(candidate_indices) - 1, max_pos, dtype=int)
            selected = {candidate_indices[int(k)] for k in step_idxs}
        else:
            selected = set(candidate_indices)

        reviewed: list[tuple[np.ndarray, np.ndarray, float]] = []
        book_updates: list[tuple[str, dict[str, Any]]] = []
        lessons: list[str] = []
        blunders_fixed = 0
        b = chess.Board(start_fen)
        for i, mv in enumerate(moves):
            if i in selected:
                ev = self.coach.evaluate_position(b, played_move=mv, multipv=3)
                z_outcome = white_z if b.turn == chess.WHITE else -white_z
                blended_v = 0.80 * ev["value"] + 0.20 * z_outcome
                pi_mcts = pis_list[i]
                if pi_mcts is not None:
                    blended_pi = 0.90 * ev["pi"] + 0.10 * pi_mcts
                else:
                    blended_pi = ev["pi"]

                reviewed.append((planes_list[i], blended_pi, blended_v))
                best_mv: chess.Move = ev["best_move"]
                best_san = b.san(best_mv)
                played_san = b.san(mv)

                if ev["is_blunder"]:
                    blunders_fixed += 1
                    reviewed.append((planes_list[i], ev["pi"], ev["value"]))
                    reviewed.append((planes_list[i], ev["pi"], ev["value"]))
                    if record_memory:
                        book_updates.append(
                            (
                                b.epd(),
                                {
                                    "uci": best_mv.uci(),
                                    "san": best_san,
                                    "reason": "blunder_fix",
                                    "gen": self.generation + 1,
                                },
                            )
                        )
                    if len(lessons) < 3:
                        move_num = (i // 2) + 1
                        dots = "." if b.turn == chess.WHITE else "..."
                        lessons.append(f"{move_num}{dots}{played_san}? -> {best_san}")
                elif record_memory and i < 12:
                    book_updates.append(
                        (
                            b.epd(),
                            {
                                "uci": best_mv.uci(),
                                "san": best_san,
                                "reason": "opening",
                                "gen": self.generation + 1,
                            },
                        )
                    )
            b.push(mv)

        return reviewed, blunders_fixed, book_updates, lessons

    def play_selfplay_game(
        self,
        num_simulations: int | None = None,
        mode: str | None = None,
        sparring_skill: int | None = None,
    ) -> dict[str, Any]:
        """Play one training game (coach, sparring vs Stockfish, or pure self-play) and train."""
        sims = num_simulations or self.config.mcts_sims_selfplay
        active_mode = mode or self.config.training_mode
        skill = self.config.sparring_skill_level if sparring_skill is None else sparring_skill
        mcts = self.make_mcts()
        board = chess.Board()

        bot_sparring_color = chess.WHITE if (self.total_games % 2 == 0) else chess.BLACK
        planes_list: list[np.ndarray] = []
        pis_list: list[np.ndarray | None] = []
        turns_list: list[chess.Color] = []
        moves: list[chess.Move] = []

        ply = 0
        reuse_root = None
        outcome: chess.Outcome | None = None
        draw_term: str | None = None
        while ply < self.config.max_game_plies:
            outcome = board.outcome(claim_draw=False)
            if outcome is not None:
                break
            if board.is_repetition(3):
                draw_term = "threefold_repetition"
                break
            if board.is_fifty_moves():
                draw_term = "fifty_moves"
                break
            planes = board_to_planes(board)
            turns_list.append(board.turn)
            planes_list.append(planes)

            if active_mode == "sparring" and board.turn != bot_sparring_color:
                mv = self.coach.choose_sparring_move(board, skill_level=skill)
                pi = np.zeros(NUM_ACTIONS, dtype=np.float32)
                pi[move_to_action(mv, board.turn)] = 1.0
                pis_list.append(pi)
                reuse_root = MCTS.advance_root(reuse_root, mv)
            else:
                if ply < self.config.temp_threshold_plies:
                    temp = 1.0
                elif ply < 60:
                    temp = 0.30
                else:
                    temp = 0.15
                res = mcts.search(
                    board,
                    num_simulations=sims,
                    temperature=temp,
                    add_dirichlet=True,
                    root_node=reuse_root,
                    avoid_repetition=True,
                )
                pis_list.append(res["pi"])
                mv = res["move"]
                reuse_root = MCTS.advance_root(res["root_node"], mv)

            moves.append(mv)
            board.push(mv)
            ply += 1

        if outcome is None:
            outcome = board.outcome(claim_draw=False)
        if outcome is not None:
            if outcome.winner is None:
                white_z = 0.0
                result_str = "1/2-1/2"
            elif outcome.winner == chess.WHITE:
                white_z = 1.0
                result_str = "1-0"
            else:
                white_z = -1.0
                result_str = "0-1"
            termination = outcome.termination.name.lower()
        elif draw_term is not None:
            white_z = 0.0
            result_str = "1/2-1/2"
            termination = draw_term
        else:
            diff = material_balance(board, chess.WHITE)
            white_z = float(np.tanh(diff / 8.0) * 0.6)
            result_str = "1/2-1/2"
            termination = "ply_cap_adjudicated"

        blunders_fixed = 0
        memories_added = 0
        coach_samples: list[tuple[np.ndarray, np.ndarray, float]] = []
        book_updates: list[tuple[str, dict[str, Any]]] = []
        if active_mode in ("coach", "sparring"):
            focus = bot_sparring_color if active_mode == "sparring" else None
            coach_samples, blunders_fixed, book_updates, _ = self._coach_review_game(
                moves=moves,
                planes_list=planes_list,
                pis_list=pis_list,
                white_z=white_z,
                focus_color=focus,
                record_memory=True,
            )
            memories_added = self._store_knowledge_entries(book_updates[:8])

        with self._lock:
            is_threefold = draw_term == "threefold_repetition" or (
                outcome is not None
                and outcome.termination == chess.Termination.FIVEFOLD_REPETITION
            )
            if active_mode == "selfplay":
                for planes, pi, turn in zip(planes_list, pis_list, turns_list):
                    if pi is not None:
                        if is_threefold:
                            z = -self.config.repetition_contempt
                        else:
                            z = white_z if turn == chess.WHITE else -white_z
                        self.replay.add_dense(planes, pi, z)
            else:
                # Coach/sparring modes only train on clean coach-evaluated samples
                for c_planes, c_pi, c_v in coach_samples:
                    self.replay.add_dense(c_planes, c_pi, c_v)

        steps = self.config.train_steps_per_selfplay_game
        losses = self._run_gradient_steps(steps)

        with self._lock:
            self.generation += 1
            self.total_games += 1
            self.selfplay_games += 1

            if self.total_games % self.config.eval_interval_games == 0:
                self._evaluate_vs_baseline_unlocked()

            game_id = f"sp_{self.total_games}_{uuid.uuid4().hex[:6]}"
            if active_mode == "sparring":
                w_name = f"Bot Gen-{self.generation - 1}" if bot_sparring_color == chess.WHITE else f"Coach (Lv{skill})"
                b_name = f"Bot Gen-{self.generation - 1}" if bot_sparring_color == chess.BLACK else f"Coach (Lv{skill})"
            else:
                w_name = f"Bot Gen-{self.generation - 1}"
                b_name = f"Bot Gen-{self.generation - 1}"

            pgn = board_to_pgn(
                moves,
                white_name=w_name,
                black_name=b_name,
                result=result_str,
            )
            now_iso = datetime.now(timezone.utc).isoformat()

            record = {
                "generation": self.generation,
                "total_games": self.total_games,
                "source": active_mode,
                "policy_loss": losses["policy_loss"],
                "value_loss": losses["value_loss"],
                "total_loss": losses["total_loss"],
                "game_result": result_str,
                "termination": termination,
                "plies": ply,
                "blunders_fixed": blunders_fixed,
                "coach_backend": self.coach.backend_name if active_mode != "selfplay" else None,
                "elo_estimate": round(self.elo_estimate, 1),
                "baseline_win_rate": self.baseline_win_rate,
                "eval_tier": self.eval_tier_label,
                "timestamp": now_iso,
            }
            self.history.append(record)
            self.recent_games.append(
                {
                    "game_id": game_id,
                    "source": active_mode,
                    "white": w_name,
                    "black": b_name,
                    "result": result_str,
                    "termination": termination,
                    "plies": ply,
                    "pgn": pgn,
                    "timestamp": now_iso,
                }
            )
            self.history = self.history[-500:]
            self.recent_games = self.recent_games[-30:]

        self.save_state(save_replay=(self.total_games % 5 == 0))
        return record

    def learn_from_human_game(
        self,
        records: list[dict[str, Any]],
        moves: list[chess.Move],
        winner: chess.Color | None,
        human_color: chess.Color,
        termination: str,
        start_fen: str = chess.STARTING_FEN,
    ) -> dict[str, Any]:
        """
        Learn immediately from a completed (or resigned) Human vs Bot game.
        `records` contains entries: {"planes": np.ndarray, "pi": np.ndarray, "turn": chess.Color}.
        """
        if not records:
            raise ValueError("Cannot learn from an empty game with 0 moves.")

        if winner is None:
            white_z = 0.0
            result_str = "1/2-1/2"
        elif winner == chess.WHITE:
            white_z = 1.0
            result_str = "1-0"
        else:
            white_z = -1.0
            result_str = "0-1"

        coach_samples: list[tuple[np.ndarray, np.ndarray, float]] = []
        book_updates: list[tuple[str, dict[str, Any]]] = []
        lessons: list[str] = []
        blunders_fixed = 0
        memories_added = 0
        if self.config.training_mode != "selfplay":
            bot_color = not human_color
            coach_samples, blunders_fixed, book_updates, lessons = self._coach_review_game(
                moves=moves,
                planes_list=[rec["planes"] for rec in records],
                pis_list=[rec["pi"] for rec in records],
                white_z=white_z,
                focus_color=bot_color,
                start_fen=start_fen,
                record_memory=True,
            )
            memories_added = self._store_knowledge_entries(book_updates)

        with self._lock:
            for _ in range(self.config.human_sample_repeat):
                for rec in records:
                    z = white_z if rec["turn"] == chess.WHITE else -white_z
                    self.replay.add_dense(rec["planes"], rec["pi"], z)
            for c_planes, c_pi, c_v in coach_samples:
                self.replay.add_dense(c_planes, c_pi, c_v)

        losses = self._run_gradient_steps(self.config.train_steps_per_human_game)

        with self._lock:
            self.generation += 1
            self.total_games += 1
            self.human_games += 1

            # Update Elo slightly from human game outcome (benchmark anchor ~1000)
            bot_color = not human_color
            if winner is None:
                bot_score = 0.5
            elif winner == bot_color:
                bot_score = 1.0
            else:
                bot_score = 0.0
            expected = 1.0 / (
                1.0 + 10.0 ** ((self.config.human_elo_anchor - self.elo_estimate) / 400.0)
            )
            self.elo_estimate = round(
                max(self.config.min_elo, self.elo_estimate + 32.0 * (bot_score - expected)),
                1,
            )

            white_name = "Human" if human_color == chess.WHITE else f"Bot Gen-{self.generation - 1}"
            black_name = "Human" if human_color == chess.BLACK else f"Bot Gen-{self.generation - 1}"
            pgn = board_to_pgn(
                moves,
                white_name=white_name,
                black_name=black_name,
                result=result_str,
                start_fen=start_fen,
            )
            now_iso = datetime.now(timezone.utc).isoformat()
            game_id = f"hu_{self.total_games}_{uuid.uuid4().hex[:6]}"

            entry = {
                "generation": self.generation,
                "total_games": self.total_games,
                "source": "human",
                "policy_loss": losses["policy_loss"],
                "value_loss": losses["value_loss"],
                "total_loss": losses["total_loss"],
                "game_result": result_str,
                "termination": termination,
                "plies": len(moves),
                "elo_estimate": round(self.elo_estimate, 1),
                "baseline_win_rate": self.baseline_win_rate,
                "eval_tier": self.eval_tier_label,
                "samples_added": len(records) * self.config.human_sample_repeat + len(coach_samples),
                "blunders_fixed": blunders_fixed,
                "memories_added": memories_added,
                "lessons": lessons,
                "coach_backend": self.coach.backend_name if coach_samples else None,
                "timestamp": now_iso,
            }
            self.history.append(entry)
            self.recent_games.append(
                {
                    "game_id": game_id,
                    "source": "human",
                    "white": white_name,
                    "black": black_name,
                    "result": result_str,
                    "termination": termination,
                    "plies": len(moves),
                    "pgn": pgn,
                    "timestamp": now_iso,
                }
            )
            self.history = self.history[-500:]
            self.recent_games = self.recent_games[-30:]

        self.save_state(save_replay=True)
        return entry

    def _evaluate_vs_baseline_unlocked(self) -> float:
        """Play a mini-match against the Elo ladder opponent closest to the bot's rating."""
        mcts = self.make_mcts()
        points = 0.0
        n_games = self.config.eval_games

        if self.elo_estimate < 750.0:
            tier = 1
            opponent_elo = self.config.baseline_elo  # 600
            self.eval_tier_label = "Tier 1 (~600 Elo)"
        elif self.elo_estimate < 1200.0:
            tier = 2
            opponent_elo = 1000.0
            self.eval_tier_label = "Tier 2 (~1000 Elo)"
        else:
            tier = 3
            opponent_elo = 1400.0
            self.eval_tier_label = "Tier 3 (~1400 Elo)"

        for idx in range(n_games):
            bot_color = chess.WHITE if idx % 2 == 0 else chess.BLACK
            board = chess.Board()
            ply = 0
            reuse_root = None
            while not board.is_game_over(claim_draw=True) and ply < 120:
                if board.turn == bot_color:
                    res = mcts.search(
                        board,
                        num_simulations=self.config.eval_mcts_sims,
                        temperature=0.0,
                        add_dirichlet=False,
                        root_node=reuse_root,
                    )
                    mv = res["move"]
                    reuse_root = MCTS.advance_root(res["root_node"], mv)
                else:
                    if tier == 1:
                        mv = choose_baseline_move(board, depth=self.config.baseline_depth, noise=0.05)
                    else:
                        mv = self.coach.choose_ladder_move(board, tier=tier)
                    reuse_root = MCTS.advance_root(reuse_root, mv)
                board.push(mv)
                ply += 1

            outcome = board.outcome(claim_draw=True)
            if outcome is None or outcome.winner is None:
                diff = material_balance(board, bot_color)
                if diff > 2.0:
                    points += 0.7
                elif diff < -2.0:
                    points += 0.3
                else:
                    points += 0.5
            elif outcome.winner == bot_color:
                points += 1.0

        win_rate = round(points / n_games, 3)
        self.baseline_win_rate = win_rate
        expected_per_game = 1.0 / (
            1.0 + 10.0 ** ((opponent_elo - self.elo_estimate) / 400.0)
        )
        delta = 32.0 * (points - n_games * expected_per_game)
        self.elo_estimate = round(max(self.config.min_elo, self.elo_estimate + delta), 1)
        return win_rate

    def run_baseline_evaluation(self) -> dict[str, Any]:
        with self._lock:
            win_rate = self._evaluate_vs_baseline_unlocked()
            elo = self.elo_estimate
            tier_label = self.eval_tier_label
        self.save_state(save_replay=False)
        return {"baseline_win_rate": win_rate, "elo_estimate": elo, "eval_tier": tier_label}

    def learn_from_pgn(self, pgn_text: str, learn: bool = True) -> dict[str, Any]:
        """Parse an imported PGN game, grade every move with the coach, and optionally train on it."""
        game = chess.pgn.read_game(io.StringIO(pgn_text.strip()))
        if game is None:
            raise ValueError("Could not parse PGN text.")

        board = game.board()
        start_fen = board.fen()
        moves = list(game.mainline_moves())
        if not moves:
            raise ValueError("PGN contains no moves.")

        white_name = game.headers.get("White", "Imported White")
        black_name = game.headers.get("Black", "Imported Black")
        result_str = game.headers.get("Result", "*")

        if result_str == "1-0":
            white_z = 1.0
        elif result_str == "0-1":
            white_z = -1.0
        elif result_str == "1/2-1/2":
            white_z = 0.0
        else:
            white_z = 0.0
            outcome = board.copy()
            for mv in moves:
                outcome.push(mv)
            res_out = outcome.outcome(claim_draw=True)
            if res_out is not None and res_out.winner is not None:
                white_z = 1.0 if res_out.winner == chess.WHITE else -1.0
                result_str = "1-0" if white_z > 0 else "0-1"
            else:
                result_str = "*"

        review = self.coach.review_game(moves=moves, start_fen=start_fen, pgn_text=pgn_text.strip())

        if not learn:
            return {
                "game_id": f"review_{uuid.uuid4().hex[:6]}",
                "learned": False,
                "review": review,
                "status": self.get_status(),
            }

        planes_list: list[np.ndarray] = []
        pis_list: list[np.ndarray | None] = []
        turns_list: list[chess.Color] = []
        b = chess.Board(start_fen)
        for mv in moves:
            planes_list.append(board_to_planes(b))
            pi = np.zeros(NUM_ACTIONS, dtype=np.float32)
            pi[move_to_action(mv, b.turn)] = 1.0
            pis_list.append(pi)
            turns_list.append(b.turn)
            b.push(mv)

        coach_samples, blunders_fixed, book_updates, _ = self._coach_review_game(
            moves=moves,
            planes_list=planes_list,
            pis_list=pis_list,
            white_z=white_z,
            record_memory=True,
        )
        self._store_knowledge_entries(book_updates)

        with self._lock:
            for planes, pi, turn in zip(planes_list, pis_list, turns_list):
                if pi is not None:
                    z = white_z if turn == chess.WHITE else -white_z
                    self.replay.add_dense(planes, pi, z)
            for c_planes, c_pi, c_v in coach_samples:
                self.replay.add_dense(c_planes, c_pi, c_v)

        losses = self._run_gradient_steps(self.config.train_steps_per_human_game)

        with self._lock:
            self.generation += 1
            self.total_games += 1
            now_iso = datetime.now(timezone.utc).isoformat()
            game_id = f"pgn_{self.total_games}_{uuid.uuid4().hex[:6]}"
            entry = {
                "generation": self.generation,
                "total_games": self.total_games,
                "source": "imported",
                "policy_loss": losses["policy_loss"],
                "value_loss": losses["value_loss"],
                "total_loss": losses["total_loss"],
                "game_result": result_str,
                "termination": "imported_pgn",
                "plies": len(moves),
                "blunders_fixed": blunders_fixed,
                "coach_backend": self.coach.backend_name,
                "elo_estimate": round(self.elo_estimate, 1),
                "baseline_win_rate": self.baseline_win_rate,
                "timestamp": now_iso,
            }
            self.history.append(entry)
            self.recent_games.append(
                {
                    "game_id": game_id,
                    "source": "imported",
                    "white": white_name,
                    "black": black_name,
                    "result": result_str,
                    "termination": "imported_pgn",
                    "plies": len(moves),
                    "pgn": pgn_text.strip(),
                    "timestamp": now_iso,
                }
            )
            self._review_cache[game_id] = review
            self.history = self.history[-500:]
            self.recent_games = self.recent_games[-30:]

        self.save_state(save_replay=True)
        return {
            "game_id": game_id,
            "learned": True,
            "record": entry,
            "review": review,
            "status": self.get_status(),
        }

    def review_saved_game(self, game_id: str) -> dict[str, Any]:
        """Return or compute a move-by-move review for a saved game in `recent_games`."""
        with self._lock:
            target = next((g for g in self.recent_games if g["game_id"] == game_id), None)
            cached = self._review_cache.get(game_id)
        if target is None:
            raise KeyError(game_id)
        if cached is not None:
            return {"game": target, "review": cached}

        game = chess.pgn.read_game(io.StringIO(target["pgn"]))
        if game is None:
            raise ValueError("Stored PGN could not be parsed.")
        start_fen = game.board().fen()
        moves = list(game.mainline_moves())
        review = self.coach.review_game(moves=moves, start_fen=start_fen, pgn_text=target["pgn"])
        with self._lock:
            self._review_cache[game_id] = review
        return {"game": target, "review": review}

    def start_background_training(
        self,
        num_games: int | None = None,
        sims_per_move: int | None = None,
        mode: str | None = None,
        sparring_skill: int | None = None,
    ) -> bool:
        if self.is_training:
            return False
        if mode is not None:
            self.config.training_mode = mode
        if sparring_skill is not None:
            self.config.sparring_skill_level = sparring_skill
        self._bg_stop.clear()
        self.target_selfplay_games = num_games
        self.session_games_done = 0
        self.is_training = True
        self.training_status_msg = f"Starting {self.config.training_mode} training loop..."

        def _worker() -> None:
            try:
                while not self._bg_stop.is_set():
                    if self.target_selfplay_games is not None and self.session_games_done >= self.target_selfplay_games:
                        break
                    self.training_status_msg = (
                        f"Training game #{self.total_games + 1} (Gen {self.generation}, mode={self.config.training_mode})..."
                    )
                    self.play_selfplay_game(
                        num_simulations=sims_per_move,
                        mode=self.config.training_mode,
                        sparring_skill=self.config.sparring_skill_level,
                    )
                    self.session_games_done += 1
                    last = self.history[-1]
                    fix_note = (
                        f", {last['blunders_fixed']} blunders fixed"
                        if last.get("blunders_fixed")
                        else ""
                    )
                    self.training_status_msg = (
                        f"Learned game #{self.total_games} (Gen {self.generation}, "
                        f"Loss {last['total_loss']:.3f}{fix_note})"
                    )
                    time.sleep(0.05)
            except Exception as exc:
                self.training_status_msg = f"Error: {exc}"
            finally:
                self.is_training = False
                if self._bg_stop.is_set():
                    self.training_status_msg = "Paused by user"
                elif self.target_selfplay_games is not None:
                    self.training_status_msg = f"Completed {self.session_games_done} training games"

        self._bg_thread = threading.Thread(target=_worker, daemon=True, name="selfplay-trainer")
        self._bg_thread.start()
        return True

    def stop_background_training(self) -> None:
        self._bg_stop.set()
        if self._bg_thread is not None and self._bg_thread.is_alive():
            self._bg_thread.join(timeout=2.0)
        self.is_training = False

    def reset(self) -> dict[str, Any]:
        """Reset neural weights, replay buffer, metrics, and persisted checkpoint files."""
        self.stop_background_training()
        with self._lock:
            self.model = ChessResNet(
                input_planes=self.config.input_planes,
                channels=self.config.channels,
                num_res_blocks=self.config.num_res_blocks,
            ).to(self.train_device)
            self.optimizer = torch.optim.AdamW(
                self.model.parameters(),
                lr=self.config.learning_rate,
                weight_decay=self.config.weight_decay,
            )
            self.replay.buffer.clear()
            self.generation = 0
            self.total_games = 0
            self.selfplay_games = 0
            self.human_games = 0
            self.total_train_steps = 0
            self.elo_estimate = self.config.initial_elo
            self.baseline_win_rate = None
            self.history = []
            self.recent_games = []
            self.knowledge_book.clear()
            self._review_cache.clear()
            self.session_games_done = 0
            self.target_selfplay_games = None
            self.training_status_msg = f"Brain reset to Gen 0 (Elo {int(round(self.elo_estimate))})"

            self._latest_ckpt_path().unlink(missing_ok=True)
            self.config.replay_path.with_suffix(".npz").unlink(missing_ok=True)
            self.config.metrics_path.unlink(missing_ok=True)
            self.config.knowledge_path.unlink(missing_ok=True)
            self._sync_infer_model()
        return self.get_status()

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            latest = self.history[-1] if self.history else None
            return {
                "generation": self.generation,
                "total_games": self.total_games,
                "selfplay_games": self.selfplay_games,
                "human_games": self.human_games,
                "total_positions": len(self.replay),
                "memory_count": len(self.knowledge_book),
                "tactical_skill": min(100, round(self._tactical_weight() / 0.55 * 100)),
                "total_train_steps": self.total_train_steps,
                "elo_estimate": round(self.elo_estimate, 1),
                "baseline_win_rate": self.baseline_win_rate,
                "eval_tier": self.eval_tier_label,
                "train_device": self.train_device,
                "infer_device": self.infer_device,
                "is_training": self.is_training,
                "training_status": self.training_status_msg,
                "training_mode": self.config.training_mode,
                "coach_backend": self.coach.backend_name,
                "has_stockfish": self.coach.has_stockfish,
                "session_games_done": self.session_games_done,
                "target_selfplay_games": self.target_selfplay_games,
                "latest_metrics": latest,
            }
