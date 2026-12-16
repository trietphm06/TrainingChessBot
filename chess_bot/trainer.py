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
) -> str:
    game = chess.pgn.Game()
    game.headers["Event"] = "TrainingChestBot Continual Learning"
    game.headers["Date"] = datetime.now(timezone.utc).strftime("%Y.%m.%d")
    game.headers["White"] = white_name
    game.headers["Black"] = black_name
    game.headers["Result"] = result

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

        self.generation: int = 0
        self.total_games: int = 0
        self.selfplay_games: int = 0
        self.human_games: int = 0
        self.total_train_steps: int = 0
        self.elo_estimate: float = self.config.initial_elo
        self.baseline_win_rate: float | None = None
        self.history: list[dict[str, Any]] = []
        self.recent_games: list[dict[str, Any]] = []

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
                "total_train_steps": self.total_train_steps,
                "initial_elo": round(self.config.initial_elo, 1),
                "elo_estimate": round(self.elo_estimate, 1),
                "baseline_win_rate": self.baseline_win_rate,
                "history": self.history[-500:],
                "recent_games": self.recent_games[-30:],
            }
            self.config.metrics_path.write_text(
                json.dumps(metrics, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

    def make_mcts(self) -> MCTS:
        return MCTS(
            model=self.infer_model,
            device=self.infer_device,
            c_puct=self.config.c_puct,
            dirichlet_alpha=self.config.dirichlet_alpha,
            dirichlet_epsilon=self.config.dirichlet_epsilon,
        )

    def select_move(
        self,
        board: chess.Board,
        num_simulations: int | None = None,
        temperature: float = 0.0,
    ) -> dict[str, Any]:
        """Run MCTS using the latest synced inference model."""
        sims = num_simulations or self.config.mcts_sims_play
        mcts = self.make_mcts()
        return mcts.search(board, num_simulations=sims, temperature=temperature, add_dirichlet=False)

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

    def play_selfplay_game(self, num_simulations: int | None = None) -> dict[str, Any]:
        """Play one complete self-play game and train on the resulting experiences."""
        sims = num_simulations or self.config.mcts_sims_selfplay
        mcts = self.make_mcts()
        board = chess.Board()
        trajectory: list[tuple[np.ndarray, np.ndarray, chess.Color]] = []
        moves: list[chess.Move] = []

        ply = 0
        while not board.is_game_over(claim_draw=True) and ply < self.config.max_game_plies:
            temp = 1.0 if ply < self.config.temp_threshold_plies else 0.05
            res = mcts.search(
                board,
                num_simulations=sims,
                temperature=temp,
                add_dirichlet=True,
            )
            planes = board_to_planes(board)
            trajectory.append((planes, res["pi"], board.turn))
            mv = res["move"]
            moves.append(mv)
            board.push(mv)
            ply += 1

        outcome = board.outcome(claim_draw=True)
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
        else:
            # Soft adjudication if ply cap reached so early networks learn material advantage
            diff = material_balance(board, chess.WHITE)
            white_z = float(np.tanh(diff / 8.0) * 0.6)
            result_str = "1/2-1/2"
            termination = "ply_cap_adjudicated"

        with self._lock:
            for planes, pi, turn in trajectory:
                z = white_z if turn == chess.WHITE else -white_z
                self.replay.add_dense(planes, pi, z)

        losses = self._run_gradient_steps(self.config.train_steps_per_selfplay_game)

        with self._lock:
            self.generation += 1
            self.total_games += 1
            self.selfplay_games += 1

            # Periodic benchmark against depth-1 baseline to track real chess skill
            if self.total_games % self.config.eval_interval_games == 0:
                self._evaluate_vs_baseline_unlocked()

            game_id = f"sp_{self.total_games}_{uuid.uuid4().hex[:6]}"
            pgn = board_to_pgn(
                moves,
                white_name=f"Bot Gen-{self.generation - 1}",
                black_name=f"Bot Gen-{self.generation - 1}",
                result=result_str,
            )
            now_iso = datetime.now(timezone.utc).isoformat()

            record = {
                "generation": self.generation,
                "total_games": self.total_games,
                "source": "selfplay",
                "policy_loss": losses["policy_loss"],
                "value_loss": losses["value_loss"],
                "total_loss": losses["total_loss"],
                "game_result": result_str,
                "termination": termination,
                "plies": ply,
                "elo_estimate": round(self.elo_estimate, 1),
                "baseline_win_rate": self.baseline_win_rate,
                "timestamp": now_iso,
            }
            self.history.append(record)
            self.recent_games.append(
                {
                    "game_id": game_id,
                    "source": "selfplay",
                    "white": f"Bot Gen-{self.generation - 1}",
                    "black": f"Bot Gen-{self.generation - 1}",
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

        with self._lock:
            for _ in range(self.config.human_sample_repeat):
                for rec in records:
                    z = white_z if rec["turn"] == chess.WHITE else -white_z
                    self.replay.add_dense(rec["planes"], rec["pi"], z)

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
            pgn = board_to_pgn(moves, white_name=white_name, black_name=black_name, result=result_str)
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
                "samples_added": len(records) * self.config.human_sample_repeat,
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
        """Play a mini-match against the depth-1 material baseline to measure win rate & Elo."""
        mcts = self.make_mcts()
        points = 0.0
        n_games = self.config.eval_games

        for idx in range(n_games):
            bot_color = chess.WHITE if idx % 2 == 0 else chess.BLACK
            board = chess.Board()
            ply = 0
            while not board.is_game_over(claim_draw=True) and ply < 120:
                if board.turn == bot_color:
                    res = mcts.search(
                        board,
                        num_simulations=self.config.eval_mcts_sims,
                        temperature=0.0,
                        add_dirichlet=False,
                    )
                    mv = res["move"]
                else:
                    mv = choose_baseline_move(board, depth=self.config.baseline_depth, noise=0.05)
                board.push(mv)
                ply += 1

            outcome = board.outcome(claim_draw=True)
            if outcome is None or outcome.winner is None:
                # Slight credit if ahead in material, else draw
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
        # Match Elo update against depth-1 material baseline
        expected_per_game = 1.0 / (
            1.0 + 10.0 ** ((self.config.baseline_elo - self.elo_estimate) / 400.0)
        )
        delta = 32.0 * (points - n_games * expected_per_game)
        self.elo_estimate = round(max(self.config.min_elo, self.elo_estimate + delta), 1)
        return win_rate

    def run_baseline_evaluation(self) -> dict[str, Any]:
        with self._lock:
            win_rate = self._evaluate_vs_baseline_unlocked()
            elo = self.elo_estimate
        self.save_state(save_replay=False)
        return {"baseline_win_rate": win_rate, "elo_estimate": elo}

    def start_background_training(
        self,
        num_games: int | None = None,
        sims_per_move: int | None = None,
    ) -> bool:
        if self.is_training:
            return False
        self._bg_stop.clear()
        self.target_selfplay_games = num_games
        self.session_games_done = 0
        self.is_training = True
        self.training_status_msg = "Starting self-play loop..."

        def _worker() -> None:
            try:
                while not self._bg_stop.is_set():
                    if self.target_selfplay_games is not None and self.session_games_done >= self.target_selfplay_games:
                        break
                    self.training_status_msg = (
                        f"Playing self-play game #{self.total_games + 1} (Gen {self.generation})..."
                    )
                    self.play_selfplay_game(num_simulations=sims_per_move)
                    self.session_games_done += 1
                    self.training_status_msg = (
                        f"Learned game #{self.total_games} (Gen {self.generation}, "
                        f"Loss {self.history[-1]['total_loss']:.3f})"
                    )
                    time.sleep(0.05)
            except Exception as exc:
                self.training_status_msg = f"Error: {exc}"
            finally:
                self.is_training = False
                if self._bg_stop.is_set():
                    self.training_status_msg = "Paused by user"
                elif self.target_selfplay_games is not None:
                    self.training_status_msg = f"Completed {self.session_games_done} self-play games"

        self._bg_thread = threading.Thread(target=_worker, daemon=True, name="selfplay-trainer")
        self._bg_thread.start()
        return True

    def stop_background_training(self) -> None:
        self._bg_stop.set()
        if self._bg_thread is not None and self._bg_thread.is_alive():
            self._bg_thread.join(timeout=2.0)
        self.is_training = False

    def set_initial_elo(self, initial_elo: float) -> dict[str, Any]:
        """Update the bot's starting/current Elo rating before or between training runs."""
        clamped = round(min(max(float(initial_elo), 50.0), 3000.0), 1)
        with self._lock:
            self.config.initial_elo = clamped
            self.config.min_elo = min(self.config.min_elo, clamped)
            self.elo_estimate = clamped
            self.training_status_msg = f"Initial Elo set to {int(round(clamped))}"
            if self.total_games > 0 or self._latest_ckpt_path().exists():
                self.save_state(save_replay=False)
        return self.get_status()

    def reset(self, initial_elo: float | None = None) -> dict[str, Any]:
        """Reset neural weights, replay buffer, metrics, and persisted checkpoint files."""
        self.stop_background_training()
        with self._lock:
            if initial_elo is not None:
                clamped = round(min(max(float(initial_elo), 50.0), 3000.0), 1)
                self.config.initial_elo = clamped
                self.config.min_elo = min(self.config.min_elo, clamped)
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
            self.session_games_done = 0
            self.target_selfplay_games = None
            self.training_status_msg = f"Brain reset to Gen 0 (Elo {int(round(self.elo_estimate))})"

            self._latest_ckpt_path().unlink(missing_ok=True)
            self.config.replay_path.with_suffix(".npz").unlink(missing_ok=True)
            self.config.metrics_path.unlink(missing_ok=True)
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
                "total_train_steps": self.total_train_steps,
                "initial_elo": round(self.config.initial_elo, 1),
                "elo_estimate": round(self.elo_estimate, 1),
                "baseline_win_rate": self.baseline_win_rate,
                "train_device": self.train_device,
                "infer_device": self.infer_device,
                "is_training": self.is_training,
                "training_status": self.training_status_msg,
                "session_games_done": self.session_games_done,
                "target_selfplay_games": self.target_selfplay_games,
                "latest_metrics": latest,
            }
