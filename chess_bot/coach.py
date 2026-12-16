"""Built-in tactical coach (iterative deepening alpha-beta + quiescence + PST) with optional Stockfish UCI auto-detection."""

from __future__ import annotations

import math
import os
from pathlib import Path
import shutil
import threading
import time
from typing import Any

import chess
import chess.engine
import numpy as np

from .encoding import NUM_ACTIONS, move_to_action

# Piece values in centipawns
_CP_VALUES: dict[chess.PieceType, int] = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 20000,
}

# Piece-Square Tables from White's perspective (rank 1 = index 0..7 -> rank 8 = index 56..63)
_PST_PAWN = [
    0,  0,  0,  0,  0,  0,  0,  0,
    5, 10, 10,-20,-20, 10, 10,  5,
    5, -5,-10,  0,  0,-10, -5,  5,
    0,  0,  0, 25, 25,  0,  0,  0,
    5,  5, 10, 30, 30, 10,  5,  5,
   10, 10, 20, 35, 35, 20, 10, 10,
   50, 50, 50, 50, 50, 50, 50, 50,
    0,  0,  0,  0,  0,  0,  0,  0,
]

_PST_KNIGHT = [
  -50,-40,-30,-30,-30,-30,-40,-50,
  -40,-20,  0,  5,  5,  0,-20,-40,
  -30,  5, 15, 20, 20, 15,  5,-30,
  -30,  0, 20, 25, 25, 20,  0,-30,
  -30,  5, 20, 25, 25, 20,  5,-30,
  -30,  0, 15, 20, 20, 15,  0,-30,
  -40,-20,  0,  0,  0,  0,-20,-40,
  -50,-40,-30,-30,-30,-30,-40,-50,
]

_PST_BISHOP = [
  -20,-10,-10,-10,-10,-10,-10,-20,
  -10,  5,  0,  0,  0,  0,  5,-10,
  -10, 10, 10, 10, 10, 10, 10,-10,
  -10,  0, 10, 15, 15, 10,  0,-10,
  -10,  5,  5, 15, 15,  5,  5,-10,
  -10,  0,  5, 10, 10,  5,  0,-10,
  -10,  0,  0,  0,  0,  0,  0,-10,
  -20,-10,-10,-10,-10,-10,-10,-20,
]

_PST_ROOK = [
    0,  0,  5, 10, 10,  5,  0,  0,
   -5,  0,  0,  0,  0,  0,  0, -5,
   -5,  0,  0,  0,  0,  0,  0, -5,
   -5,  0,  0,  0,  0,  0,  0, -5,
   -5,  0,  0,  0,  0,  0,  0, -5,
   -5,  0,  0,  0,  0,  0,  0, -5,
    5, 15, 15, 15, 15, 15, 15,  5,
    0,  0,  0,  5,  5,  0,  0,  0,
]

_PST_QUEEN = [
  -20,-10,-10, -5, -5,-10,-10,-20,
  -10,  0,  5,  0,  0,  0,  0,-10,
  -10,  5,  5,  5,  5,  5,  0,-10,
    0,  0,  5,  5,  5,  5,  0, -5,
   -5,  0,  5,  5,  5,  5,  0, -5,
  -10,  0,  5,  5,  5,  5,  0,-10,
  -10,  0,  0,  0,  0,  0,  0,-10,
  -20,-10,-10, -5, -5,-10,-10,-20,
]

_PST_KING_MG = [
   20, 30, 10,  0,  0, 10, 30, 20,
   20, 20,  0,  0,  0,  0, 20, 20,
  -10,-20,-20,-20,-20,-20,-20,-10,
  -20,-30,-30,-40,-40,-30,-30,-20,
  -30,-40,-40,-50,-50,-40,-40,-30,
  -30,-40,-40,-50,-50,-40,-40,-30,
  -30,-40,-40,-50,-50,-40,-40,-30,
  -30,-40,-40,-50,-50,-40,-40,-30,
]

_PST_MAP: dict[chess.PieceType, list[int]] = {
    chess.PAWN: _PST_PAWN,
    chess.KNIGHT: _PST_KNIGHT,
    chess.BISHOP: _PST_BISHOP,
    chess.ROOK: _PST_ROOK,
    chess.QUEEN: _PST_QUEEN,
    chess.KING: _PST_KING_MG,
}


def find_stockfish_binary(custom_path: str | None = None) -> str | None:
    """Locate an optional Stockfish UCI binary if present on the machine."""
    candidates: list[str] = []
    if custom_path:
        candidates.append(custom_path)
    env_path = os.environ.get("STOCKFISH_PATH")
    if env_path:
        candidates.append(env_path)

    which_sf = shutil.which("stockfish")
    if which_sf:
        candidates.append(which_sf)

    candidates.extend(
        [
            "/opt/homebrew/bin/stockfish",
            "/usr/local/bin/stockfish",
            "/usr/bin/stockfish",
            "/usr/games/stockfish",
            "stockfish.exe",
        ]
    )

    for c in candidates:
        p = Path(c)
        if p.is_file():
            return str(p)
    return None


def static_eval_cp(board: chess.Board) -> int:
    """Fast static evaluation in centipawns from `board.turn` perspective."""
    outcome = board.outcome(claim_draw=False)
    if outcome is not None:
        if outcome.winner is None:
            return 0
        return 10000 if outcome.winner == board.turn else -10000

    white_score = 0
    for sq, piece in board.piece_map().items():
        val = _CP_VALUES[piece.piece_type]
        pst_sq = sq if piece.color == chess.WHITE else chess.square_mirror(sq)
        bonus = _PST_MAP[piece.piece_type][pst_sq]
        if piece.color == chess.WHITE:
            white_score += val + bonus
        else:
            white_score -= val + bonus

    return white_score if board.turn == chess.WHITE else -white_score


def _move_order_score(board: chess.Board, mv: chess.Move) -> int:
    score = 0
    if board.is_capture(mv):
        victim = board.piece_at(mv.to_square)
        attacker = board.piece_at(mv.from_square)
        v_val = _CP_VALUES[victim.piece_type] if victim else 100
        a_val = _CP_VALUES[attacker.piece_type] if attacker else 100
        score += 10000 + v_val * 10 - a_val
    if mv.promotion:
        score += 9000 + _CP_VALUES.get(mv.promotion, 0)
    if board.gives_check(mv):
        score += 500
    return score


def _quiescence(board: chess.Board, alpha: int, beta: int, depth: int) -> int:
    stand_pat = static_eval_cp(board)
    if depth <= 0 or abs(stand_pat) >= 9000:
        return stand_pat
    if stand_pat >= beta:
        return beta
    if stand_pat > alpha:
        alpha = stand_pat

    captures = [mv for mv in board.legal_moves if board.is_capture(mv) or mv.promotion]
    captures.sort(key=lambda m: _move_order_score(board, m), reverse=True)
    for mv in captures:
        board.push(mv)
        score = -_quiescence(board, -beta, -alpha, depth - 1)
        board.pop()
        if score >= beta:
            return beta
        if score > alpha:
            alpha = score
    return alpha


def tactical_leaf_eval(board: chess.Board) -> float:
    """Fast 1-ply quiescence evaluation in [-1, 1] from `board.turn` perspective."""
    cp = _quiescence(board, -100000, 100000, depth=1)
    return float(math.tanh(cp / 450.0))


def tactical_move_priors(board: chess.Board, action_map: dict[int, chess.Move]) -> np.ndarray:
    """Build lightweight tactical prior probabilities over legal actions (captures/checks/center)."""
    priors = np.zeros(NUM_ACTIONS, dtype=np.float32)
    if not action_map:
        return priors
    actions = list(action_map.keys())
    scores = np.array(
        [min(_move_order_score(board, action_map[a]), 18000) / 3500.0 for a in actions],
        dtype=np.float64,
    )
    scores -= scores.max()
    weights = np.exp(scores)
    weights /= weights.sum()
    for a, w in zip(actions, weights):
        priors[a] = float(w)
    return priors


def _alphabeta(
    board: chess.Board,
    depth: int,
    alpha: int,
    beta: int,
    tt: dict[Any, tuple[int, int]],
    deadline: float,
) -> int:
    outcome = board.outcome(claim_draw=False)
    if outcome is not None:
        if outcome.winner is None:
            return 0
        return (10000 + depth) if outcome.winner == board.turn else -(10000 + depth)

    if depth <= 0 or time.perf_counter() >= deadline:
        return _quiescence(board, alpha, beta, depth=2)

    tkey = board._transposition_key()
    cached = tt.get(tkey)
    if cached is not None and cached[0] >= depth:
        return cached[1]

    moves = sorted(board.legal_moves, key=lambda m: _move_order_score(board, m), reverse=True)
    best = -100000
    for mv in moves:
        board.push(mv)
        val = -_alphabeta(board, depth - 1, -beta, -alpha, tt, deadline)
        board.pop()
        if val > best:
            best = val
        if best > alpha:
            alpha = best
        if alpha >= beta:
            break

    tt[tkey] = (depth, best)
    return best


def classify_cp_loss(cp_loss: float, is_best: bool) -> str:
    """Classify a move based on centipawn loss against the coach's best move."""
    if is_best or cp_loss <= 10.0:
        return "best"
    if cp_loss < 40.0:
        return "good"
    if cp_loss < 120.0:
        return "inaccuracy"
    if cp_loss < 250.0:
        return "mistake"
    return "blunder"


class TeacherCoach:
    """Zero-setup built-in tactical coach with optional automatic Stockfish UCI upgrade."""

    def __init__(self, stockfish_path: str | None = None, time_limit: float = 0.02) -> None:
        self.stockfish_path = find_stockfish_binary(stockfish_path)
        self.time_limit = time_limit
        self._lock = threading.Lock()
        self._engine: chess.engine.SimpleEngine | None = None

    @property
    def backend_name(self) -> str:
        return "Stockfish UCI" if self.stockfish_path else "Built-in Tactical Engine"

    @property
    def has_stockfish(self) -> bool:
        return self.stockfish_path is not None

    def _ensure_engine(self) -> chess.engine.SimpleEngine | None:
        if not self.stockfish_path:
            return None
        if self._engine is None:
            try:
                self._engine = chess.engine.SimpleEngine.popen_uci(self.stockfish_path)
                self._engine.configure({"Threads": 1, "Hash": 16})
            except Exception:
                self.stockfish_path = None
                self._engine = None
        return self._engine

    def close(self) -> None:
        with self._lock:
            if self._engine is not None:
                try:
                    self._engine.quit()
                except Exception:
                    pass
                self._engine = None

    def _score_to_cp_and_value(self, score: chess.engine.PovScore, turn: chess.Color) -> tuple[float, float]:
        pov = score.pov(turn)
        if pov.is_mate():
            mate_moves = pov.mate() or 0
            cp = 10000.0 if mate_moves > 0 else -10000.0
            val = 0.99 if mate_moves > 0 else -0.99
            return cp, val
        cp_int = pov.score(mate_score=10000) or 0
        cp = float(cp_int)
        val = float(math.tanh(cp / 400.0))
        return cp, val

    def evaluate_position(
        self,
        board: chess.Board,
        played_move: chess.Move | None = None,
        multipv: int = 3,
    ) -> dict[str, Any]:
        """Return teacher policy distribution `pi`, `value` in [-1, 1], best move, and blunder flag."""
        legal = list(board.legal_moves)
        if not legal:
            raise ValueError("Cannot evaluate terminal board with no legal moves")

        with self._lock:
            engine = self._ensure_engine()
            if engine is not None:
                try:
                    k = min(multipv, len(legal))
                    infos = engine.analyse(
                        board,
                        chess.engine.Limit(time=self.time_limit),
                        multipv=k,
                    )
                    if not isinstance(infos, list):
                        infos = [infos]

                    scored_moves: list[tuple[chess.Move, float, float]] = []
                    for info in infos:
                        pv = info.get("pv")
                        sc = info.get("score")
                        if pv and sc is not None:
                            mv = pv[0]
                            cp, val = self._score_to_cp_and_value(sc, board.turn)
                            scored_moves.append((mv, cp, val))

                    if scored_moves:
                        return self._build_teacher_targets(
                            board, scored_moves, played_move, engine=engine
                        )
                except Exception:
                    self._engine = None

        # Built-in tactical engine: depth-1+quiescence over all moves, then depth-2/3 on top candidates
        deadline = time.perf_counter() + max(self.time_limit, 0.012)
        tt: dict[Any, tuple[int, int]] = {}
        ordered = sorted(legal, key=lambda m: _move_order_score(board, m), reverse=True)
        move_scores: dict[chess.Move, int] = {}

        # Pass 1: fast 1-ply + quiescence across all legal moves
        for mv in ordered:
            board.push(mv)
            cp_int = -_quiescence(board, -100000, 100000, depth=1)
            board.pop()
            move_scores[mv] = cp_int

        ordered.sort(key=lambda m: move_scores[m], reverse=True)

        # Pass 2: deeper tactical lookahead on top 8 candidates within time budget
        top_candidates = ordered[:8]
        for depth in (2, 3):
            if time.perf_counter() >= deadline:
                break
            refined: dict[chess.Move, int] = {}
            for mv in top_candidates:
                if time.perf_counter() >= deadline:
                    break
                board.push(mv)
                cp_int = -_alphabeta(board, depth - 1, -100000, 100000, tt, deadline)
                board.pop()
                refined[mv] = cp_int
            if len(refined) == len(top_candidates):
                move_scores.update(refined)
                ordered.sort(key=lambda m: move_scores[m], reverse=True)
                top_candidates = ordered[:8]

        scored_fallback = [
            (mv, float(move_scores[mv]), float(math.tanh(move_scores[mv] / 400.0)))
            for mv in ordered
        ]
        return self._build_teacher_targets(
            board,
            scored_fallback[:multipv],
            played_move,
            engine=None,
            full_scores=move_scores,
        )

    def _build_teacher_targets(
        self,
        board: chess.Board,
        top_moves: list[tuple[chess.Move, float, float]],
        played_move: chess.Move | None,
        engine: chess.engine.SimpleEngine | None,
        full_scores: dict[chess.Move, int] | None = None,
    ) -> dict[str, Any]:
        best_move, best_cp, best_val = top_moves[0]

        cps = np.array([m[1] for m in top_moves], dtype=np.float64)
        logits = (cps - cps.max()) / 80.0
        logits = np.clip(logits, -20.0, 0.0)
        weights = np.exp(logits)
        weights /= weights.sum()

        pi = np.zeros(NUM_ACTIONS, dtype=np.float32)
        for (mv, _, _), w in zip(top_moves, weights):
            pi[move_to_action(mv, board.turn)] = float(w)

        cp_loss = 0.0
        is_blunder = False
        if played_move is not None and played_move != best_move:
            played_cp: float | None = None
            if full_scores is not None and played_move in full_scores:
                played_cp = float(full_scores[played_move])
            else:
                for mv, cp, _ in top_moves:
                    if mv == played_move:
                        played_cp = cp
                        break

            if played_cp is None and engine is not None:
                try:
                    info = engine.analyse(
                        board,
                        chess.engine.Limit(time=min(self.time_limit, 0.01)),
                        root_moves=[played_move],
                    )
                    if "score" in info:
                        played_cp, _ = self._score_to_cp_and_value(info["score"], board.turn)
                except Exception:
                    played_cp = None

            if played_cp is None:
                board.push(played_move)
                played_cp = float(-static_eval_cp(board))
                board.pop()

            cp_loss = max(0.0, best_cp - played_cp)
            is_blunder = cp_loss >= 120.0

        return {
            "pi": pi,
            "value": float(best_val),
            "best_move": best_move,
            "best_cp": float(best_cp),
            "cp_loss": float(cp_loss),
            "is_blunder": is_blunder,
            "coach": self.backend_name,
        }

    def _choose_non_repeating_move(self, board: chess.Board) -> chess.Move:
        ev = self.evaluate_position(board, multipv=3)
        best_mv: chess.Move = ev["best_move"]
        if ev["best_cp"] > -80.0 and len(board.move_stack) >= 4:
            board.push(best_mv)
            repeats = board.is_repetition(2) or board.can_claim_threefold_repetition()
            board.pop()
            if repeats:
                for mv in board.legal_moves:
                    if mv == best_mv:
                        continue
                    board.push(mv)
                    alt_repeats = board.is_repetition(2) or board.can_claim_threefold_repetition()
                    board.pop()
                    if not alt_repeats:
                        return mv
        return best_mv

    def choose_sparring_move(self, board: chess.Board, skill_level: int = 1) -> chess.Move:
        """Choose a sparring opponent move using Stockfish (at low skill) or built-in engine."""
        with self._lock:
            engine = self._ensure_engine()
            if engine is not None:
                try:
                    engine.configure({"Skill Level": max(0, min(20, skill_level))})
                    res = engine.play(board, chess.engine.Limit(time=self.time_limit))
                    if res.move is not None:
                        return res.move
                except Exception:
                    self._engine = None

        return self._choose_non_repeating_move(board)

    def choose_ladder_move(self, board: chess.Board, tier: int = 2) -> chess.Move:
        """Choose a move for Elo-ladder evaluation (Tier 2 ~1000 Elo, Tier 3 ~1400 Elo)."""
        if self.has_stockfish:
            sf_skill = 0 if tier <= 2 else 3
            return self.choose_sparring_move(board, skill_level=sf_skill)

        legal = list(board.legal_moves)
        if not legal:
            raise ValueError("No legal moves available")

        if tier <= 2:
            # Tier 2 (~1000 Elo): 1-ply + quiescence with slight top-move variety
            scored: list[tuple[chess.Move, int]] = []
            for mv in legal:
                board.push(mv)
                cp = -_quiescence(board, -100000, 100000, depth=1)
                board.pop()
                scored.append((mv, cp))
            scored.sort(key=lambda item: item[1], reverse=True)
            return scored[0][0]

        # Tier 3 (~1400 Elo): full iterative-deepening tactical search
        return self._choose_non_repeating_move(board)

    def review_game(
        self,
        moves: list[chess.Move],
        start_fen: str = chess.STARTING_FEN,
        pgn_text: str = "",
    ) -> dict[str, Any]:
        """Replay and grade every move in a game, returning frames, accuracies, and counts."""
        board = chess.Board(start_fen)
        frames: list[dict[str, Any]] = [
            {
                "ply": 0,
                "san": None,
                "uci": None,
                "from_sq": None,
                "to_sq": None,
                "fen": board.fen(),
                "turn": "white" if board.turn == chess.WHITE else "black",
                "best_uci": None,
                "best_san": None,
                "cp_loss": 0.0,
                "classification": None,
                "white_eval": 0.0,
            }
        ]

        acc_by_color: dict[chess.Color, list[float]] = {chess.WHITE: [], chess.BLACK: []}
        counts: dict[str, dict[str, int]] = {
            "white": {"best": 0, "good": 0, "inaccuracy": 0, "mistake": 0, "blunder": 0},
            "black": {"best": 0, "good": 0, "inaccuracy": 0, "mistake": 0, "blunder": 0},
        }

        for idx, mv in enumerate(moves, start=1):
            mover = board.turn
            mover_key = "white" if mover == chess.WHITE else "black"
            san = board.san(mv)
            ev = self.evaluate_position(board, played_move=mv, multipv=1)

            best_mv: chess.Move = ev["best_move"]
            best_san = board.san(best_mv)
            cp_loss = round(float(ev["cp_loss"]), 1)
            label = classify_cp_loss(cp_loss, is_best=(mv == best_mv))

            counts[mover_key][label] += 1
            move_acc = 100.0 * math.exp(-0.0035 * cp_loss)
            acc_by_color[mover].append(move_acc)

            # Eval after move played from White's perspective
            after_cp = ev["best_cp"] - cp_loss
            mover_eval = math.tanh(after_cp / 400.0)
            white_eval = mover_eval if mover == chess.WHITE else -mover_eval

            board.push(mv)
            if board.is_checkmate():
                white_eval = 1.0 if mover == chess.WHITE else -1.0
            elif board.is_stalemate() or board.is_insufficient_material():
                white_eval = 0.0

            frames.append(
                {
                    "ply": idx,
                    "san": san,
                    "uci": mv.uci(),
                    "from_sq": chess.square_name(mv.from_square),
                    "to_sq": chess.square_name(mv.to_square),
                    "fen": board.fen(),
                    "turn": mover_key,
                    "best_uci": best_mv.uci(),
                    "best_san": best_san,
                    "best_from_sq": chess.square_name(best_mv.from_square),
                    "best_to_sq": chess.square_name(best_mv.to_square),
                    "cp_loss": cp_loss,
                    "classification": label,
                    "white_eval": round(float(white_eval), 3),
                }
            )

        def _avg_acc(vals: list[float]) -> float:
            return round(sum(vals) / len(vals), 1) if vals else 100.0

        return {
            "coach_backend": self.backend_name,
            "start_fen": start_fen,
            "pgn": pgn_text,
            "frames": frames,
            "white_accuracy": _avg_acc(acc_by_color[chess.WHITE]),
            "black_accuracy": _avg_acc(acc_by_color[chess.BLACK]),
            "counts": counts,
            "total_plies": len(moves),
        }
