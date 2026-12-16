"""Stockfish UCI teacher & built-in tactical fallback coach for fast policy/value distillation."""

from __future__ import annotations

import math
import os
from pathlib import Path
import shutil
import threading
from typing import Any

import chess
import chess.engine
import numpy as np

from .baseline import PIECE_VALUES, material_balance
from .encoding import NUM_ACTIONS, move_to_action


# Simple Piece-Square Tables (from White's perspective, rank 1 -> rank 8)
_PAWN_PST = [
    0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00,
    0.05, 0.10, 0.10, -0.20, -0.20, 0.10, 0.10, 0.05,
    0.05, -0.05, -0.10, 0.00, 0.00, -0.10, -0.05, 0.05,
    0.00, 0.00, 0.00, 0.25, 0.25, 0.00, 0.00, 0.00,
    0.05, 0.05, 0.10, 0.30, 0.30, 0.10, 0.05, 0.05,
    0.10, 0.10, 0.20, 0.35, 0.35, 0.20, 0.10, 0.10,
    0.50, 0.50, 0.50, 0.50, 0.50, 0.50, 0.50, 0.50,
    0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00,
]

_KNIGHT_PST = [
    -0.50, -0.40, -0.30, -0.30, -0.30, -0.30, -0.40, -0.50,
    -0.40, -0.20, 0.00, 0.05, 0.05, 0.00, -0.20, -0.40,
    -0.30, 0.05, 0.15, 0.20, 0.20, 0.15, 0.05, -0.30,
    -0.30, 0.00, 0.20, 0.25, 0.25, 0.20, 0.00, -0.30,
    -0.30, 0.05, 0.20, 0.25, 0.25, 0.20, 0.05, -0.30,
    -0.30, 0.00, 0.15, 0.20, 0.20, 0.15, 0.00, -0.30,
    -0.40, -0.20, 0.00, 0.00, 0.00, 0.00, -0.20, -0.40,
    -0.50, -0.40, -0.30, -0.30, -0.30, -0.30, -0.40, -0.50,
]


def find_stockfish_binary(custom_path: str | None = None) -> str | None:
    """Locate a local Stockfish UCI executable if installed."""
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


def _tactical_eval(board: chess.Board) -> float:
    """Fast heuristic score in pawns from `board.turn` perspective."""
    outcome = board.outcome(claim_draw=False)
    if outcome is not None:
        if outcome.winner is None:
            return 0.0
        return 100.0 if outcome.winner == board.turn else -100.0

    score = material_balance(board, board.turn)
    for sq in board.pieces(chess.PAWN, board.turn):
        psq = sq if board.turn == chess.WHITE else chess.square_mirror(sq)
        score += _PAWN_PST[psq]
    for sq in board.pieces(chess.PAWN, not board.turn):
        psq = sq if not board.turn == chess.WHITE else chess.square_mirror(sq)
        score -= _PAWN_PST[psq]
    for sq in board.pieces(chess.KNIGHT, board.turn):
        psq = sq if board.turn == chess.WHITE else chess.square_mirror(sq)
        score += _KNIGHT_PST[psq]
    for sq in board.pieces(chess.KNIGHT, not board.turn):
        psq = sq if not board.turn == chess.WHITE else chess.square_mirror(sq)
        score -= _KNIGHT_PST[psq]
    return score


def _quiescence(board: chess.Board, alpha: float, beta: float, depth: int) -> float:
    stand_pat = _tactical_eval(board)
    if depth <= 0 or abs(stand_pat) > 90.0:
        return stand_pat
    if stand_pat >= beta:
        return beta
    if alpha < stand_pat:
        alpha = stand_pat

    captures = [mv for mv in board.legal_moves if board.is_capture(mv)]
    for mv in captures:
        board.push(mv)
        score = -_quiescence(board, -beta, -alpha, depth - 1)
        board.pop()
        if score >= beta:
            return beta
        if score > alpha:
            alpha = score
    return alpha


def _alphabeta_tactical(board: chess.Board, depth: int, alpha: float, beta: float) -> float:
    outcome = board.outcome(claim_draw=False)
    if outcome is not None:
        if outcome.winner is None:
            return 0.0
        return (100.0 + depth) if outcome.winner == board.turn else -(100.0 + depth)
    if depth <= 0:
        return _quiescence(board, alpha, beta, depth=2)

    moves = sorted(
        board.legal_moves,
        key=lambda m: (10 if board.is_capture(m) else 0) + (5 if board.gives_check(m) else 0),
        reverse=True,
    )
    best = -float("inf")
    for mv in moves:
        board.push(mv)
        val = -_alphabeta_tactical(board, depth - 1, -beta, -alpha)
        board.pop()
        if val > best:
            best = val
        if best > alpha:
            alpha = best
        if alpha >= beta:
            break
    return best


class TeacherCoach:
    """Evaluates positions and grades moves using Stockfish UCI (or built-in tactical fallback)."""

    def __init__(self, stockfish_path: str | None = None, time_limit: float = 0.02) -> None:
        self.stockfish_path = find_stockfish_binary(stockfish_path)
        self.time_limit = time_limit
        self._lock = threading.Lock()
        self._engine: chess.engine.SimpleEngine | None = None

    @property
    def backend_name(self) -> str:
        return "Stockfish UCI" if self.stockfish_path else "Built-in Tactical Coach"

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
                    # Fallback gracefully if engine crashes
                    self._engine = None

        # Built-in tactical fallback (2-ply alpha-beta + quiescence)
        scored_fallback: list[tuple[chess.Move, float, float]] = []
        for mv in legal:
            board.push(mv)
            pawns_score = -_alphabeta_tactical(board, depth=1, alpha=-1000.0, beta=1000.0)
            board.pop()
            cp = pawns_score * 100.0
            val = float(math.tanh(cp / 400.0))
            scored_fallback.append((mv, cp, val))

        scored_fallback.sort(key=lambda item: item[1], reverse=True)
        return self._build_teacher_targets(board, scored_fallback[:multipv], played_move, engine=None)

    def _build_teacher_targets(
        self,
        board: chess.Board,
        top_moves: list[tuple[chess.Move, float, float]],
        played_move: chess.Move | None,
        engine: chess.engine.SimpleEngine | None,
    ) -> dict[str, Any]:
        best_move, best_cp, best_val = top_moves[0]

        # Build soft policy target peaked around teacher's top PV moves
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
                # Quick 1-ply fallback check
                board.push(played_move)
                played_cp = -_tactical_eval(board) * 100.0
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

    def choose_sparring_move(self, board: chess.Board, skill_level: int = 1) -> chess.Move:
        """Choose a sparring opponent move using Stockfish (at low skill) or fallback coach."""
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

        ev = self.evaluate_position(board, multipv=1)
        return ev["best_move"]
