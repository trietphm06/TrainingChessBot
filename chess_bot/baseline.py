"""Lightweight heuristic baseline opponent for benchmarking learning progress."""

from __future__ import annotations

import random
import chess

PIECE_VALUES: dict[chess.PieceType, float] = {
    chess.PAWN: 1.0,
    chess.KNIGHT: 3.2,
    chess.BISHOP: 3.3,
    chess.ROOK: 5.0,
    chess.QUEEN: 9.0,
    chess.KING: 0.0,
}

# Center control bonus (ranks 3-4, files c-f)
CENTER_SQUARES = {chess.D4, chess.E4, chess.D5, chess.E5}
EXTENDED_CENTER = {
    chess.C3, chess.D3, chess.E3, chess.F3,
    chess.C4, chess.F4, chess.C5, chess.F5,
    chess.C6, chess.D6, chess.E6, chess.F6,
}


def material_balance(board: chess.Board, perspective: chess.Color) -> float:
    """Compute material + light positional score from `perspective`."""
    score = 0.0
    for piece_type, val in PIECE_VALUES.items():
        if val == 0.0:
            continue
        score += val * len(board.pieces(piece_type, perspective))
        score -= val * len(board.pieces(piece_type, not perspective))

    for sq in CENTER_SQUARES:
        p = board.piece_at(sq)
        if p is not None:
            score += 0.15 if p.color == perspective else -0.15
    for sq in EXTENDED_CENTER:
        p = board.piece_at(sq)
        if p is not None:
            score += 0.06 if p.color == perspective else -0.06

    return score


def evaluate_board_heuristic(board: chess.Board) -> float:
    """Static evaluation from `board.turn` perspective."""
    outcome = board.outcome(claim_draw=True)
    if outcome is not None:
        if outcome.winner is None:
            return 0.0
        return 1000.0 if outcome.winner == board.turn else -1000.0
    return material_balance(board, board.turn)


def choose_baseline_move(board: chess.Board, depth: int = 1, noise: float = 0.05) -> chess.Move:
    """Fast alpha-beta baseline opponent (depth 1 or 2) used for Elo/winrate benchmarking."""
    legal = list(board.legal_moves)
    if not legal:
        raise ValueError("No legal moves available")

    def alphabeta(b: chess.Board, d: int, alpha: float, beta: float) -> float:
        outcome = b.outcome(claim_draw=True)
        if outcome is not None:
            if outcome.winner is None:
                return 0.0
            return (1000.0 + d) if outcome.winner == b.turn else -(1000.0 + d)
        if d <= 0:
            return material_balance(b, b.turn)

        moves = sorted(
            b.legal_moves,
            key=lambda m: 1 if b.is_capture(m) else 0,
            reverse=True,
        )
        best = -float("inf")
        for mv in moves:
            b.push(mv)
            val = -alphabeta(b, d - 1, -beta, -alpha)
            b.pop()
            if val > best:
                best = val
            if best > alpha:
                alpha = best
            if alpha >= beta:
                break
        return best

    best_score = -float("inf")
    best_moves: list[chess.Move] = []
    for mv in legal:
        board.push(mv)
        score = -alphabeta(board, max(depth - 1, 0), -float("inf"), float("inf"))
        board.pop()
        score += random.uniform(-noise, noise)
        if score > best_score:
            best_score = score
            best_moves = [mv]
        elif abs(score - best_score) < 1e-6:
            best_moves.append(mv)

    return random.choice(best_moves)
