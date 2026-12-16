"""Board state and move encoding in canonical (side-to-move) perspective."""

from __future__ import annotations

import chess
import numpy as np

NUM_INPUT_PLANES = 18
NUM_MOVE_PLANES = 73
NUM_ACTIONS = 64 * NUM_MOVE_PLANES  # 4672

PIECE_TYPES = (
    chess.PAWN,
    chess.KNIGHT,
    chess.BISHOP,
    chess.ROOK,
    chess.QUEEN,
    chess.KING,
)

# Queen-like 8 directions: (delta_rank, delta_file)
QUEEN_DIRS: tuple[tuple[int, int], ...] = (
    (1, 0),   # 0: N
    (1, 1),   # 1: NE
    (0, 1),   # 2: E
    (-1, 1),  # 3: SE
    (-1, 0),  # 4: S
    (-1, -1), # 5: SW
    (0, -1),  # 6: W
    (1, -1),  # 7: NW
)
DIR_TO_IDX: dict[tuple[int, int], int] = {d: i for i, d in enumerate(QUEEN_DIRS)}

KNIGHT_DELTAS: tuple[tuple[int, int], ...] = (
    (2, 1),
    (1, 2),
    (-1, 2),
    (-2, 1),
    (-2, -1),
    (-1, -2),
    (1, -2),
    (2, -1),
)
KNIGHT_TO_IDX: dict[tuple[int, int], int] = {d: i for i, d in enumerate(KNIGHT_DELTAS)}

UNDERPROMO_PIECES: tuple[chess.PieceType, ...] = (
    chess.KNIGHT,
    chess.BISHOP,
    chess.ROOK,
)
UNDERPROMO_TO_IDX: dict[chess.PieceType, int] = {p: i for i, p in enumerate(UNDERPROMO_PIECES)}


def _canonical_sq(sq: int, turn: chess.Color) -> int:
    return sq if turn == chess.WHITE else chess.square_mirror(sq)


def board_to_planes(board: chess.Board) -> np.ndarray:
    """Encode a chess.Board as (18, 8, 8) float32 planes from side-to-move perspective."""
    planes = np.zeros((NUM_INPUT_PLANES, 8, 8), dtype=np.float32)
    turn = board.turn
    opp = not turn

    for idx, piece_type in enumerate(PIECE_TYPES):
        for sq in board.pieces(piece_type, turn):
            csq = _canonical_sq(sq, turn)
            planes[idx, chess.square_rank(csq), chess.square_file(csq)] = 1.0
        for sq in board.pieces(piece_type, opp):
            csq = _canonical_sq(sq, turn)
            planes[6 + idx, chess.square_rank(csq), chess.square_file(csq)] = 1.0

    if board.has_kingside_castling_rights(turn):
        planes[12].fill(1.0)
    if board.has_queenside_castling_rights(turn):
        planes[13].fill(1.0)
    if board.has_kingside_castling_rights(opp):
        planes[14].fill(1.0)
    if board.has_queenside_castling_rights(opp):
        planes[15].fill(1.0)

    planes[16].fill(min(board.halfmove_clock / 100.0, 1.0))

    if board.ep_square is not None:
        ep_csq = _canonical_sq(board.ep_square, turn)
        planes[17, chess.square_rank(ep_csq), chess.square_file(ep_csq)] = 1.0

    return planes


def move_to_action(move: chess.Move, turn: chess.Color) -> int:
    """Encode a legal chess.Move into [0, 4671] in canonical side-to-move coordinates."""
    from_sq = _canonical_sq(move.from_square, turn)
    to_sq = _canonical_sq(move.to_square, turn)

    fr = chess.square_rank(from_sq)
    ff = chess.square_file(from_sq)
    tr = chess.square_rank(to_sq)
    tf = chess.square_file(to_sq)

    dr = tr - fr
    df = tf - ff

    if move.promotion in UNDERPROMO_TO_IDX:
        # Canonical pawn promotion always moves +1 rank with df in {-1, 0, +1}
        dir_offset = df + 1  # -1 -> 0 (NW), 0 -> 1 (N), +1 -> 2 (NE)
        promo_offset = UNDERPROMO_TO_IDX[move.promotion]
        plane = 64 + dir_offset * 3 + promo_offset
    elif (dr, df) in KNIGHT_TO_IDX:
        plane = 56 + KNIGHT_TO_IDX[(dr, df)]
    else:
        dist = max(abs(dr), abs(df))
        step_r = 0 if dr == 0 else (1 if dr > 0 else -1)
        step_f = 0 if df == 0 else (1 if df > 0 else -1)
        dir_idx = DIR_TO_IDX[(step_r, step_f)]
        plane = dir_idx * 7 + (dist - 1)

    return from_sq * NUM_MOVE_PLANES + plane


def action_to_move(action: int, board: chess.Board) -> chess.Move:
    """Decode an action index [0, 4671] back into a chess.Move for the given board."""
    turn = board.turn
    c_from = action // NUM_MOVE_PLANES
    plane = action % NUM_MOVE_PLANES

    fr = chess.square_rank(c_from)
    ff = chess.square_file(c_from)
    promotion: chess.PieceType | None = None

    if plane < 56:
        dir_idx = plane // 7
        dist = (plane % 7) + 1
        step_r, step_f = QUEEN_DIRS[dir_idx]
        tr = fr + step_r * dist
        tf = ff + step_f * dist
    elif plane < 64:
        dr, df = KNIGHT_DELTAS[plane - 56]
        tr = fr + dr
        tf = ff + df
    else:
        rem = plane - 64
        dir_offset = rem // 3
        promo_offset = rem % 3
        tr = fr + 1
        tf = ff + (dir_offset - 1)
        promotion = UNDERPROMO_PIECES[promo_offset]

    if not (0 <= tr < 8 and 0 <= tf < 8):
        raise ValueError(f"Action {action} decodes out of bounds: ({tr}, {tf})")

    c_to = chess.square(tf, tr)
    real_from = _canonical_sq(c_from, turn)
    real_to = _canonical_sq(c_to, turn)

    # Queen promotion shares the forward/diagonal slide planes (plane < 56)
    if promotion is None and plane < 56:
        piece = board.piece_at(real_from)
        if piece is not None and piece.piece_type == chess.PAWN and tr == 7:
            promotion = chess.QUEEN

    return chess.Move(real_from, real_to, promotion=promotion)


def legal_action_mask(board: chess.Board) -> tuple[np.ndarray, dict[int, chess.Move]]:
    """Return boolean mask of shape (4672,) and {action_idx: chess.Move} mapping."""
    mask = np.zeros(NUM_ACTIONS, dtype=bool)
    action_map: dict[int, chess.Move] = {}
    turn = board.turn
    for move in board.legal_moves:
        idx = move_to_action(move, turn)
        mask[idx] = True
        action_map[idx] = move
    return mask, action_map
