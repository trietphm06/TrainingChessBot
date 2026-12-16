"""FastAPI web server for interactive human-vs-bot play and live learning dashboard."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import random
import threading
import time
from typing import Any, Literal
import uuid

import chess
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import numpy as np
from pydantic import BaseModel, Field

from .config import BotConfig
from .encoding import NUM_ACTIONS, board_to_planes, move_to_action
from .mcts import MCTS
from .trainer import ChessBotTrainer, board_to_pgn

STATIC_DIR = Path(__file__).parent / "static"


@dataclass
class GameSession:
    game_id: str
    board: chess.Board
    human_color: chess.Color
    bot_sims: int
    start_fen: str = chess.STARTING_FEN
    moves_uci: list[str] = field(default_factory=list)
    moves_san: list[str] = field(default_factory=list)
    records: list[dict[str, Any]] = field(default_factory=list)
    last_bot_analysis: dict[str, Any] | None = None
    status: str = "playing"  # "playing" | "finished" | "resigned"
    winner: str | None = None  # "white" | "black" | "draw" | None
    termination: str | None = None
    learned: bool = False
    learning_summary: dict[str, Any] | None = None
    bot_generation: int = 0
    mcts_root: Any | None = None
    mcts_generation: int = -1


class NewGameRequest(BaseModel):
    human_color: Literal["white", "black", "random"] = "white"
    bot_sims: int = Field(default=32, ge=8, le=400)
    start_fen: str | None = None


class ImportPgnRequest(BaseModel):
    pgn: str = Field(..., min_length=2)
    learn: bool = True


class MoveRequest(BaseModel):
    uci: str = Field(..., min_length=4, max_length=5)


class StartTrainingRequest(BaseModel):
    num_games: int | None = Field(default=None, ge=1, le=10000)
    sims_per_move: int = Field(default=24, ge=8, le=200)
    mode: Literal["coach", "sparring", "selfplay"] | None = None
    sparring_skill: int | None = Field(default=None, ge=0, le=10)


class StepTrainingRequest(BaseModel):
    sims_per_move: int = Field(default=16, ge=8, le=200)
    mode: Literal["coach", "sparring", "selfplay"] | None = None
    sparring_skill: int | None = Field(default=None, ge=0, le=10)


app = FastAPI(title="TrainingChestBot", version="1.0.0")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

_trainer: ChessBotTrainer | None = None
_trainer_lock = threading.Lock()
_games: dict[str, GameSession] = {}
_games_lock = threading.RLock()


def get_trainer() -> ChessBotTrainer:
    global _trainer
    with _trainer_lock:
        if _trainer is None:
            _trainer = ChessBotTrainer(BotConfig())
        return _trainer


def _legal_moves_payload(board: chess.Board) -> list[dict[str, Any]]:
    moves = []
    for mv in board.legal_moves:
        moves.append(
            {
                "uci": mv.uci(),
                "from": chess.square_name(mv.from_square),
                "to": chess.square_name(mv.to_square),
                "promotion": chess.piece_symbol(mv.promotion) if mv.promotion else None,
            }
        )
    return moves


def _serialize_session(session: GameSession, trainer: ChessBotTrainer) -> dict[str, Any]:
    board = session.board
    last_move = None
    if session.moves_uci:
        last_uci = session.moves_uci[-1]
        last_move = {"from": last_uci[:2], "to": last_uci[2:4], "uci": last_uci}

    return {
        "game_id": session.game_id,
        "fen": board.fen(),
        "turn": "white" if board.turn == chess.WHITE else "black",
        "human_color": "white" if session.human_color == chess.WHITE else "black",
        "bot_color": "black" if session.human_color == chess.WHITE else "white",
        "bot_sims": session.bot_sims,
        "status": session.status,
        "winner": session.winner,
        "termination": session.termination,
        "in_check": board.is_check(),
        "moves_san": session.moves_san,
        "moves_uci": session.moves_uci,
        "last_move": last_move,
        "legal_moves": _legal_moves_payload(board) if session.status == "playing" else [],
        "bot_analysis": session.last_bot_analysis,
        "learned": session.learned,
        "learning_summary": session.learning_summary,
        "bot_status": trainer.get_status(),
    }


def _apply_bot_move(session: GameSession, trainer: ChessBotTrainer) -> None:
    if session.status != "playing" or session.board.is_game_over(claim_draw=True):
        return

    t0 = time.perf_counter()
    bot_color = not session.human_color
    reuse = session.mcts_root if session.mcts_generation == trainer.generation else None
    res = trainer.select_move(
        session.board,
        num_simulations=session.bot_sims,
        temperature=0.05,
        root_node=reuse,
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    mv: chess.Move = res["move"]
    san = session.board.san(mv)
    planes = board_to_planes(session.board)
    session.records.append({"planes": planes, "pi": res["pi"], "turn": session.board.turn})
    session.board.push(mv)
    session.moves_uci.append(mv.uci())
    session.moves_san.append(san)
    session.mcts_root = MCTS.advance_root(res["root_node"], mv)
    session.mcts_generation = trainer.generation

    bot_val = float(res["value"])
    white_eval = bot_val if bot_color == chess.WHITE else -bot_val
    session.last_bot_analysis = {
        "move_san": san,
        "move_uci": mv.uci(),
        "bot_eval": round(bot_val, 4),
        "white_eval": round(white_eval, 4),
        "think_ms": elapsed_ms,
        "generation": trainer.generation,
        "candidates": res["candidates"],
        "memory_recalled": res.get("memory_recalled", False),
        "memory_info": res.get("memory_info"),
    }


def _finalize_if_over(session: GameSession, trainer: ChessBotTrainer) -> None:
    outcome = session.board.outcome(claim_draw=True)
    if outcome is None:
        return

    session.status = "finished"
    session.termination = outcome.termination.name.lower()
    if outcome.winner is None:
        session.winner = "draw"
        winner_color: chess.Color | None = None
    elif outcome.winner == chess.WHITE:
        session.winner = "white"
        winner_color = chess.WHITE
    else:
        session.winner = "black"
        winner_color = chess.BLACK

    if not session.learned and session.records:
        summary = trainer.learn_from_human_game(
            records=session.records,
            moves=[chess.Move.from_uci(u) for u in session.moves_uci],
            winner=winner_color,
            human_color=session.human_color,
            termination=session.termination,
            start_fen=session.start_fen,
        )
        session.learned = True
        session.learning_summary = summary


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/status")
def api_status() -> dict[str, Any]:
    return get_trainer().get_status()


@app.get("/api/history")
def api_history() -> dict[str, Any]:
    trainer = get_trainer()
    with trainer._lock:
        return {
            "status": trainer.get_status(),
            "history": list(trainer.history),
            "recent_games": list(reversed(trainer.recent_games)),
        }


@app.post("/api/game/new")
def api_new_game(req: NewGameRequest) -> dict[str, Any]:
    trainer = get_trainer()
    if req.start_fen:
        try:
            board = chess.Board(req.start_fen.strip())
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="Invalid FEN string") from exc
        if board.is_game_over(claim_draw=True):
            raise HTTPException(status_code=400, detail="FEN position is already game over")
        start_fen = board.fen()
    else:
        board = chess.Board()
        start_fen = chess.STARTING_FEN

    if req.human_color == "random":
        human_color = random.choice([chess.WHITE, chess.BLACK])
    else:
        human_color = chess.WHITE if req.human_color == "white" else chess.BLACK

    session = GameSession(
        game_id=uuid.uuid4().hex[:12],
        board=board,
        human_color=human_color,
        bot_sims=req.bot_sims,
        start_fen=start_fen,
        bot_generation=trainer.generation,
    )
    if board.turn != human_color:
        _apply_bot_move(session, trainer)
        _finalize_if_over(session, trainer)

    with _games_lock:
        _games[session.game_id] = session
        return _serialize_session(session, trainer)


@app.get("/api/game/{game_id}")
def api_get_game(game_id: str) -> dict[str, Any]:
    trainer = get_trainer()
    with _games_lock:
        session = _games.get(game_id)
        if session is None:
            raise HTTPException(status_code=404, detail="Game not found")
        return _serialize_session(session, trainer)


@app.post("/api/game/{game_id}/move")
def api_make_move(game_id: str, req: MoveRequest) -> dict[str, Any]:
    trainer = get_trainer()
    with _games_lock:
        session = _games.get(game_id)
        if session is None:
            raise HTTPException(status_code=404, detail="Game not found")
        if session.status != "playing":
            raise HTTPException(status_code=400, detail="Game already finished")
        if session.board.turn != session.human_color:
            raise HTTPException(status_code=400, detail="Not human turn")

        try:
            mv = chess.Move.from_uci(req.uci)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="Invalid UCI move format") from exc

        if mv not in session.board.legal_moves:
            raise HTTPException(status_code=400, detail="Illegal chess move")

        # Record human move as one-hot policy supervision target
        pi = np.zeros(NUM_ACTIONS, dtype=np.float32)
        pi[move_to_action(mv, session.board.turn)] = 1.0
        planes = board_to_planes(session.board)
        session.records.append({"planes": planes, "pi": pi, "turn": session.board.turn})

        san = session.board.san(mv)
        session.board.push(mv)
        session.moves_uci.append(mv.uci())
        session.moves_san.append(san)
        session.mcts_root = MCTS.advance_root(session.mcts_root, mv)

        _finalize_if_over(session, trainer)
        if session.status == "playing":
            _apply_bot_move(session, trainer)
            _finalize_if_over(session, trainer)

        return _serialize_session(session, trainer)


@app.post("/api/game/{game_id}/undo")
def api_undo_move(game_id: str) -> dict[str, Any]:
    trainer = get_trainer()
    with _games_lock:
        session = _games.get(game_id)
        if session is None:
            raise HTTPException(status_code=404, detail="Game not found")
        if session.status != "playing":
            raise HTTPException(status_code=400, detail="Cannot undo after game is finished")

        # Undo bot reply + human move (or just 1 ply if bot hasn't replied yet)
        steps = 2 if len(session.moves_uci) >= 2 and session.board.turn == session.human_color else 0
        if steps == 0:
            raise HTTPException(status_code=400, detail="No moves available to undo")

        for _ in range(steps):
            session.board.pop()
            session.moves_uci.pop()
            session.moves_san.pop()
            session.records.pop()

        session.last_bot_analysis = None
        session.mcts_root = None
        return _serialize_session(session, trainer)


@app.post("/api/game/{game_id}/hint")
def api_game_hint(game_id: str) -> dict[str, Any]:
    trainer = get_trainer()
    with _games_lock:
        session = _games.get(game_id)
        if session is None:
            raise HTTPException(status_code=404, detail="Game not found")
        if session.status != "playing":
            raise HTTPException(status_code=400, detail="Game already finished")
        board_copy = session.board.copy(stack=False)

    ev = trainer.coach.evaluate_position(board_copy, multipv=1)
    best_mv: chess.Move = ev["best_move"]
    white_eval = ev["value"] if board_copy.turn == chess.WHITE else -ev["value"]
    return {
        "best_uci": best_mv.uci(),
        "best_san": board_copy.san(best_mv),
        "best_from": chess.square_name(best_mv.from_square),
        "best_to": chess.square_name(best_mv.to_square),
        "white_eval": round(float(white_eval), 3),
        "coach_backend": ev["coach"],
    }


@app.get("/api/game/{game_id}/review")
def api_review_active_game(game_id: str) -> dict[str, Any]:
    trainer = get_trainer()
    with _games_lock:
        session = _games.get(game_id)
        if session is None:
            raise HTTPException(status_code=404, detail="Game not found")
        moves = [chess.Move.from_uci(u) for u in session.moves_uci]
        start_fen = session.start_fen
        w_name = "Human" if session.human_color == chess.WHITE else f"Bot Gen-{session.bot_generation}"
        b_name = "Human" if session.human_color == chess.BLACK else f"Bot Gen-{session.bot_generation}"
        res_str = (
            "1-0" if session.winner == "white"
            else ("0-1" if session.winner == "black" else ("1/2-1/2" if session.winner == "draw" else "*"))
        )

    pgn = board_to_pgn(moves, white_name=w_name, black_name=b_name, result=res_str, start_fen=start_fen)
    review = trainer.coach.review_game(moves=moves, start_fen=start_fen, pgn_text=pgn)
    return {
        "game": {
            "game_id": game_id,
            "white": w_name,
            "black": b_name,
            "result": res_str,
        },
        "review": review,
    }


@app.get("/api/games/{game_id}/review")
def api_review_saved_game(game_id: str) -> dict[str, Any]:
    trainer = get_trainer()
    try:
        return trainer.review_saved_game(game_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Saved game not found") from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/games/import-pgn")
def api_import_pgn(req: ImportPgnRequest) -> dict[str, Any]:
    trainer = get_trainer()
    if trainer.is_training:
        raise HTTPException(status_code=409, detail="Pause background training before importing a PGN")
    try:
        return trainer.learn_from_pgn(req.pgn, learn=req.learn)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/game/{game_id}/resign")
def api_resign_game(game_id: str) -> dict[str, Any]:
    trainer = get_trainer()
    with _games_lock:
        session = _games.get(game_id)
        if session is None:
            raise HTTPException(status_code=404, detail="Game not found")
        if session.status != "playing":
            return _serialize_session(session, trainer)

        bot_color = not session.human_color
        session.status = "resigned"
        session.winner = "white" if bot_color == chess.WHITE else "black"
        session.termination = "resignation"

        if not session.learned and len(session.records) >= 2:
            summary = trainer.learn_from_human_game(
                records=session.records,
                moves=[chess.Move.from_uci(u) for u in session.moves_uci],
                winner=bot_color,
                human_color=session.human_color,
                termination="resignation",
                start_fen=session.start_fen,
            )
            session.learned = True
            session.learning_summary = summary

        return _serialize_session(session, trainer)


@app.post("/api/training/start")
def api_training_start(req: StartTrainingRequest) -> dict[str, Any]:
    trainer = get_trainer()
    started = trainer.start_background_training(
        num_games=req.num_games,
        sims_per_move=req.sims_per_move,
        mode=req.mode,
        sparring_skill=req.sparring_skill,
    )
    return {"started": started, "status": trainer.get_status()}


@app.post("/api/training/stop")
def api_training_stop() -> dict[str, Any]:
    trainer = get_trainer()
    trainer.stop_background_training()
    return {"stopped": True, "status": trainer.get_status()}


@app.post("/api/training/step")
def api_training_step(req: StepTrainingRequest) -> dict[str, Any]:
    trainer = get_trainer()
    if trainer.is_training:
        raise HTTPException(status_code=409, detail="Background training is currently running")
    if req.mode is not None:
        trainer.config.training_mode = req.mode
    if req.sparring_skill is not None:
        trainer.config.sparring_skill_level = req.sparring_skill
    rec = trainer.play_selfplay_game(
        num_simulations=req.sims_per_move,
        mode=req.mode,
        sparring_skill=req.sparring_skill,
    )
    return {"record": rec, "status": trainer.get_status()}


@app.post("/api/training/evaluate")
def api_training_evaluate() -> dict[str, Any]:
    trainer = get_trainer()
    res = trainer.run_baseline_evaluation()
    return {"evaluation": res, "status": trainer.get_status()}


@app.post("/api/training/reset")
def api_training_reset() -> dict[str, Any]:
    trainer = get_trainer()
    status = trainer.reset()
    with _games_lock:
        _games.clear()
    return {"reset": True, "status": status}
