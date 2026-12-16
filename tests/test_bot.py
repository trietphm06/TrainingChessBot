from pathlib import Path
import random

import chess
from fastapi.testclient import TestClient
import numpy as np
import pytest
import torch

from chess_bot.coach import TeacherCoach
from chess_bot.config import BotConfig
from chess_bot.encoding import (
    NUM_ACTIONS,
    action_to_move,
    board_to_planes,
    legal_action_mask,
    move_to_action,
)
from chess_bot.mcts import MCTS
from chess_bot.model import ChessResNet
from chess_bot.server import app
import chess_bot.server as server_mod
from chess_bot.trainer import ChessBotTrainer


def test_encoding_roundtrip_random_games():
    rng = random.Random(42)
    for _ in range(5):
        board = chess.Board()
        for _ in range(60):
            if board.is_game_over():
                break
            mask, action_map = legal_action_mask(board)
            legal = list(board.legal_moves)
            assert int(mask.sum()) == len(legal)
            assert len(action_map) == len(legal)

            for mv in legal:
                idx = move_to_action(mv, board.turn)
                assert 0 <= idx < NUM_ACTIONS
                assert mask[idx]
                decoded = action_to_move(idx, board)
                assert decoded == mv

            board.push(rng.choice(legal))


def test_encoding_promotions_castling_en_passant():
    # White & Black promotions (Q, R, B, N), castling, en passant
    fens = [
        "4k3/P7/8/8/8/8/8/4K3 w - - 0 1",          # White promotion
        "4k3/8/8/8/8/8/p7/4K3 b - - 0 1",          # Black promotion
        "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",    # White castling
        "r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1",    # Black castling
        "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1",       # White en passant
        "4k3/8/8/8/3Pp3/8/8/4K3 b - d3 0 1",       # Black en passant
    ]
    for fen in fens:
        board = chess.Board(fen)
        planes = board_to_planes(board)
        assert planes.shape == (18, 8, 8)
        for mv in board.legal_moves:
            idx = move_to_action(mv, board.turn)
            decoded = action_to_move(idx, board)
            assert decoded == mv, f"Mismatch on {fen}: {mv} -> {idx} -> {decoded}"


def test_model_and_mcts_output():
    model = ChessResNet(channels=32, num_res_blocks=2)
    board = chess.Board()
    x = torch.from_numpy(board_to_planes(board)).unsqueeze(0)
    logits, value = model(x)
    assert logits.shape == (1, NUM_ACTIONS)
    assert value.shape == (1, 1)
    assert -1.0 <= float(value.item()) <= 1.0

    mcts = MCTS(model=model, device="cpu")
    res = mcts.search(board, num_simulations=12, temperature=1.0, add_dirichlet=True)
    assert res["move"] in board.legal_moves
    assert np.isclose(res["pi"].sum(), 1.0, atol=1e-4)
    mask, _ = legal_action_mask(board)
    assert np.all(res["pi"][~mask] == 0.0)
    assert len(res["candidates"]) >= 1

    # Verify MCTS subtree reuse works cleanly across moves
    next_board = board.copy()
    next_board.push(res["move"])
    reused = MCTS.advance_root(res["root_node"], res["move"])
    res2 = mcts.search(next_board, num_simulations=8, root_node=reused)
    assert res2["move"] in next_board.legal_moves


def test_mcts_avoids_threefold_repetition():
    model = ChessResNet(channels=32, num_res_blocks=2)
    mcts = MCTS(model=model, device="cpu")
    board = chess.Board()
    # After 7 plies, Black playing f6g8 would immediately create a threefold repetition
    for uci in ["g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1"]:
        board.push(chess.Move.from_uci(uci))

    rep_move = chess.Move.from_uci("f6g8")
    for _ in range(5):
        res = mcts.search(board, num_simulations=12, temperature=0.0, avoid_repetition=True)
        assert res["move"] != rep_move


def test_teacher_coach_blunder_detection():
    coach = TeacherCoach(time_limit=0.02)
    try:
        # White Queen on d1 can capture undefended Black Queen on d5, while a3 is a blunder/miss
        board = chess.Board("4k3/8/8/3q4/8/8/4P3/3QK3 w - - 0 1")
        ev = coach.evaluate_position(board, played_move=chess.Move.from_uci("e2e3"), multipv=2)
        assert ev["best_move"] == chess.Move.from_uci("d1d5")
        assert ev["value"] > 0.5
        assert np.isclose(ev["pi"].sum(), 1.0, atol=1e-4)
        assert ev["is_blunder"] is True
        assert ev["cp_loss"] >= 120.0
    finally:
        coach.close()


def test_trainer_selfplay_and_persistence(tmp_path: Path):
    cfg = BotConfig(
        data_dir=tmp_path / "data",
        checkpoint_dir=tmp_path / "data/checkpoints",
        replay_path=tmp_path / "data/replay_buffer.pt",
        metrics_path=tmp_path / "data/metrics.json",
        knowledge_path=tmp_path / "data/knowledge_book.json",
        games_dir=tmp_path / "data/games",
        channels=32,
        num_res_blocks=2,
        mcts_sims_selfplay=8,
        max_game_plies=24,
        train_steps_per_selfplay_game=2,
        batch_size=8,
        eval_interval_games=999,
        coach_max_positions_per_game=4,
        device="cpu",
    )
    trainer = ChessBotTrainer(cfg)
    assert trainer.generation == 0
    assert trainer.elo_estimate == 100.0

    rec = trainer.play_selfplay_game()
    assert rec["generation"] == 1
    assert trainer.selfplay_games == 1
    assert len(trainer.replay) > 0

    trainer.save_state(save_replay=True)

    reloaded = ChessBotTrainer(cfg)
    assert reloaded.generation == 1
    assert reloaded.selfplay_games == 1
    assert len(reloaded.replay) == len(trainer.replay)
    assert len(reloaded.knowledge_book) == len(trainer.knowledge_book)


def test_knowledge_book_remembers_trap(tmp_path: Path):
    cfg = BotConfig(
        data_dir=tmp_path / "data",
        checkpoint_dir=tmp_path / "data/checkpoints",
        replay_path=tmp_path / "data/replay_buffer.pt",
        metrics_path=tmp_path / "data/metrics.json",
        knowledge_path=tmp_path / "data/knowledge_book.json",
        games_dir=tmp_path / "data/games",
        channels=32,
        num_res_blocks=2,
        train_steps_per_human_game=2,
        batch_size=8,
        eval_interval_games=999,
        device="cpu",
    )
    trainer = ChessBotTrainer(cfg)

    # Simulate human Scholar's-mating the bot after bot blundered g8h6
    ucis = ["e2e4", "e7e5", "d1h5", "b8c6", "f1c4", "g8h6", "h5f7"]
    b = chess.Board()
    records = []
    moves = []
    for u in ucis:
        mv = chess.Move.from_uci(u)
        pi = np.zeros(NUM_ACTIONS, dtype=np.float32)
        pi[move_to_action(mv, b.turn)] = 1.0
        records.append({"planes": board_to_planes(b), "pi": pi, "turn": b.turn})
        moves.append(mv)
        b.push(mv)

    summary = trainer.learn_from_human_game(
        records=records,
        moves=moves,
        winner=chess.WHITE,
        human_color=chess.WHITE,
        termination="checkmate",
    )
    assert summary["blunders_fixed"] >= 1
    assert summary["memories_added"] >= 1
    assert len(summary["lessons"]) >= 1

    # On rematch at the exact trap position, bot recalls a defensive move and avoids g8h6
    rematch_board = chess.Board()
    for u in ["e2e4", "e7e5", "d1h5", "b8c6", "f1c4"]:
        rematch_board.push(chess.Move.from_uci(u))

    res = trainer.select_move(rematch_board, num_simulations=12, temperature=0.0)
    assert res["memory_recalled"] is True
    assert res["move"] != chess.Move.from_uci("g8h6")


def test_web_api_flow(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    cfg = BotConfig(
        data_dir=tmp_path / "data",
        checkpoint_dir=tmp_path / "data/checkpoints",
        replay_path=tmp_path / "data/replay_buffer.pt",
        metrics_path=tmp_path / "data/metrics.json",
        knowledge_path=tmp_path / "data/knowledge_book.json",
        games_dir=tmp_path / "data/games",
        channels=32,
        num_res_blocks=2,
        mcts_sims_selfplay=8,
        mcts_sims_play=8,
        max_game_plies=20,
        train_steps_per_selfplay_game=2,
        train_steps_per_human_game=2,
        batch_size=8,
        eval_interval_games=999,
        coach_max_positions_per_game=4,
        device="cpu",
    )
    test_trainer = ChessBotTrainer(cfg)
    monkeypatch.setattr(server_mod, "_trainer", test_trainer)
    server_mod._games.clear()

    client = TestClient(app)

    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "TrainingChestBot" in r_home.text

    r_new = client.post("/api/game/new", json={"human_color": "white", "bot_sims": 8})
    assert r_new.status_code == 200
    game = r_new.json()
    gid = game["game_id"]
    assert game["status"] == "playing"

    # Human plays e2e4, bot responds automatically
    r_move = client.post(f"/api/game/{gid}/move", json={"uci": "e2e4"})
    assert r_move.status_code == 200
    after_move = r_move.json()
    assert len(after_move["moves_uci"]) == 2
    assert after_move["bot_analysis"] is not None

    # Coach hint endpoint during active play
    r_hint = client.post(f"/api/game/{gid}/hint")
    assert r_hint.status_code == 200
    hint_data = r_hint.json()
    assert len(hint_data["best_uci"]) >= 4
    assert len(hint_data["best_from"]) == 2

    # Active game move-by-move review endpoint
    r_active_rev = client.get(f"/api/game/{gid}/review")
    assert r_active_rev.status_code == 200
    rev_payload = r_active_rev.json()["review"]
    assert len(rev_payload["frames"]) == 3
    assert 0.0 <= rev_payload["white_accuracy"] <= 100.0

    # Resign triggers immediate continual learning
    r_resign = client.post(f"/api/game/{gid}/resign")
    assert r_resign.status_code == 200
    resigned = r_resign.json()
    assert resigned["status"] == "resigned"
    assert resigned["learned"] is True
    assert resigned["learning_summary"]["generation"] == 1
    assert resigned["bot_status"]["human_games"] == 1

    # Import PGN & learn + review
    pgn_sample = "1. e4 e5 2. Qh5 Nc6 3. Bc4 Nf6 4. Qxf7# 1-0"
    r_import = client.post("/api/games/import-pgn", json={"pgn": pgn_sample, "learn": True})
    assert r_import.status_code == 200
    imp = r_import.json()
    assert imp["learned"] is True
    assert imp["review"]["total_plies"] == 7
    assert imp["status"]["generation"] == 2
    imported_id = imp["game_id"]

    # Review saved imported game by ID
    r_saved_rev = client.get(f"/api/games/{imported_id}/review")
    assert r_saved_rev.status_code == 200
    assert len(r_saved_rev.json()["review"]["frames"]) == 8

    # Custom FEN game creation
    custom_fen = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"
    r_fen = client.post("/api/game/new", json={"human_color": "black", "bot_sims": 8, "start_fen": custom_fen})
    assert r_fen.status_code == 200
    assert r_fen.json()["fen"] == custom_fen

    # Single self-play step via API
    r_step = client.post("/api/training/step", json={"sims_per_move": 8})
    assert r_step.status_code == 200
    assert r_step.json()["status"]["generation"] == 3
    assert r_step.json()["status"]["selfplay_games"] == 1

    # Reset brain via API clears memory & returns Elo to fixed 100 baseline
    r_reset = client.post("/api/training/reset")
    assert r_reset.status_code == 200
    reset_status = r_reset.json()["status"]
    assert reset_status["generation"] == 0
    assert reset_status["total_games"] == 0
    assert reset_status["total_positions"] == 0
    assert reset_status["elo_estimate"] == 100.0
    assert not (tmp_path / "data/checkpoints/latest.pt").exists()
