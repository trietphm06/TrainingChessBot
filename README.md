# TrainingChestBot

An **AlphaZero-mini** chess bot built with **PyTorch**, **Monte Carlo Tree Search (MCTS)**, and **python-chess** that learns continuously from game to game — both through background self-play and immediately after every game you play against it.

## Key Features

- **Continual Game-by-Game Learning**: Automatically updates the Policy + Value neural network after every human-vs-bot game or training game.
- **Stockfish-Guided Coaching (with Built-in Tactical Fallback)**: Supports three training modes (`Coach-Guided`, `Sparring vs Coach`, and `Pure Self-Play`). When `stockfish` is installed on your system (or specified via `STOCKFISH_PATH`), Stockfish reviews games after play, flags blunders, and distills strong policy/value targets into the neural network; otherwise a built-in tactical alpha-beta coach is used automatically.
- **Persistent Brain & One-Click Reset**:
  - Trained weights, replay buffer, and metrics are persisted automatically under `data/` (`checkpoints/latest.pt`, `replay_buffer.npz`, `metrics.json`) so the bot remembers what it learned across restarts.
  - Includes a **Start Elo** control (`50–3000`, default `100`) and a **Reset Brain** button with confirmation dialog in the Web UI (`POST /api/training/elo`, `POST /api/training/reset`) to wipe learned weights and return to `Gen 0`.
  - Supports **Quick Batch Self-Play** (`+10`, `+25`, `+50`, `+100` games) or continuous background self-play with live progress tracking.
- **Interactive Web Studio**: Click or drag-and-drop chessboard, right-click square highlights & right-drag arrows (including knight L-arrows), promotion picker, live evaluation bar, top MCTS candidate move breakdown, Loss / Elo progression charts, and PGN game history replay.
- **Fast Batched MCTS & Copy-Safe Terminal**: Uses batched leaf evaluation (`batch_size=8`) with virtual loss and transposition caching, plus a copy-safe launcher where `Ctrl+C` does not accidentally kill the server (`q` + Enter, `Ctrl+D`, or `Ctrl+X`/`Ctrl+Q` on Windows stops it cleanly).
- **Apple Silicon & CPU Ready**: Automatically trains on `mps` (Apple Silicon GPU) or `cuda` when available, with low-latency CPU MCTS inference.

## Setup

```bash
git clone https://github.com/trietphm06/TrainingChessBot.git
cd TrainingChessBot

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Optional (recommended for GM-level coaching): install Stockfish
# macOS: brew install stockfish
# Ubuntu/Debian: sudo apt install stockfish
# Windows: download Stockfish and add to PATH or set STOCKFISH_PATH
```

## Run the Web UI

```bash
.venv/bin/python run.py
```

Open `http://127.0.0.1:8000` in your browser (bound locally to `127.0.0.1`).

## Headless Self-Play Training (CLI)

```bash
.venv/bin/python -m chess_bot.train --games 20 --sims 48 --eval
```

## Run Tests

```bash
.venv/bin/pytest -v
```
