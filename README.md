# TrainingChestBot

An **AlphaZero-mini** chess bot built with **PyTorch**, **Monte Carlo Tree Search (MCTS)**, and **python-chess** that learns continuously from game to game — both through background self-play and immediately after every game you play against it.

## Key Features

- **Continual Game-by-Game Learning**: Automatically updates the Policy + Value neural network after every human-vs-bot game or training game.
- **Zero-Setup Tactical Coach (with Optional Stockfish Auto-Upgrade)**: Works **100% out of the box** after `pip install -r requirements.txt` using the built-in pure-Python tactical engine, and automatically upgrades to **Stockfish UCI** if Stockfish is installed on your machine.
- **Persistent Brain, Trap Memory & One-Click Reset**:
  - Trained weights, replay buffer, learned trap/opening memory (`knowledge_book.json`), and metrics are persisted automatically under `data/` so the bot remembers blunders and openings across games and restarts.
  - When you punish the bot with a trap or blunder, the Coach records the exact correction in `Memory Bank`, displays the key lessons learned, and recalls the counter-move in future rematches.
  - Progressive MCTS tactical awareness ramps smoothly from `Gen 0` to `Gen 20+` alongside clean coach-verified distillation so real playing strength visibly improves within 10–20 games.
  - Includes a **Reset Brain** button with confirmation dialog in the Web UI (`POST /api/training/reset`) to wipe learned weights and return to `Gen 0` (`100` Elo).
  - Supports **Quick Batch Self-Play** (`+10`, `+25`, `+50`, `+100` games) or continuous background self-play with live progress tracking.
- **Interactive Web Studio**: Click or drag-and-drop chessboard, right-click square highlights & right-drag arrows (including knight L-arrows), promotion picker, live evaluation bar, top MCTS candidate move breakdown, Loss / Elo progression charts, and a built-in **Game Review & Replay** mode (`Best`/`Good`/`Inaccuracy`/`Mistake`/`Blunder` grading, accuracy %, eval graph, and best-move arrows).
- **PGN Import, Custom FEN & Play Hint**: Paste external PGNs to grade and train the bot on them, start games from any FEN position, and request a Coach **Hint** mid-game.
- **Multi-Tier Elo Ladder & Subtree Reuse**: Automatically benchmarks against progressive opponent tiers (`~600`, `~1000`, `~1400` Elo) and reuses MCTS subtrees across consecutive moves for faster, deeper search.
- **Fast Batched MCTS & Copy-Safe Terminal**: Uses batched leaf evaluation (`batch_size=8`) with virtual loss and transposition caching, plus a copy-safe launcher where `Ctrl+C` does not accidentally kill the server (`q` + Enter, `Ctrl+D`, or `Ctrl+X`/`Ctrl+Q` on Windows stops it cleanly).
- **Apple Silicon & CPU Ready**: Automatically trains on `mps` (Apple Silicon GPU) or `cuda` when available, with low-latency CPU MCTS inference.

## How Training Works

- **Default Training (No Extra Software Required)**:
  - The bot's brain is a PyTorch residual network (`ChessResNet`: 4 residual blocks, 64 channels) paired with batched PUCT Monte Carlo Tree Search (`MCTS`) and a disk-backed `ReplayBuffer`.
  - In the default **Coach-Guided** mode, the bot plays games using its own neural network + MCTS, and after each game (self-play or human vs. bot) the **Built-in Tactical Engine** (iterative-deepening alpha-beta + quiescence search + MVV-LVA + 6-piece Piece-Square Tables) reviews positions, catches blunders, and distills corrected policy/value targets into the neural network.
  - You can also switch between **Coach-Guided**, **Sparring vs Coach**, and **Pure Self-Play** directly in the Web UI.
- **Optional: Install Stockfish for Stronger Coaching**:
  - Installing Stockfish is **optional** — everything runs without it. However, if you want Grandmaster-level (~3500 Elo) blunder review and sparring, install Stockfish and the app will detect it automatically (via `PATH` or `STOCKFISH_PATH`):
    - **macOS**: `brew install stockfish`
    - **Ubuntu / Debian**: `sudo apt install stockfish`
    - **Windows**: Download Stockfish and add it to `PATH`, or set `STOCKFISH_PATH=C:\path\to\stockfish.exe`

## Setup

```bash
git clone https://github.com/trietphm06/TrainingChessBot.git
cd TrainingChessBot

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run the Web UI

```bash
.venv/bin/python run.py
```

Open `http://127.0.0.1:8000` in your browser (bound locally to `127.0.0.1`).

## Headless Self-Play Training (CLI)

```bash
.venv/bin/python -m chess_bot.train --games 20 --sims 24 --mode coach --eval
```

## Run Tests

```bash
.venv/bin/pytest -v
```
