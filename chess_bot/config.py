from dataclasses import dataclass
from pathlib import Path
import torch


def detect_device() -> str:
    """Select the fastest available PyTorch compute device."""
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@dataclass
class BotConfig:
    """Configuration for AlphaZero-mini network, MCTS, and continual learning."""

    # Paths
    data_dir: Path = Path("data")
    checkpoint_dir: Path = Path("data/checkpoints")
    replay_path: Path = Path("data/replay_buffer.pt")
    metrics_path: Path = Path("data/metrics.json")
    knowledge_path: Path = Path("data/knowledge_book.json")
    games_dir: Path = Path("data/games")

    # Neural Network (compact ResNet tuned for laptop CPU/MPS responsiveness)
    input_planes: int = 18
    num_res_blocks: int = 4
    channels: int = 64

    # MCTS
    mcts_sims_selfplay: int = 24
    mcts_sims_play: int = 48
    c_puct: float = 1.5
    dirichlet_alpha: float = 0.3
    dirichlet_epsilon: float = 0.25
    temp_threshold_plies: int = 24
    max_game_plies: int = 120
    repetition_contempt: float = 0.15

    # Training / Continual Learning
    replay_capacity: int = 25000
    batch_size: int = 64
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    grad_clip_norm: float = 1.0
    train_steps_per_selfplay_game: int = 16
    train_steps_per_human_game: int = 24
    human_sample_repeat: int = 3
    eval_interval_games: int = 5
    eval_games: int = 4
    eval_mcts_sims: int = 24
    baseline_depth: int = 1
    initial_elo: float = 100.0
    min_elo: float = 100.0
    baseline_elo: float = 600.0
    human_elo_anchor: float = 800.0

    # Stockfish / Tactical Coach Distillation
    training_mode: str = "coach"  # "coach" | "sparring" | "selfplay"
    stockfish_path: str | None = None
    coach_time_limit: float = 0.015
    coach_max_positions_per_game: int = 32
    sparring_skill_level: int = 1
    max_knowledge_entries: int = 5000

    # Device
    device: str = ""

    def __post_init__(self) -> None:
        if not self.device:
            self.device = detect_device()
        self.data_dir = Path(self.data_dir)
        self.checkpoint_dir = Path(self.checkpoint_dir)
        self.replay_path = Path(self.replay_path)
        self.metrics_path = Path(self.metrics_path)
        self.knowledge_path = Path(self.knowledge_path)
        self.games_dir = Path(self.games_dir)

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.games_dir.mkdir(parents=True, exist_ok=True)
