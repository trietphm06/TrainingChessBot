"""CLI entry point for headless self-play training and evaluation."""

from __future__ import annotations

import argparse
from .config import BotConfig
from .trainer import ChessBotTrainer


def main() -> None:
    parser = argparse.ArgumentParser(description="Train TrainingChestBot via AlphaZero-mini self-play.")
    parser.add_argument("--games", type=int, default=10, help="Number of self-play games to run.")
    parser.add_argument("--sims", type=int, default=24, help="MCTS simulations per move during self-play.")
    parser.add_argument("--elo", type=float, default=None, help="Set initial/starting Elo rating (50-3000).")
    parser.add_argument("--eval", action="store_true", help="Run baseline evaluation after training.")
    args = parser.parse_args()

    cfg = BotConfig()
    trainer = ChessBotTrainer(cfg)
    if args.elo is not None:
        trainer.set_initial_elo(args.elo)
    print(
        f"Starting TrainingChestBot | gen={trainer.generation} | "
        f"train_device={trainer.train_device} | replay={len(trainer.replay)}"
    )

    for i in range(1, args.games + 1):
        rec = trainer.play_selfplay_game(num_simulations=args.sims)
        print(
            f"[{i}/{args.games}] Gen {rec['generation']} | "
            f"Result {rec['game_result']} ({rec['termination']}, {rec['plies']} plies) | "
            f"Loss={rec['total_loss']:.4f} (P={rec['policy_loss']:.4f}, V={rec['value_loss']:.4f}) | "
            f"Elo~{rec['elo_estimate']}"
        )

    if args.eval:
        ev = trainer.run_baseline_evaluation()
        print(f"Baseline Evaluation: win_rate={ev['baseline_win_rate']:.1%}, elo~{ev['elo_estimate']}")

    trainer.save_state(save_replay=True)


if __name__ == "__main__":
    main()
