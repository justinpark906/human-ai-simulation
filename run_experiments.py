"""Trains every condition/seed combination used in the baseline vs.
constrained-reward comparison.

Usage:
    python run_experiments.py
    python run_experiments.py --timesteps 300000
"""

import argparse
import time

from train import DEFAULT_OPPONENT_NAME, DEFAULT_TOTAL_TIMESTEPS, train_one_run

CONDITIONS = ("baseline", "soft_penalty")
SEEDS = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timesteps", type=int, default=DEFAULT_TOTAL_TIMESTEPS)
    parser.add_argument("--opponent", default=DEFAULT_OPPONENT_NAME)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS),
                         help="only (re)train these seeds, e.g. --seeds 3 4 5")
    args = parser.parse_args()

    for condition in CONDITIONS:
        for seed in args.seeds:
            run_name = f"{condition}_seed{seed}"
            print(f"=== training {run_name} ===")
            start_time = time.time()
            model_path = train_one_run(
                condition=condition,
                seed=seed,
                opponent_name=args.opponent,
                total_timesteps=args.timesteps,
            )
            elapsed_seconds = time.time() - start_time
            print(f"=== finished {run_name} in {elapsed_seconds:.0f}s -> {model_path} ===\n")


if __name__ == "__main__":
    main()
