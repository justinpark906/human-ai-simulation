"""Trains every condition/seed combination used in the baseline vs.
constrained-reward comparison.

Usage:
    python run_experiments.py                                  # all conditions, 10 seeds, 2M steps
    python run_experiments.py --conditions idle_penalty        # just the new condition
    python run_experiments.py --seeds 0 1 2 --timesteps 300000 # quick, smaller run
    python run_experiments.py --jobs 3                         # train 3 runs at once

Each run uses one CPU core. --jobs runs several at once as separate
processes; each needs a few hundred MB of RAM, so keep it below your free
memory (3 is a safe default on a laptop).
"""

import argparse
import os
import subprocess
import sys
import time

from train import DEFAULT_LOGS_DIR, DEFAULT_MODELS_DIR, DEFAULT_OPPONENT_NAME, train_one_run

# The conditions compared in the study. idle_penalty is the constraint from
# the proposal; soft_penalty is the earlier contact-based stall constraint.
CONDITIONS = ("baseline", "idle_penalty", "soft_penalty")
SEEDS = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9)
DEFAULT_EXPERIMENT_TIMESTEPS = 2_000_000


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--timesteps", type=int, default=DEFAULT_EXPERIMENT_TIMESTEPS)
    parser.add_argument("--opponent", default=DEFAULT_OPPONENT_NAME)
    parser.add_argument("--conditions", nargs="+", default=list(CONDITIONS))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS),
                        help="only (re)train these seeds, e.g. --seeds 3 4 5")
    parser.add_argument("--jobs", type=int, default=1, help="how many runs to train at the same time")
    parser.add_argument("--skip-existing", action="store_true",
                        help="skip runs whose model file already exists in models-dir")
    parser.add_argument("--models-dir", default=DEFAULT_MODELS_DIR,
                        help="where to save models (use a different dir to keep separate from models/, e.g. when training against a different opponent)")
    parser.add_argument("--logs-dir", default=DEFAULT_LOGS_DIR)
    args = parser.parse_args()

    runs = []
    for condition in args.conditions:
        for seed in args.seeds:
            model_path = os.path.join(args.models_dir, f"{condition}_seed{seed}.zip")
            if args.skip_existing and os.path.exists(model_path):
                print(f"skipping {condition}_seed{seed} (already trained)")
                continue
            runs.append((condition, seed))

    if args.jobs <= 1:
        for condition, seed in runs:
            print(f"=== training {condition}_seed{seed} ===")
            start_time = time.time()
            model_path = train_one_run(condition=condition, seed=seed, opponent_name=args.opponent,
                                       total_timesteps=args.timesteps, models_dir=args.models_dir,
                                       logs_dir=args.logs_dir, verbose=0)
            print(f"=== finished {condition}_seed{seed} in {time.time() - start_time:.0f}s -> {model_path} ===")
        return

    # Parallel: launch each run as its own `python train.py` process.
    os.makedirs(args.logs_dir, exist_ok=True)
    pending = list(runs)
    running = []
    while pending or running:
        while pending and len(running) < args.jobs:
            condition, seed = pending.pop(0)
            run_name = f"{condition}_seed{seed}"
            log_file = open(os.path.join(args.logs_dir, f"{run_name}_stdout.txt"), "w")
            process = subprocess.Popen(
                [sys.executable, "train.py", "--condition", condition, "--seed", str(seed),
                 "--opponent", args.opponent, "--timesteps", str(args.timesteps),
                 "--models-dir", args.models_dir, "--logs-dir", args.logs_dir, "--quiet"],
                stdout=log_file, stderr=subprocess.STDOUT,
            )
            running.append((process, run_name, time.time(), log_file))
            print(f"started {run_name}  ({len(pending)} waiting)")
        for entry in list(running):
            process, run_name, start_time, log_file = entry
            if process.poll() is not None:
                log_file.close()
                status = "ok" if process.returncode == 0 else f"FAILED (see {args.logs_dir}/{run_name}_stdout.txt)"
                print(f"finished {run_name} in {time.time() - start_time:.0f}s: {status}")
                running.remove(entry)
        time.sleep(5)


if __name__ == "__main__":
    main()
