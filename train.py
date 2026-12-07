"""Trains a PPO agent on SumoEnv for a given reward condition and seed.

Usage (single run):
    python train.py --condition baseline --seed 0
    python train.py --condition soft_penalty --seed 0 --timesteps 300000

See run_experiments.py to train every condition/seed combination used in
the actual comparison. Each run logs reward and constraint exposure per
completed training episode in its monitor.csv.
"""

import argparse
import os

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor

import sumo_env
from sumo_env import SumoEnv

DEFAULT_TOTAL_TIMESTEPS = 300_000
DEFAULT_OPPONENT_NAME = "charger"
DEFAULT_MODELS_DIR = "models"
DEFAULT_LOGS_DIR = "logs"
# SB3's PPO default is 0.0 (no entropy bonus), which let early runs collapse
# into a low-entropy "sit still near the center" policy that trivially
# satisfies the stall rule without ever attempting to win. A small entropy
# bonus keeps exploration alive for longer, applied identically across every
# condition so it does not bias the comparison.
DEFAULT_ENTROPY_COEFFICIENT = 0.01


def train_one_run(condition, seed, opponent_name=DEFAULT_OPPONENT_NAME,
                   total_timesteps=DEFAULT_TOTAL_TIMESTEPS,
                   models_dir=DEFAULT_MODELS_DIR, logs_dir=DEFAULT_LOGS_DIR,
                   entropy_coefficient=DEFAULT_ENTROPY_COEFFICIENT, verbose=1):
    """Trains one PPO model and saves it. Returns the saved model's path.

    Every run uses identical PPO hyperparameters, network architecture, and
    training budget; only `condition`, `seed`, and `opponent_name` vary, so
    that comparisons across conditions isolate the effect of the reward
    structure rather than confounding it with training setup differences.
    """
    run_name = f"{condition}_seed{seed}"
    os.makedirs(models_dir, exist_ok=True)
    run_logs_dir = os.path.join(logs_dir, run_name)
    os.makedirs(run_logs_dir, exist_ok=True)

    environment = SumoEnv(condition=condition, opponent_name=opponent_name)
    environment = Monitor(
        environment,
        filename=os.path.join(run_logs_dir, "monitor.csv"),
        info_keywords=(
            "rule_violation_steps",
            "idle_violation_steps",
            "constraint_penalty_steps",
            "constraint_penalty_total",
        ),
    )

    model = PPO("MlpPolicy", environment, seed=seed, verbose=verbose, ent_coef=entropy_coefficient)
    model.learn(total_timesteps=total_timesteps)

    model_path = os.path.join(models_dir, f"{run_name}.zip")
    model.save(model_path)
    environment.close()

    return model_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--condition", choices=sumo_env.VALID_CONDITIONS, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--opponent", choices=sumo_env.VALID_OPPONENT_NAMES,
                         default=DEFAULT_OPPONENT_NAME)
    parser.add_argument("--timesteps", type=int, default=DEFAULT_TOTAL_TIMESTEPS)
    parser.add_argument("--models-dir", default=DEFAULT_MODELS_DIR)
    parser.add_argument("--logs-dir", default=DEFAULT_LOGS_DIR)
    parser.add_argument("--ent-coef", type=float, default=DEFAULT_ENTROPY_COEFFICIENT)
    parser.add_argument("--quiet", action="store_true", help="don't print PPO's training tables")
    args = parser.parse_args()

    model_path = train_one_run(
        condition=args.condition,
        seed=args.seed,
        opponent_name=args.opponent,
        total_timesteps=args.timesteps,
        models_dir=args.models_dir,
        logs_dir=args.logs_dir,
        entropy_coefficient=args.ent_coef,
        verbose=0 if args.quiet else 1,
    )
    print(f"saved model to {model_path}")


if __name__ == "__main__":
    main()
