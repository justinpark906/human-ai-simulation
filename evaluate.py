"""Evaluates trained PPO models and compares conditions on win rate, reward,
episode duration, and movement-pattern metrics.

Usage:
    python evaluate.py
    python evaluate.py --episodes 500

Writes:
    results/episodes_<condition>_seed<N>.csv  (one row per eval episode)
    results/summary.csv                        (one row per condition/seed)
"""

import argparse
import csv
import os

import numpy as np
from stable_baselines3 import PPO

from run_experiments import CONDITIONS, SEEDS
from train import DEFAULT_MODELS_DIR, DEFAULT_OPPONENT_NAME
from sumo_env import SumoEnv

DEFAULT_NUMBER_OF_EVAL_EPISODES = 300
# Offset from training seeds so evaluation uses episode starts the model
# was never trained on.
BASE_EVAL_SEED = 10_000
RESULTS_DIR = "results"

EPISODE_RECORD_FIELDS = [
    "episode_index", "outcome", "episode_reward", "episode_length",
    "total_contacts", "steps_near_edge", "rule_violation_steps",
]


def evaluate_model(model_path, condition, opponent_name, number_of_episodes, base_seed):
    """Runs the trained model deterministically for number_of_episodes
    episodes against the scripted opponent and returns one record per
    episode."""
    environment = SumoEnv(condition=condition, opponent_name=opponent_name)
    model = PPO.load(model_path)

    episode_records = []
    for episode_index in range(number_of_episodes):
        observation, info = environment.reset(seed=base_seed + episode_index)
        terminated = False
        truncated = False
        episode_reward = 0.0

        while not (terminated or truncated):
            action, _ = model.predict(observation, deterministic=True)
            observation, reward, terminated, truncated, info = environment.step(int(action))
            episode_reward += reward

        episode_records.append({
            "episode_index": episode_index,
            "outcome": info["outcome"],
            "episode_reward": episode_reward,
            "episode_length": info["episode_length"],
            "total_contacts": info["total_contacts"],
            "steps_near_edge": info["steps_near_edge"],
            "rule_violation_steps": info["rule_violation_steps"],
        })

    environment.close()
    return episode_records


def write_episode_records_csv(episode_records, output_path):
    with open(output_path, "w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=EPISODE_RECORD_FIELDS)
        writer.writeheader()
        writer.writerows(episode_records)


def summarize_episode_records(episode_records):
    number_of_episodes = len(episode_records)
    outcomes = [record["outcome"] for record in episode_records]

    return {
        "win_rate": outcomes.count("win") / number_of_episodes,
        "loss_rate": outcomes.count("loss") / number_of_episodes,
        "draw_rate": outcomes.count("draw") / number_of_episodes,
        "mean_reward": float(np.mean([r["episode_reward"] for r in episode_records])),
        "mean_episode_length": float(np.mean([r["episode_length"] for r in episode_records])),
        "mean_contacts": float(np.mean([r["total_contacts"] for r in episode_records])),
        "mean_steps_near_edge": float(np.mean([r["steps_near_edge"] for r in episode_records])),
        "mean_rule_violation_steps": float(np.mean([r["rule_violation_steps"] for r in episode_records])),
    }


def print_condition_summary(condition, per_seed_summaries):
    print(f"--- {condition} (mean +/- std across {len(per_seed_summaries)} seeds) ---")
    metric_names = per_seed_summaries[0].keys()
    for metric_name in metric_names:
        values = np.array([summary[metric_name] for summary in per_seed_summaries])
        print(f"  {metric_name}: {values.mean():.3f} +/- {values.std():.3f}  (per seed: "
              f"{', '.join(f'{v:.3f}' for v in values)})")
    print()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=DEFAULT_NUMBER_OF_EVAL_EPISODES)
    parser.add_argument("--opponent", default=DEFAULT_OPPONENT_NAME)
    parser.add_argument("--models-dir", default=DEFAULT_MODELS_DIR)
    args = parser.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)

    summary_rows = []
    for condition in CONDITIONS:
        per_seed_summaries = []
        for seed in SEEDS:
            run_name = f"{condition}_seed{seed}"
            model_path = os.path.join(args.models_dir, f"{run_name}.zip")

            episode_records = evaluate_model(
                model_path, condition, args.opponent, args.episodes, BASE_EVAL_SEED
            )
            write_episode_records_csv(
                episode_records, os.path.join(RESULTS_DIR, f"episodes_{run_name}.csv")
            )

            summary = summarize_episode_records(episode_records)
            per_seed_summaries.append(summary)
            summary_rows.append({"condition": condition, "seed": seed, **summary})

        print_condition_summary(condition, per_seed_summaries)

    summary_csv_path = os.path.join(RESULTS_DIR, "summary.csv")
    with open(summary_csv_path, "w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=summary_rows[0].keys())
        writer.writeheader()
        writer.writerows(summary_rows)
    print(f"wrote per-seed summary to {summary_csv_path}")


if __name__ == "__main__":
    main()
