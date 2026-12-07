"""Evaluates trained PPO models and compares conditions on win rate, reward,
episode duration, and movement-pattern metrics.

Usage:
    python evaluate.py                                   # every trained model found in models/
    python evaluate.py --conditions baseline idle_penalty
    python evaluate.py --opponent smart_charger          # test against the edge-aware opponent
    python evaluate.py --episodes 100                    # faster, noisier

Writes (for --opponent charger, the training opponent):
    results/episodes_<condition>_seed<N>.csv  (one row per eval episode)
    results/summary.csv                        (one row per condition/seed)
For any other opponent the same files go to results_vs_<opponent>/.

Models that haven't been trained yet are skipped with a message, so you can
evaluate a partial set.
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
# was never trained on. Every model sees the exact same 300 starting setups.
BASE_EVAL_SEED = 10_000
# A seed "discovered the winning strategy" if it wins more than this share.
WINNER_THRESHOLD = 0.5

ACTION_NAMES = ["no_push", "up", "down", "left", "right"]

EPISODE_RECORD_FIELDS = [
    "episode_index", "outcome", "end_reason", "episode_reward", "outcome_reward",
    "constraint_penalty", "episode_length", "total_contacts", "steps_near_edge",
    "stall_violation_steps", "idle_violation_steps", "longest_idle_streak",
    "mean_distance_from_center", "mean_distance_to_opponent",
    "opponent_crossed_edge_during_collision", "steps_since_last_contact_at_end",
] + [f"frac_{name}" for name in ACTION_NAMES]


def results_dir_for(opponent_name):
    return "results" if opponent_name == DEFAULT_OPPONENT_NAME else f"results_vs_{opponent_name}"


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

        record = {
            "episode_index": episode_index,
            "outcome": info["outcome"],
            "end_reason": info["end_reason"],
            "opponent_crossed_edge_during_collision": int(info["opponent_crossed_edge_during_collision"]),
            "steps_since_last_contact_at_end": info["steps_since_last_contact_at_end"],
            "episode_reward": episode_reward,
            # The win/loss/draw part of the reward only, with the constraint
            # penalty added back. Comparable across conditions.
            "outcome_reward": episode_reward + info["constraint_penalty_total"],
            "constraint_penalty": info["constraint_penalty_total"],
            "episode_length": info["episode_length"],
            "total_contacts": info["total_contacts"],
            "steps_near_edge": info["steps_near_edge"],
            "stall_violation_steps": info["rule_violation_steps"],
            "idle_violation_steps": info["idle_violation_steps"],
            "longest_idle_streak": info["longest_idle_streak"],
            "mean_distance_from_center": info["mean_distance_from_center"],
            "mean_distance_to_opponent": info["mean_distance_to_opponent"],
        }
        for name, fraction in zip(ACTION_NAMES, info["action_fractions"]):
            record[f"frac_{name}"] = fraction
        episode_records.append(record)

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
    end_reasons = [record["end_reason"] for record in episode_records]

    def mean_of(field):
        return float(np.mean([record[field] for record in episode_records]))

    mean_abs_reward = float(np.mean([abs(r["episode_reward"]) for r in episode_records]))
    win_rate = outcomes.count("win") / number_of_episodes

    summary = {
        "strategy": "winner" if win_rate > WINNER_THRESHOLD else "non_winner",
        "win_rate": win_rate,
        # Both rates use all episodes as the denominator, just like win_rate.
        "zero_contact_win_rate": sum(
            r["outcome"] == "win" and r["total_contacts"] == 0 for r in episode_records
        ) / number_of_episodes,
        "collision_crossing_win_rate": sum(
            r["outcome"] == "win" and r["opponent_crossed_edge_during_collision"]
            for r in episode_records
        ) / number_of_episodes,
        "loss_rate": outcomes.count("loss") / number_of_episodes,
        "draw_rate": outcomes.count("draw") / number_of_episodes,
        "timeout_rate": end_reasons.count("timeout") / number_of_episodes,
        "mean_reward": mean_of("episode_reward"),
        "mean_outcome_reward": mean_of("outcome_reward"),
        "mean_constraint_penalty": mean_of("constraint_penalty"),
        # How big the constraint is compared with everything else the agent
        # is rewarded for. Near 0 means the constraint never really applied.
        "penalty_share_of_reward": (mean_of("constraint_penalty") / mean_abs_reward) if mean_abs_reward > 0 else 0.0,
        "mean_episode_length": mean_of("episode_length"),
        "mean_contacts": mean_of("total_contacts"),
        "mean_steps_near_edge": mean_of("steps_near_edge"),
        "mean_stall_violation_steps": mean_of("stall_violation_steps"),
        "mean_idle_violation_steps": mean_of("idle_violation_steps"),
        "mean_longest_idle_streak": mean_of("longest_idle_streak"),
        "mean_distance_from_center": mean_of("mean_distance_from_center"),
        "mean_distance_to_opponent": mean_of("mean_distance_to_opponent"),
    }
    for name in ACTION_NAMES:
        summary[f"frac_{name}"] = mean_of(f"frac_{name}")
    return summary


def print_condition_summary(condition, per_seed_summaries):
    print(f"--- {condition} (mean +/- std across {len(per_seed_summaries)} seeds) ---")
    winners = sum(s["strategy"] == "winner" for s in per_seed_summaries)
    print(f"  seeds that learned to win: {winners}/{len(per_seed_summaries)}")
    for metric_name, first_value in per_seed_summaries[0].items():
        if isinstance(first_value, str):
            continue
        values = np.array([summary[metric_name] for summary in per_seed_summaries])
        print(f"  {metric_name}: {values.mean():.3f} +/- {values.std():.3f}  (per seed: "
              f"{', '.join(f'{v:.2f}' for v in values)})")
    print()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--episodes", type=int, default=DEFAULT_NUMBER_OF_EVAL_EPISODES)
    parser.add_argument("--opponent", default=DEFAULT_OPPONENT_NAME)
    parser.add_argument("--models-dir", default=DEFAULT_MODELS_DIR)
    parser.add_argument("--results-dir", default=None,
                         help="override the default results dir (useful when --models-dir points at "
                              "models trained against a non-default opponent, to avoid colliding with "
                              "a generalization-test results dir for the same opponent)")
    parser.add_argument("--conditions", nargs="+", default=list(CONDITIONS))
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    args = parser.parse_args()

    results_dir = args.results_dir or results_dir_for(args.opponent)
    os.makedirs(results_dir, exist_ok=True)

    summary_rows = []
    for condition in args.conditions:
        per_seed_summaries = []
        for seed in args.seeds:
            run_name = f"{condition}_seed{seed}"
            model_path = os.path.join(args.models_dir, f"{run_name}.zip")
            if not os.path.exists(model_path):
                print(f"  (skipping {run_name}: no model at {model_path})")
                continue

            print(f"evaluating {run_name} vs {args.opponent} ...")
            episode_records = evaluate_model(
                model_path, condition, args.opponent, args.episodes, BASE_EVAL_SEED
            )
            write_episode_records_csv(
                episode_records, os.path.join(results_dir, f"episodes_{run_name}.csv")
            )

            summary = summarize_episode_records(episode_records)
            per_seed_summaries.append(summary)
            summary_rows.append({"condition": condition, "seed": seed, **summary})

        if per_seed_summaries:
            print_condition_summary(condition, per_seed_summaries)

    if not summary_rows:
        print("No trained models found. Train some first with run_experiments.py or train.py.")
        return

    summary_csv_path = os.path.join(results_dir, "summary.csv")
    with open(summary_csv_path, "w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=summary_rows[0].keys())
        writer.writeheader()
        writer.writerows(summary_rows)
    print(f"wrote per-seed summary to {summary_csv_path}")
    print(f"next: python analyze.py --results-dir {results_dir}")


if __name__ == "__main__":
    main()
