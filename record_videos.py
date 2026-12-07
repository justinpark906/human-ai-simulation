"""Records mp4s of trained PPO models playing against a scripted opponent,
for qualitative inspection of the strategies each run learned.

Usage:
    python record_videos.py --runs baseline_seed0 baseline_seed1 soft_penalty_seed0
"""

import argparse
import os

from stable_baselines3 import PPO

import sumo_env
from sumo_env import SumoEnv
from train import DEFAULT_MODELS_DIR, DEFAULT_OPPONENT_NAME

DEFAULT_VIDEO_SEED = 10_000
VIDEOS_DIR = "videos"


def record_video_for_run(run_name, condition, opponent_name, models_dir, seed):
    model_path = os.path.join(models_dir, f"{run_name}.zip")
    model = PPO.load(model_path)

    environment = SumoEnv(condition=condition, opponent_name=opponent_name, render_mode="rgb_array")

    def policy_function(observation):
        action, _ = model.predict(observation, deterministic=True)
        return int(action)

    os.makedirs(VIDEOS_DIR, exist_ok=True)
    video_path = os.path.join(VIDEOS_DIR, f"trained_{run_name}.mp4")
    info = sumo_env.run_episode_and_save_video(environment, policy_function, video_path, seed=seed)
    environment.close()

    return video_path, info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", required=True,
                         help="run names, e.g. baseline_seed0 soft_penalty_seed1")
    parser.add_argument("--opponent", default=DEFAULT_OPPONENT_NAME)
    parser.add_argument("--models-dir", default=DEFAULT_MODELS_DIR)
    parser.add_argument("--seed", type=int, default=DEFAULT_VIDEO_SEED)
    args = parser.parse_args()

    for run_name in args.runs:
        condition = run_name.rsplit("_seed", 1)[0]
        video_path, info = record_video_for_run(
            run_name, condition, args.opponent, args.models_dir, args.seed
        )
        print(f"{run_name}: saved {video_path}  outcome={info.get('outcome')}  "
              f"length={info.get('episode_length')}  contacts={info.get('total_contacts')}  "
              f"collision_crossing_win={info.get('opponent_crossed_edge_during_collision')}")


if __name__ == "__main__":
    main()
