# Human-AI Simulation: Do Reward Constraints Change RL Strategy?

**Research question:** How do reward structures and human-imposed behavioral
constraints influence the strategies learned by competitive RL agents?

A PPO agent is trained to play a 2D sumo game (push the opponent out of a
ring) against a scripted opponent, under three reward conditions:

- **baseline** — win (+1) / lose (−1) / draw (0) only
- **idle_penalty** — baseline + a small penalty for standing still too long
- **soft_penalty** — baseline + a small penalty for going too long without touching the opponent

Everything else (environment, opponent, PPO hyperparameters, training budget,
seeds) is held identical across conditions, so any measured difference is
attributable to the reward structure.

## Key finding: a specification-gaming confound, found and fixed

The first full run (30 models, 10 seeds × 3 conditions) looked like a clean
result — some seeds learned to "win" ~95%+ of games. Inspecting footage of
the winning episodes showed **zero physical contact with the opponent in
every win**: the agent was running to the ring's edge and the scripted
opponent, which had no self-preservation logic, chased it off the ring under
its own momentum. The reward ("opponent leaves the ring") was satisfied in a
way that had nothing to do with sumo.

Confirmed this was a pure opponent-exploit, not a general strategy: every one
of the 30 "winning" models scored **0/300** against a held-out, edge-aware
opponent (`smart_charger`). All 30 models were retrained directly against
`smart_charger`, closing the exploit, and the comparison was re-run.

**Result on the clean comparison:**
- No condition ever beats `smart_charger` within budget (0/30 seeds win) — so
  win rate can't be compared.
- But the strategy comparison is clean, and `idle_penalty` shows a real
  effect: idling drops from 20% of steps to 3% of steps (permutation test,
  p = 0.001), with similarly strong effects on idle-streak length
  (p = 0.002) and idle-budget violations (p < 0.001).
- `soft_penalty` (which penalizes lack of contact, not idling) shows **no**
  effect on idling (p = 0.76–0.99) — a specificity check that a constraint
  only changes the behavior it actually targets, not behavior in general.

Full details, metric definitions, and the write-up outline are in
[WRITEUP_GUIDE.md](WRITEUP_GUIDE.md); the raw narrative of how the project
got here (including the exploit discovery) is in [progress.md](progress.md).

## Pipeline

| File | Role |
|---|---|
| [sumo_env.py](sumo_env.py) | Custom Gymnasium environment: 2D ring, momentum/friction physics, reward conditions |
| [scripted_opponents.py](scripted_opponents.py) | Fixed opponents (`charger`, `wanderer`, `defender`, `smart_charger`) |
| [train.py](train.py) | Trains one PPO model (Stable-Baselines3) for a given condition + seed |
| [run_experiments.py](run_experiments.py) | Runs every seed × condition combination, parallelized across cores |
| [evaluate.py](evaluate.py) | Plays each trained model 300 deterministic test games, logs outcomes + movement metrics |
| [analyze.py](analyze.py) | Fisher's exact test (did agents learn to win?) + permutation tests (did strategy change?) + figures |
| [record_videos.py](record_videos.py) | Renders mp4s of trained agents for qualitative inspection |
| [sanity_checks.py](sanity_checks.py) | Physics and scripted-matchup sanity tests |

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python run_experiments.py --jobs 3        # train all conditions x seeds
python evaluate.py                        # 300 test games per model
python analyze.py                         # stats + figures
python record_videos.py --runs baseline_seed1 idle_penalty_seed1
```

## Stack

Python, Gymnasium (custom env), Stable-Baselines3 (PPO), NumPy/SciPy
(Fisher's exact test, permutation tests), Matplotlib.
