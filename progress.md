# Project progress log

**Objective:** Study how reward structures and human-imposed behavioral constraints influence the strategies learned by competitive RL agents. We train a PPO agent in a 2D sumo ring against a scripted opponent under two reward conditions — `baseline` (win/loss/draw only) and `soft_penalty` (baseline plus a small penalty for going too long without touching the opponent, a "stalling" constraint) — and compare win rate, reward, episode duration, and movement patterns between the two conditions to see whether the constraint changes the strategy the agent learns.

## Status as of 2026-12-04: code updated, re-run needed

**Corrections to the 11-30 conclusions below** (details in `WRITEUP_GUIDE.md` §5):
- The stall constraint (`soft_penalty`) almost never fired: at most ~0.027 penalty per game vs ±1 for a win, most seeds 0. So the 11-30 run does not test the effect of a constraint.
- The "2.8x more contacts" gap comes from one seed (soft_penalty seed 7). Winners-only medians are ~6.5 vs ~7.0.
- Non-winning seeds are in a shoving stalemate (40–300 contacts/game), not passive avoidance.
- The `models/` and `logs/` folders from that run were never committed (gitignored), so they need to be recovered from the training machine or retrained.

**Code changes:**
- New `idle_penalty` condition = the proposal's constraint: −0.01 per step while the agent chose "no push" on >10 of its last 20 steps. A pilot showed the literal "11+ in a row" rule never fires during training (sampled actions rarely repeat 11 times), so it uses a window. See `WRITEUP_GUIDE.md` §7.
- `evaluate.py` now records movement patterns (action mix, idle streaks, distances), the constraint penalty paid, and timeout vs mutual-ring-out draws. It skips untrained models.
- New `analyze.py`: Q0 (did the constraint apply?), Q1 (winner counts + Fisher), Q2 (movement metrics + permutation tests), and figures.
- New `smart_charger` opponent (edge-aware) for a held-out generalization test: `python evaluate.py --opponent smart_charger`.
- `run_experiments.py`: `--conditions`, `--jobs N` (parallel), `--skip-existing`. Default conditions are now baseline, idle_penalty, soft_penalty.
- `requirements.txt`: gymnasium pinned below 1.2 (newer versions crash on Python 3.10.6); matplotlib added.

**Next:** `caffeinate -i python run_experiments.py --jobs 3` (~2.5 h), then `python evaluate.py`, `python evaluate.py --opponent smart_charger`, `python analyze.py`, and record videos of a few winners/non-winners per condition.

## Status as of 2026-11-30, ~6:00 PM (superseded in part, see above) — final 10-seed results are in

All 20 models (10 seeds x 2 conditions, 2M timesteps each) are trained and evaluated (300 episodes/seed). Full numbers are in `results/summary.csv` and `results/episodes_*.csv`.

**Win-discovery rate (seeds that learned to win >50% of episodes, vs. collapsing to the passive draw):**
- baseline: 6/10 seeds
- soft_penalty: 7/10 seeds
- Fisher's exact test on this 6-vs-7 split: **p = 1.0** — no evidence the constraint changes whether an agent discovers the winning strategy at all. Essentially identical rates.

**Among the seeds that did learn to win, contact count with the opponent during the winning episodes:**
- baseline winners (n=6): mean 7.9 contacts/episode
- soft_penalty winners (n=7): mean 21.9 contacts/episode
- Mann-Whitney U test: z = -1.43, p ≈ 0.15 — a 2.8x difference in the same direction as the earlier 3-seed run, but not statistically significant at n=6 vs n=7. Suggestive, not confirmed.

**Other descriptive numbers (10-seed means ± std):**
| metric | baseline | soft_penalty |
|---|---|---|
| win rate | 0.576 ± 0.470 | 0.632 ± 0.417 |
| draw rate | 0.401 ± 0.486 | 0.320 ± 0.436 |
| mean reward | 0.432 ± 0.602 | 0.486 ± 0.529 |
| mean episode length | 302.6 ± 242.1 | 271.9 ± 216.7 |
| mean steps near edge | 33.4 ± 19.7 | 51.1 ± 41.1 |
| mean rule-violation steps | 0.594 ± 0.910 | 0.357 ± 0.646 |

**Conclusion so far:** the stalling constraint (`soft_penalty`) does not change *whether* PPO discovers the winning (matador-exploit) strategy versus collapsing into a passive stalemate — that split is essentially a coin flip regardless of condition, driven by random seed/initialization, not by the reward structure. The one real trace of the constraint's effect is a non-significant but consistent trend toward more incidental contact during winning play, plausibly because the constraint forces occasional contact to reset the stall counter even while executing the same underlying "lure to the wall" maneuver. In short: the constraint shapes micro-behavior (how much it touches the opponent) without changing the macro-strategy it adopts (whether/how it wins).

## Status as of 2026-11-30, ~4:15 PM (superseded by above)

Currently training the last of 20 total models (10 seeds x 2 conditions) at 2,000,000 timesteps each, running 3 in parallel to speed things up. Once training finishes, `evaluate.py` will be run across all 10 seeds per condition to get the final statistical comparison.

## What's been built (all already working)

- `sumo_env.py` / `scripted_opponents.py` / `sanity_checks.py` — the environment, scripted opponents (charger/wanderer/defender), and physics/matchup sanity checks. These existed before this session and all passed.
- `train.py` — trains one PPO model for a given condition + seed.
- `run_experiments.py` — trains every seed/condition combination in one call.
- `evaluate.py` — runs trained models deterministically for N episodes against the scripted opponent and reports win/loss/draw rate, reward, episode length, contacts, edge time, and rule-violation steps.
- `record_videos.py` — saves an mp4 of a trained model playing, for qualitative/visual inspection.

## Timeline of what happened and why

1. **Built the training/eval/video pipeline** (above), smoke-tested it on a tiny budget, and fixed one bug (model-predicted actions needed to be cast to plain `int`).

2. **First real run: 3 seeds/condition, 500k timesteps.** Result: most runs collapsed into a passive "sit near the center, never commit, time out as a draw" strategy instead of actually playing sumo. Only 1 of 6 runs learned to win.

3. **Diagnosed and tried two fixes**, both applied identically across conditions so they don't bias the comparison:
   - Added an entropy bonus (`ent_coef=0.01`) to PPO to fight premature convergence to the passive policy.
   - Added a `TIMEOUT_DRAW_PENALTY` in `sumo_env.py` so timing out into a draw is no longer reward-neutral (previously 0 reward, now a small negative), since a free, risk-free draw was an easy attractor.
   - **Neither fix eliminated the collapse** — it kept happening at similar rates.

4. **Trained much longer (2M timesteps/run) to rule out "just needs more samples."** Result revealed the real pattern: outcomes are **bimodal by random seed, not by condition** — about 1 in 3 seeds (regardless of baseline vs. soft_penalty) discovers a strategy that wins ~95-99% of the time, the rest still collapse to the passive draw. This replicated across all three training configurations tried so far, so it looks structural to the task, not a tunable bug.

5. **Extracted video frames of the winning episodes and found something important: `total_contacts = 0` in every recorded win.** The agent never physically pushes the opponent. Instead, it retreats in a straight line to the ring wall, and the scripted `charger` opponent — which has no self-preservation or edge-avoidance logic (unlike `wanderer`/`defender`) — chases it at full speed and runs itself off the ring edge from its own momentum. This is a genuine exploit of the opponent's scripted logic, not the intended "push the opponent out" sumo mechanic — a good concrete example for the specification-gaming angle in the proposal's sources.

6. **One real condition-driven difference found so far:** among the seeds that do learn to win, the `soft_penalty` winner made contact ~23 times per episode vs. only ~6 for the `baseline` winner — consistent with the stall constraint forcing occasional contact to reset its stall counter, even while executing the same underlying "lure to the wall" maneuver.

7. **Decided to scale from 3 to 10 seeds per condition** (20 models total) to get a statistically meaningful estimate of whether the *proportion* of seeds that discover the win-via-exploit strategy actually differs between conditions, since 3 seeds wasn't enough to tell (it was tied 1-of-3 vs. 1-of-3).

8. **Sped up training** by running multiple seeds as parallel OS processes instead of one at a time sequentially (each run only uses one CPU core; the Mac has 11, mostly idle). Capped at 3 concurrent processes because of a tighter constraint: available RAM (18GB total, already ~17GB used by Firefox/VS Code/etc., so only ~100-300MB genuinely free at any time) — not because of a GPU limitation (GPU is correctly unused; MLP+PPO is CPU-appropriate).

## Open questions / decisions still ahead

- Once the full 10-seed comparison is in: decide whether to report the matador exploit as-is (interesting specification-gaming finding) or patch `charger` to add edge-avoidance logic (like `wanderer`/`defender` already have) and re-run for a "cleaner" pushing-based comparison. Given the Dec 3-5 "run experiments" and Dec 6-7 "analyze + present" roadmap windows, this is a real time-tradeoff decision.
- The actual implemented reward (`±1/0` plus the stall and timeout-draw penalties) differs in scale and exact mechanic from the original proposal text ("+100/-100/0", "-1 per step idle beyond 10") — the write-up's methods section should describe what's actually implemented, not the original pitch language.
