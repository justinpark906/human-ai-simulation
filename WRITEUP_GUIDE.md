# Write-up guide: from research question to code to results

This file connects the proposal to the code, explains every metric, says how to
run things yourself, and lays out what the final write-up should contain.

---

## 1. Research question → experiment → code

**RQ:** *How do reward structures and human-imposed behavioral constraints
influence the strategies developed by competitive RL agents?*

The experiment answers it by **changing one thing (the reward) and holding
everything else fixed**, then comparing what the agents learned:

```
            same game, same opponent, same PPO, same budget, same 10 seeds
                                      │
           ┌──────────────────────────┼──────────────────────────┐
     baseline                   idle_penalty                soft_penalty
   (win/loss only)     (+ "don't stand still" rule)   (+ "keep touching" rule)
           │                          │                          │
           └───────── 300 identical test games per trained agent ┘
                                      │
          compare: did they win? did they win as often? did they MOVE differently?
```

| What the proposal says | Where it lives in the code | Notes |
|---|---|---|
| "a simple 2D sumo game… circular arena" | [sumo_env.py](sumo_env.py) `SumoEnv` | Ring radius 300, discs radius 20, simple momentum + friction physics, max 600 steps per game |
| "sees both agents' positions and speeds" | `SumoEnv._build_observation` | 10 numbers: own position & velocity, opponent's position & velocity *relative to you*, both distances to the edge |
| "move up, down, left, right, or stay in place" | `ACTION_TO_DIRECTION` | 5 actions. "Stay in place" = **no push**: you stop accelerating, but keep coasting until friction stops you |
| "scripted opponent always moves toward it… never learns" | [scripted_opponents.py](scripted_opponents.py) `charger` | Heads toward the agent, random action 10% of the time. **No edge awareness**, which is what makes the exploit possible (§5) |
| "+100 push out, −100 pushed out, 0 draw" | `SumoEnv.step` | Implemented as **+1 / −1 / 0** (same thing, scaled ÷100). **Plus** a timeout draw gives **−0.3** in *every* condition. This was added because otherwise agents settled for stalemates |
| "Baseline agent receives only this reward" | condition `"baseline"` | |
| "Constrained agent loses 1 point for every timestep it stays still beyond 10 in a row" | condition `"idle_penalty"`, `IDLE_LIMIT = 10`, `IDLE_WINDOW = 20`, `DEFAULT_IDLE_PENALTY_WEIGHT = 0.01` | −0.01 on the ±1 scale = −1 on the ±100 scale. "Idle" = choosing *no push*. The penalty applies on every step where the agent idled on **more than 10 of its last 20 steps**. Why not "in a row": see §7 |
| *(not in proposal; an earlier version of the code)* | condition `"soft_penalty"` | −0.01 per step after **100 steps without touching** the opponent. The first 20 training runs used this |
| "trained with PPO… Stable-Baselines3" | [train.py](train.py) | Default PPO + small entropy bonus (0.01), identical for every condition |
| "same environment, opponent, algorithm, budget… multiple seeds" | [run_experiments.py](run_experiments.py) | 10 seeds × each condition, 2M training steps each |
| "evaluated against the same scripted opponent under identical test conditions" | [evaluate.py](evaluate.py) | Every agent plays the **same 300 starting setups** (`BASE_EVAL_SEED`), with deterministic actions |
| "measure win rate, reward, episode duration, movement patterns" | [evaluate.py](evaluate.py) → `results/*.csv` | See the metric glossary (§3) |
| "find unexpected behaviors with pre-decided metrics and qualitative inspection" | [analyze.py](analyze.py) (metrics), [record_videos.py](record_videos.py) (inspection) | |
| "adaptive vs fixed opponents / self-play if time" | not implemented | `smart_charger` is a held-out *fixed* opponent, not self-play |

### Three sub-questions the RQ breaks into (and how each is measured)

| Sub-question | Measured by | Script output |
|---|---|---|
| **Q0. Did the constraint actually affect the agent?** (pre-condition, needed before you can claim anything) | constraint penalty per episode, as % of total reward | `analyze.py` STEP 1 |
| **Q1. Does the constraint change *whether/how well* agents win?** | seeds that learned to win (k/10), win rate | `analyze.py` STEP 2 |
| **Q2. Does the constraint change *how* agents play (strategy)?** | movement metrics: idling, contacts, edge use, distances, action mix, episode length | `analyze.py` STEP 3 + figures |
| **Q3. Do agents find unexpected / exploitative strategies?** | videos + the movement metrics (e.g. wins with ~0 contacts) | `record_videos.py` |

---

## 2. What happens in one game (one "episode")

1. `reset()` puts the agent 150 units from the center at a random angle, and the opponent directly opposite.
2. Every `step()`:
   - the agent picks an action (from the PPO network); the charger picks one (move toward the agent)
   - each disc speeds up in its chosen direction, friction slows it, speed is capped at 6
   - if the discs overlap they bounce and swap momentum along the line between them (a "contact")
   - counters update: contacts, steps near the edge, idle streak, stall streak, etc.
3. The game ends when a disc's center leaves the ring (win/loss/mutual draw) or after 600 steps (timeout draw, −0.3).
4. At the end, `info` carries the per-episode statistics that `evaluate.py` writes to CSV.

**Training** repeats this for 2M steps (~a few thousand games). PPO nudges the
network toward actions that led to more reward. **Evaluation** freezes the
network and plays 300 fresh games.

---

## 3. Metric glossary: what each number means and which question it answers

Columns in `results/summary.csv` are **per trained agent (condition + seed)**,
averaged over its 300 test games. `results/episodes_*.csv` has the same
quantities per game.

### Outcome metrics (Q1)
| Column | Meaning | How to read it |
|---|---|---|
| `strategy` | `winner` if `win_rate > 0.5`, else `non_winner` | Outcomes are **bimodal**: an agent either wins ~90–99% or almost never. So count winners (e.g. 6/10) instead of averaging win rates |
| `win_rate` / `loss_rate` / `draw_rate` | share of the 300 games | |
| `timeout_rate` | share of games that hit 600 steps | High = stalemate strategy. (Draws can also be *mutual ring-outs*; `end_reason` in the episode CSV tells them apart) |
| `mean_reward` | total reward including any constraint penalty | Not comparable across conditions (constrained agents have extra negative terms) |
| `mean_outcome_reward` | reward with the penalty **removed** (win/loss/draw part only) | Use this to compare "how well did they play the game" across conditions |

### Did the constraint apply? (Q0)
| Column | Meaning | How to read it |
|---|---|---|
| `mean_constraint_penalty` | total constraint penalty per game | 0 in baseline by definition |
| `penalty_share_of_reward` | penalty ÷ mean \|reward\| | **The key sanity number.** About 0–1% means the constraint almost never fired, so it *can't* change behavior, and "no difference" is not evidence about constraints |
| `mean_idle_violation_steps` | steps per game where the agent was over the idle budget (>10 idles in the last 20 steps) | Computed for **every** condition (even baseline, where it's free), so you can see whether unconstrained agents idle |
| `mean_stall_violation_steps` | steps per game beyond 100 steps without contact | Same idea for the stall rule |

### Strategy / movement-pattern metrics (Q2, Q3)
| Column | Meaning | What a difference would suggest |
|---|---|---|
| `frac_no_push` | share of steps where the agent chose "no push" | Directly targeted by `idle_penalty`. Lower in idle_penalty means the constraint changed behavior |
| `mean_longest_idle_streak` | longest run of consecutive no-push steps per game | The proposal's literal "in a row" measure. Descriptive (the penalty uses the 10-of-20 window) |
| `frac_up/down/left/right` | action mix | Whether the policy prefers certain directions (e.g. a fixed "run to the wall" maneuver) |
| `mean_contacts` | steps where the discs touched | Physical engagement. Winners have very few contacts because of the lure exploit; stalemates have many (shoving lock) |
| `mean_steps_near_edge` | steps with the agent in the outer 20% of the ring | Edge play. High in winners (they run to the wall to lure the charger) |
| `mean_distance_from_center` | average distance from ring center | Center-holding vs edge-hugging |
| `mean_distance_to_opponent` | average gap between discs | Keeping away vs staying close |
| `mean_episode_length` | steps per game | ~100 = quick wins; 600 = timeouts (stalemate) |

### Statistics `analyze.py` reports
- **Fisher's exact test** on the winners table (e.g. 6/10 vs 7/10). Asks whether the share of seeds that learn to win differs between conditions. p ≈ 1 means no evidence of a difference.
- **Permutation test** on each movement metric. It compares the mean across seeds, shuffles condition labels to see how often a gap that large happens by chance, and reports p for **all seeds** and **winners only**.
- **Why seeds, not games:** the 300 games of one agent are not independent evidence about the *condition*; the 10 separately trained agents are. With n = 10 per group, only big effects will show up as significant.
- **Medians next to means:** one odd seed can drag a mean (that happened with soft_penalty seed 7). Always check the median and the strip plot.

### Figures (`results/figures/`)
- `fig1_win_rate_per_seed.png`: one dot per trained agent; filled = learned to win. Shows the bimodal split at a glance.
- `fig2_movement_patterns.png`: same layout for every movement metric. The main "did strategy change?" figure.
- `fig3_action_mix.png`: how often each action is chosen, per condition.
- `fig4_learning_curves.png`: training reward over time (only if `logs/` exists). Shows *when* seeds discover the winning strategy, or that they never do.

---

## 4. How to run things yourself

All commands from inside `human-ai-simulation/`.

**One-time setup**
```bash
cd ~/Desktop/HAI/human-ai-simulation
python3 -m venv .venv                 # already created on this machine
source .venv/bin/activate             # do this in every new terminal
pip install -r requirements.txt
```

**Look at the game (no training needed)**
```bash
python sanity_checks.py      # physics tests + hand-written agents vs charger, saves sanity_check_video_*.mp4
```

Speed on this Mac: about 2,700 training steps/second per run, so a 2M-step run takes about 12–13 min. `--jobs 3` runs three at once.
Leave the laptop plugged in and awake (e.g. `caffeinate -i python run_experiments.py --jobs 3`).

**Train**: produces `models/<condition>_seed<N>.zip` (the trained agent's network weights) and `logs/<run>/monitor.csv` (training curve)
```bash
python train.py --condition idle_penalty --seed 0 --timesteps 50000   # one quick run (~20 s), to try it out
python run_experiments.py --timesteps 300000 --seeds 0 1 2 --jobs 3  # small pilot of all conditions (~6 min)
python run_experiments.py --jobs 3                                    # the full study: 3 conditions x 10 seeds x 2M steps (~2.5 h)
python run_experiments.py --jobs 3 --skip-existing                    # resume if interrupted
```

**Evaluate**: plays every trained model 300 times and writes `results/`
```bash
python evaluate.py
python evaluate.py --opponent smart_charger      # held-out, edge-aware opponent -> results_vs_smart_charger/
```

**Analyze**: prints the Q0/Q1/Q2 report and saves figures
```bash
python analyze.py
python analyze.py --results-dir results_vs_smart_charger
```

**Watch a trained agent** (qualitative inspection) → `videos/trained_<run>.mp4`
```bash
python record_videos.py --runs baseline_seed1 idle_penalty_seed1
python record_videos.py --runs baseline_seed1 --opponent smart_charger --seed 10005
```

**Change the experiment**: everything tunable is a constant at the top of `sumo_env.py`
(`IDLE_LIMIT`, `DEFAULT_IDLE_PENALTY_WEIGHT`, `STALL_LIMIT`, `TIMEOUT_DRAW_PENALTY`, physics). If you change any,
retrain **every** condition so the comparison stays fair.

---

## 5. What the first round of results (baseline vs soft_penalty) shows

These are the 20 runs already in `results/` (trained before the idle condition existed).

1. **Outcomes split by seed, not by condition.** 6/10 baseline and 7/10 soft_penalty agents learned to win (Fisher p = 1.0). The rest settled into timeout stalemates.
2. **The winning strategy is an exploit (specification gaming).** Winners have few contacts and lots of edge time. They retreat to the ring edge, and the charger, which has no edge awareness, chases them out under its own momentum. The reward said "opponent leaves the ring"; it never said "by pushing."
3. **The stalemate is a shoving lock, not passive hiding.** Non-winners have 40–300 contacts per game and stay near the center. The `sanity_checks.py` warning shows the same thing: charger-vs-charger *always* times out because head-on pushes cancel out.
4. **The stall constraint almost never fired.** Penalty per game was at most ~0.027 (most seeds 0.000) against ±1 for winning. Winning games end in ~100 steps, and the charger keeps colliding with you anyway, so "100 steps without contact" basically never happens. **So this round cannot answer the RQ.** It shows a constraint that wasn't really applied.
5. **The earlier "2.8× more contacts" claim doesn't hold up.** Winners-only contacts: baseline mean 6.5 vs soft_penalty 14.7, but one seed (soft_penalty 7, 53.8 contacts) produces the gap. Medians are similar (≈ 6.5 vs 7.0) and the permutation p ≈ 0.19.

This is why the code now includes `idle_penalty`, the proposal's actual constraint, and reports Q0 explicitly.

---

## 6. What the write-up should contain

### 1. Introduction
- RQ as stated. Motivation: rewards and constraints are how humans steer RL agents, and agents often satisfy the letter rather than the spirit of a reward (specification gaming).

### 2. Methods (describe what is implemented, not the original pitch)
- **Environment:** 2D ring, discs, momentum/friction, 10-number observation, 5 actions, 600-step limit.
- **Opponent:** scripted `charger` (chases, 10% random, no edge awareness). Say it never learns.
- **Reward conditions:** baseline (+1/−1/0, timeout −0.3), idle_penalty (−0.01 per step while the agent has idled on >10 of its last 20 steps), and soft_penalty if you report it. Explain why the idle rule uses a window (§7); it's a good methods point. State the scaling vs. the proposal's ±100, and *why* the timeout penalty exists (applied equally to all conditions).
- **Training:** PPO (SB3 defaults, entropy 0.01), 2M steps, 10 seeds per condition, identical across conditions.
- **Evaluation:** 300 fixed test starts per agent, deterministic policy. Optional: held-out `smart_charger`.
- **Metrics:** pre-decided list from §3, grouped as outcome / constraint-check / movement. Pre-deciding them is what your proposal promised ("pre-decided metrics").
- **Statistics:** seed is the unit of analysis; Fisher for winner counts; permutation tests for movement metrics; report medians.

### 3. Results
- **Q0 first:** how much did each constraint cost the agents? (STEP 1 table)
- **Q1:** winners per condition + Fisher p; fig1.
- **Q2:** movement metrics (fig2, fig3), all seeds and winners-only, with p-values. Lead with the metric the constraint targets (`frac_no_push`, `longest_idle_streak` for idle_penalty).
- **Q3 (qualitative):** describe the lure exploit and the shoving stalemate, with 2–3 video stills or trajectory images, linked to the metrics that reveal them (contacts ≈ 0 + high edge time).
- Optional: performance against `smart_charger`, i.e. does the learned strategy generalize or just exploit charger?

### 4. Discussion: how to phrase each possible result
- *Constraint applied (Q0 > a few %) and behavior changed:* "the constraint reshaped strategy," and say which metric moved.
- *Constraint applied but behavior didn't change:* the agent already satisfied it, or optimized around it.
- *Constraint never applied (Q0 ≈ 0):* the agent's preferred strategy never triggers the rule, so the constraint was redundant. **That is itself a finding about constraint design:** a human-imposed rule only shapes behavior if it targets something the agent would actually do. (This is what happened with soft_penalty.)
- Seed-dependence: whether PPO finds the winning strategy at all is largely luck of initialization; reward changes of this size don't move that.
- Specification gaming: the sparse "opponent leaves ring" reward was satisfied in a way the designer didn't intend.

### 5. Limitations
- One fixed, exploitable scripted opponent; no self-play, so strategies are about beating *charger*, not sumo in general.
- 10 seeds per condition: only large effects are detectable.
- One constraint strength (0.01) and one limit (10). Results may change at other strengths.
- 2D toy physics; "no push" isn't truly "standing still" (the agent coasts).
- The timeout penalty is an extra reward-shaping choice shared by all conditions.

### 6. Deviations from the proposal (be explicit)
- Reward scale ±1 instead of ±100; added timeout penalty.
- A first round used a contact-based stall constraint instead of the idle constraint, and it turned out to almost never fire. That motivated the switch.
- The idle rule is "more than 10 idle steps out of the last 20" rather than "more than 10 in a row", because the literal version never fired during training (§7).
- Self-play not done; held-out `smart_charger` used as a partial generalization check.

---

## 7. Pilot check: does the idle constraint bite? (2026-12-04)

Short pilot: 3 seeds × {baseline, idle_penalty} × 300k steps, 100 test games each.

**Literal rule ("no push" 11+ steps in a row) never fired during training.**
For 2 of 3 seeds the idle_penalty training log was *byte-for-byte identical*
to baseline, so the penalty never triggered once while learning. It did trigger
at test time: one agent idled ~56% of the time, in ~49-step streaks, which
would cost 1.19 per game. The reason:
- *Training* samples each action at random from the policy's probabilities, so
  11 identical actions in a row is rare (0.5¹¹ ≈ 0.05%).
- *Testing* always takes the single most likely action, so streaks appear.

A physical-stillness rule (speed ≈ 0) was also checked and rejected: agents are
below speed 1 only 1–3% of the time (median speed 4–5.5 of 6), because the
charger keeps everything moving.

**Windowed rule (>10 idle steps out of the last 20) does reach the learner.**
All 3 idle_penalty runs diverged from baseline during training, and the heavy
idler's counterpart learned not to idle:

| seed | baseline: no-push share / longest streak | idle_penalty: no-push share / longest streak |
|---|---|---|
| 0 | 5.8% / 10.0 | 13.8% / 7.4 |
| 1 | 1.6% / 2.0 | 0.2% / 1.0 |
| 2 | **55.8% / 48.7** | **2.3% / 3.5** |

No agent wins at 300k steps (the original runs needed ~2M to discover the
lure strategy), so this pilot says nothing about Q1. It only shows that the
constraint is now *active*, which is the precondition for testing it.

**Methods lesson worth putting in the write-up:** a constraint can be
"implemented" and still never influence learning, either because the agent's
natural strategy never triggers it (the stall rule) or because the rule's
trigger is rare under the stochastic exploration used in training (the
literal idle rule). Always check Q0 first.
