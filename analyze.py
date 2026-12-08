"""Turns evaluation results into the comparisons the research question needs,
and saves figures.

Usage:
    python analyze.py                                  # reads results/summary.csv
    python analyze.py --results-dir results_vs_smart_charger

Prints, for each constrained condition vs. baseline:
    1. Did the constraint actually apply? (penalty size vs. total reward)
    2. Did it change WHETHER agents learn to win? (seeds that win, Fisher test)
    3. Did it change HOW they play? (movement metrics, permutation test)
Saves figures to <results-dir>/figures/.

Works with older result files that lack some columns: missing metrics are
skipped.
"""

import argparse
import csv
import glob
import itertools
import math
import os

import numpy as np

BASELINE = "baseline"
WINNER_THRESHOLD = 0.5
# Color by condition (fixed order, colorblind-checked categorical slots 1-3).
CONDITION_COLORS = {"baseline": "#257de0", "idle_penalty": "#f47230", "soft_penalty": "#00b894"}
FALLBACK_COLOR = "#666666"
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID_COLOR = "#e5e5e5"

# (column, readable label, what it tells you)
MOVEMENT_METRICS = [
    ("frac_no_push", "share of steps choosing 'no push'", "how often the agent idles"),
    ("mean_longest_idle_streak", "longest idle streak (steps)", "the behavior idle_penalty targets"),
    ("mean_idle_violation_steps", "steps over the idle limit", "how often idle_penalty would fire"),
    ("mean_contacts", "contacts per episode", "how much it engages physically"),
    ("mean_steps_near_edge", "steps near the edge", "use of the ring edge (the lure exploit)"),
    ("mean_distance_from_center", "mean distance from center", "where in the ring it plays"),
    ("mean_distance_to_opponent", "mean distance to opponent", "keeps away vs. stays close"),
    ("mean_episode_length", "episode length (steps)", "how quickly games end"),
]


def load_summary(results_dir):
    path = os.path.join(results_dir, "summary.csv")
    rows = list(csv.DictReader(open(path)))
    for row in rows:
        for key, value in row.items():
            if key in ("condition", "strategy"):
                continue
            row[key] = float(value)
        if "strategy" not in row:
            row["strategy"] = "winner" if row["win_rate"] > WINNER_THRESHOLD else "non_winner"
    return rows


def fisher_exact_two_sided(a, b, c, d):
    """2x2 table [[a, b], [c, d]]. Returns the two-sided p-value."""
    row1, row2, col1 = a + b, c + d, a + c
    total = row1 + row2

    def probability(x):
        return math.comb(col1, x) * math.comb(total - col1, row1 - x) / math.comb(total, row1)

    observed = probability(a)
    low, high = max(0, col1 - row2), min(col1, row1)
    return min(1.0, sum(probability(x) for x in range(low, high + 1) if probability(x) <= observed * (1 + 1e-9)))


def permutation_test(values_a, values_b, random_permutations=20_000):
    """Two-sided test of 'the two groups have the same mean'. Shuffles the
    group labels; exact when the number of possible splits is small."""
    values_a, values_b = np.asarray(values_a, float), np.asarray(values_b, float)
    if len(values_a) < 2 or len(values_b) < 2:
        return float("nan")
    pooled = np.concatenate([values_a, values_b])
    observed = abs(values_a.mean() - values_b.mean())
    n_a = len(values_a)
    if math.comb(len(pooled), n_a) <= 200_000:
        differences = []
        for chosen in itertools.combinations(range(len(pooled)), n_a):
            mask = np.zeros(len(pooled), bool)
            mask[list(chosen)] = True
            differences.append(abs(pooled[mask].mean() - pooled[~mask].mean()))
        differences = np.array(differences)
    else:
        rng = np.random.default_rng(0)
        differences = np.empty(random_permutations)
        for i in range(random_permutations):
            shuffled = rng.permutation(pooled)
            differences[i] = abs(shuffled[:n_a].mean() - shuffled[n_a:].mean())
    return float(np.mean(differences >= observed - 1e-12))


def describe(values):
    values = np.asarray(values, float)
    if len(values) == 0:
        return "n=0"
    return f"mean {values.mean():7.2f}  median {np.median(values):7.2f}  (n={len(values)})"


def print_report(rows):
    conditions = list(dict.fromkeys(row["condition"] for row in rows))
    by_condition = {c: [r for r in rows if r["condition"] == c] for c in conditions}
    columns = rows[0].keys()

    print("=" * 78)
    print("STEP 1 - did the constraint actually apply?")
    print("=" * 78)
    if "mean_constraint_penalty" in columns:
        for condition in conditions:
            penalties = [r["mean_constraint_penalty"] for r in by_condition[condition]]
            shares = [r.get("penalty_share_of_reward", 0.0) for r in by_condition[condition]]
            print(f"  {condition:13s} penalty per episode: mean {np.mean(penalties):.4f}   "
                  f"as share of |reward|: mean {np.mean(shares):.1%}  max {np.max(shares):.1%}")
        print("  Rule of thumb: if the share is ~0-1%, the constraint barely touched the agent,")
        print("  so 'no difference' says nothing about constraints in general.")
    else:
        print("  (old results file: no penalty column. Re-run evaluate.py to get it.)")
    print()

    print("=" * 78)
    print("STEP 2 - did the constraint change WHETHER agents learn to win?")
    print("=" * 78)
    for condition in conditions:
        seeds = by_condition[condition]
        winners = sum(r["strategy"] == "winner" for r in seeds)
        print(f"  {condition:13s} {winners}/{len(seeds)} seeds learned to win")
    if BASELINE in by_condition:
        base = by_condition[BASELINE]
        base_win = sum(r["strategy"] == "winner" for r in base)
        for condition in conditions:
            if condition == BASELINE:
                continue
            other = by_condition[condition]
            other_win = sum(r["strategy"] == "winner" for r in other)
            p = fisher_exact_two_sided(base_win, len(base) - base_win, other_win, len(other) - other_win)
            print(f"  {BASELINE} vs {condition}: Fisher exact p = {p:.3f}")
    print("  Small p (< 0.05) would mean the constraint changes how often winning is discovered.")
    print()

    print("=" * 78)
    print("STEP 3 - did the constraint change HOW agents play? (baseline vs each condition)")
    print("=" * 78)
    print("  Each number is a per-seed average; tests compare seeds, not episodes.")
    print("  'all seeds' mixes winners and non-winners; 'winners only' compares like with like.")
    for column, label, meaning in MOVEMENT_METRICS:
        if column not in columns:
            continue
        print(f"\n  {label}  -- {meaning}")
        for condition in conditions:
            values = [r[column] for r in by_condition[condition]]
            winner_values = [r[column] for r in by_condition[condition] if r["strategy"] == "winner"]
            print(f"    {condition:13s} all seeds: {describe(values)}")
            print(f"    {'':13s} winners  : {describe(winner_values)}")
        if BASELINE in by_condition:
            for condition in conditions:
                if condition == BASELINE:
                    continue
                p_all = permutation_test([r[column] for r in by_condition[BASELINE]],
                                         [r[column] for r in by_condition[condition]])
                p_win = permutation_test(
                    [r[column] for r in by_condition[BASELINE] if r["strategy"] == "winner"],
                    [r[column] for r in by_condition[condition] if r["strategy"] == "winner"])
                print(f"    {BASELINE} vs {condition}: permutation p (all seeds) = {p_all:.3f}, "
                      f"(winners only) = {p_win:.3f}")
    print()


def style_axis(axis, title, ylabel):
    axis.set_title(title, fontsize=10, color=TEXT_PRIMARY, loc="left")
    axis.set_ylabel(ylabel, fontsize=9, color=TEXT_SECONDARY)
    axis.grid(axis="y", color=GRID_COLOR, linewidth=0.8)
    axis.set_axisbelow(True)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axis.spines[side].set_color(GRID_COLOR)
    axis.tick_params(colors=TEXT_SECONDARY, labelsize=8)


def strip_plot(axis, rows, conditions, column):
    """One dot per seed. Filled = seed learned to win, hollow = did not."""
    rng = np.random.default_rng(0)
    for index, condition in enumerate(conditions):
        color = CONDITION_COLORS.get(condition, FALLBACK_COLOR)
        seeds = [r for r in rows if r["condition"] == condition]
        for row in seeds:
            x = index + rng.uniform(-0.12, 0.12)
            is_winner = row["strategy"] == "winner"
            axis.scatter(x, row[column], s=46, zorder=3, linewidths=1.6,
                         facecolors=color if is_winner else "white", edgecolors=color)
        values = [r[column] for r in seeds]
        if values:
            axis.hlines(np.median(values), index - 0.25, index + 0.25, color=TEXT_PRIMARY, linewidth=1.5, zorder=4)
    axis.set_xticks(range(len(conditions)))
    axis.set_xticklabels(conditions)
    axis.set_xlim(-0.6, len(conditions) - 0.4)


def save_figures(rows, results_dir, logs_dir=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    figures_dir = os.path.join(results_dir, "figures")
    os.makedirs(figures_dir, exist_ok=True)
    conditions = list(dict.fromkeys(row["condition"] for row in rows))
    columns = rows[0].keys()
    legend_handles = [
        Line2D([], [], marker="o", linestyle="", markersize=7, markerfacecolor=TEXT_SECONDARY,
               markeredgecolor=TEXT_SECONDARY, label="seed learned to win"),
        Line2D([], [], marker="o", linestyle="", markersize=7, markerfacecolor="white",
               markeredgecolor=TEXT_SECONDARY, label="seed did not"),
        Line2D([], [], color=TEXT_PRIMARY, linewidth=1.5, label="median"),
    ]

    # Figure 1: win rate per seed.
    figure, axis = plt.subplots(figsize=(6, 4))
    strip_plot(axis, rows, conditions, "win_rate")
    style_axis(axis, "Win rate per seed (each dot = one trained agent)", "win rate over 300 test episodes")
    axis.set_ylim(-0.05, 1.05)
    axis.legend(handles=legend_handles, fontsize=8, frameon=False, loc="center right")
    figure.tight_layout()
    figure.savefig(os.path.join(figures_dir, "fig1_win_rate_per_seed.png"), dpi=160)
    plt.close(figure)

    # Figure 2: movement patterns, small multiples.
    available = [m for m in MOVEMENT_METRICS if m[0] in columns]
    n_cols = min(4, len(available))
    n_rows = math.ceil(len(available) / n_cols)
    figure, axes = plt.subplots(n_rows, n_cols, figsize=(3.4 * n_cols, 3.0 * n_rows), squeeze=False)
    for axis, (column, label, _meaning) in zip(axes.flat, available):
        strip_plot(axis, rows, conditions, column)
        style_axis(axis, label, "")
    for axis in list(axes.flat)[len(available):]:
        axis.axis("off")
    figure.legend(handles=legend_handles, fontsize=8, frameon=False, loc="lower center", ncol=3)
    figure.suptitle("Movement patterns per seed", fontsize=11, color=TEXT_PRIMARY, x=0.01, ha="left")
    figure.tight_layout(rect=(0, 0.05, 1, 0.96))
    figure.savefig(os.path.join(figures_dir, "fig2_movement_patterns.png"), dpi=160)
    plt.close(figure)

    # Figure 3: action mix per condition (where available).
    action_columns = [c for c in ("frac_no_push", "frac_up", "frac_down", "frac_left", "frac_right") if c in columns]
    if action_columns:
        figure, axis = plt.subplots(figsize=(6.5, 3.6))
        width = 0.8 / len(conditions)
        for index, condition in enumerate(conditions):
            seeds = [r for r in rows if r["condition"] == condition]
            means = [np.mean([r[c] for r in seeds]) for c in action_columns]
            positions = np.arange(len(action_columns)) + (index - (len(conditions) - 1) / 2) * width
            axis.bar(positions, means, width=width * 0.92, color=CONDITION_COLORS.get(condition, FALLBACK_COLOR),
                     label=condition, zorder=3)
        axis.set_xticks(range(len(action_columns)))
        axis.set_xticklabels([c.replace("frac_", "").replace("_", " ") for c in action_columns])
        style_axis(axis, "How often each action is chosen (mean over seeds)", "share of steps")
        axis.legend(fontsize=8, frameon=False)
        figure.tight_layout()
        figure.savefig(os.path.join(figures_dir, "fig3_action_mix.png"), dpi=160)
        plt.close(figure)

    # Figure 4: learning curves from training logs, if they exist.
    monitor_files = sorted(glob.glob(os.path.join(logs_dir, "*", "monitor.csv"))) if logs_dir else []
    evaluated_runs = {f'{row["condition"]}_seed{int(row["seed"])}' for row in rows}
    window = 200
    if monitor_files:
        figure, axis = plt.subplots(figsize=(7, 4))
        plotted_labels = set()
        for path in monitor_files:
            run_name = os.path.basename(os.path.dirname(path))
            condition = run_name.rsplit("_seed", 1)[0]
            if run_name not in evaluated_runs:
                continue
            with open(path) as handle:
                handle.readline()  # SB3 writes a JSON comment line first
                episodes = list(csv.DictReader(handle))
            if len(episodes) < window:
                continue
            rewards = np.array([float(e["r"]) for e in episodes])
            lengths = np.array([float(e["l"]) for e in episodes])
            timesteps = np.cumsum(lengths)
            smoothed = np.convolve(rewards, np.ones(window) / window, mode="valid")
            label = condition if condition not in plotted_labels else None
            plotted_labels.add(condition)
            axis.plot(timesteps[window - 1:], smoothed, linewidth=1.2, alpha=0.75,
                      color=CONDITION_COLORS.get(condition, FALLBACK_COLOR), label=label)
        style_axis(axis, "Training curves (one line per seed, 200-episode moving average)", "episode reward")
        axis.set_xlabel("training timesteps", fontsize=9, color=TEXT_SECONDARY)
        if plotted_labels:
            axis.legend(fontsize=8, frameon=False)
            figure.tight_layout()
            figure.savefig(os.path.join(figures_dir, "fig4_learning_curves.png"), dpi=160)
        plt.close(figure)

    # Figure 5: among seeds that ever won, how much of that winning was the
    # zero-contact exploit vs. a genuine contact-driven win. Only meaningful
    # where some seeds actually win and the exploit-classification columns
    # exist (added by the experiment-instrumentation branch).
    seeds_with_wins = [r for r in rows if r["win_rate"] > 0]
    if seeds_with_wins and "zero_contact_win_rate" in columns:
        figure, axis = plt.subplots(figsize=(6, 4))
        rng = np.random.default_rng(0)
        for index, condition in enumerate(conditions):
            color = CONDITION_COLORS.get(condition, FALLBACK_COLOR)
            seeds = [r for r in seeds_with_wins if r["condition"] == condition]
            exploit_shares = [r["zero_contact_win_rate"] / r["win_rate"] for r in seeds]
            for value in exploit_shares:
                x = index + rng.uniform(-0.12, 0.12)
                axis.scatter(x, value, s=46, zorder=3, linewidths=1.6,
                             facecolors=color, edgecolors=color)
            if exploit_shares:
                axis.hlines(np.mean(exploit_shares), index - 0.25, index + 0.25,
                            color=TEXT_PRIMARY, linewidth=1.5, zorder=4)
        axis.set_xticks(range(len(conditions)))
        axis.set_xticklabels(conditions)
        axis.set_xlim(-0.6, len(conditions) - 0.4)
        axis.set_ylim(-0.05, 1.05)
        style_axis(axis, "Share of wins that are the zero-contact exploit\n"
                         "(seeds that won at least once; line = mean)", "exploit share of wins")
        figure.tight_layout()
        figure.savefig(os.path.join(figures_dir, "fig5_win_mechanism.png"), dpi=160)
        plt.close(figure)

    print(f"figures saved to {figures_dir}/")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--logs-dir", help="training logs for the learning curves")
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args()

    rows = load_summary(args.results_dir)
    print_report(rows)
    if not args.no_figures:
        logs_dir = args.logs_dir
        if logs_dir is None and os.path.normpath(args.results_dir) == "results":
            logs_dir = "logs"
        save_figures(rows, args.results_dir, logs_dir)


if __name__ == "__main__":
    main()
