"""
make_figures.py -- every figure and results table for "Can Bandits Give Back?".

Replaces Scientific_Plotter.py. Reads the folder written by run_bandits.py and
writes PNG figures plus the tables used in the paper.

HOW TO RUN
    pip install numpy pandas matplotlib seaborn
    python make_figures.py --results results --out figures

WHAT YOU GET (figure numbers match the revised paper)
    fig01_cold_cumulative_regret.png   cumulative regret, all four policies
    fig02_cold_average_regret.png      average regret per block of samples
    fig03_new_users.png                new users per block of samples
    fig04_cold_average_reward.png      average reward vs average rating of all samples
    fig05_cold_match_rate.png          sample match rate
    fig06_warm_cumulative_regret.png   warm vs cold over the SAME test period
    fig07_warm_average_regret.png
    fig08_warm_average_reward.png
    fig09_warm_match_rate.png
    fig10_regret_by_user_round.png     regret at a user's 1st, 2nd, ... evaluated round
    fig11_sensitivity.png              eps and c sweeps
    tables.md                          Tables 2-5 as text, ready to paste
    table2_main_results.csv, table3_warm_vs_cold.csv, table4_genre_benchmark.csv,
    table5_sensitivity.csv

All lines are solid and unsmoothed. Shaded bands show the lowest and highest value
across random seeds. Per-block values are averages over blocks of 500,000 samples.
"""

import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# ---------------------------------------------------------------------------
# Style (kept from the original Scientific_Plotter.py)
# ---------------------------------------------------------------------------
plt.style.use("seaborn-v0_8-paper")
sns.set_context("paper", font_scale=1.5)
sns.set_style("ticks", {"grid.linestyle": "--", "axes.grid": True})

# Colour-blind-safe palette (Okabe-Ito). All lines are solid, without markers.
STYLE = {
    "egreedy_cold":            dict(color="#0072B2", ls="-", marker=None),   # blue
    "ucb1_cold":               dict(color="#D55E00", ls="-", marker=None),   # vermillion
    "random_cold":             dict(color="#CC79A7", ls="-", marker=None),   # reddish purple
    "popularity_cold":         dict(color="#009E73", ls="-", marker=None),   # green
    # warm vs cold panels: cold start is always sky blue, warm start always orange
    "egreedy_cold_testperiod": dict(color="#56B4E9", ls="-", marker=None),
    "ucb1_cold_testperiod":    dict(color="#56B4E9", ls="-", marker=None),
    "egreedy_warm":            dict(color="#E69F00", ls="-", marker=None),
    "ucb1_warm":               dict(color="#E69F00", ls="-", marker=None),
    "baseline":                dict(color="#000000", ls="-", marker=None),  # black
}
LABELS = {
    "egreedy_cold": "ε-greedy",
    "ucb1_cold": "UCB1",
    "random_cold": "Random genre",
    "popularity_cold": "Popularity",
    "egreedy_warm": "Warm start",
    "ucb1_warm": "Warm start",
    "egreedy_cold_testperiod": "Cold start",
    "ucb1_cold_testperiod": "Cold start",
}
X_LABEL = "Total samples streamed (millions of rating events)"
Y_CUM_REGRET = "Cumulative regret (rating points)"
Y_AVG_REGRET = "Average regret (rating points, 1–5 scale)"
Y_REWARD = "Average reward (stars, 1–5 scale)"
Y_MATCH = "Sample match rate (fraction, 0–1)"
COLD_MAIN = ["egreedy_cold", "ucb1_cold", "random_cold", "popularity_cold"]


def finish(ax, title, xlabel, ylabel, legend=True, ncol=None):
    ax.set_title(title, fontweight="bold", pad=10)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if legend and ax.get_legend_handles_labels()[0]:
        n = len(ax.get_legend_handles_labels()[0])
        # legend sits underneath the plot so it never covers the lines
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=ncol or min(n, 3),
                  frameon=False, fontsize=11, handlelength=2)


def save(fig, out, name):
    fig.tight_layout()
    fig.savefig(os.path.join(out, name), dpi=300)
    plt.close(fig)
    print("  wrote", name)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_series(results, config):
    """All seeds of one configuration, as a list of DataFrames."""
    files = sorted(glob.glob(os.path.join(results, "timeseries", f"{config}_seed*.csv")))
    return [pd.read_csv(f) for f in files]


def plot_config(ax, results, config, column, style=None, label=None, x_scale=1e6):
    runs = load_series(results, config)
    if not runs:
        return
    x = runs[0]["sample_index"] / x_scale
    ys = np.vstack([r[column].to_numpy() for r in runs])
    st = style or STYLE[config]
    ax.plot(x, np.nanmean(ys, 0), color=st["color"], ls="-", lw=1.8, label=label or LABELS[config])
    if len(runs) > 1:
        ax.fill_between(x, np.nanmin(ys, 0), np.nanmax(ys, 0), color=st["color"], alpha=0.15, lw=0)


def shared_ylim(axes):
    lo = min(a.get_ylim()[0] for a in axes)
    hi = max(a.get_ylim()[1] for a in axes)
    for a in axes:
        a.set_ylim(lo, hi)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def cold_figures(results, out):
    for fname, column, ylabel, title in [
        ("fig01_cold_cumulative_regret.png", "cum_regret", Y_CUM_REGRET, "Cold start: cumulative regret"),
        ("fig02_cold_average_regret.png", "period_avg_regret", Y_AVG_REGRET, "Cold start: average regret"),
        ("fig05_cold_match_rate.png", "period_match_rate", Y_MATCH, "Cold start: sample match rate"),
    ]:
        fig, ax = plt.subplots(figsize=(10, 6.2))
        for cfg in COLD_MAIN:
            plot_config(ax, results, cfg, column)
        if column == "cum_regret":
            ax.set_yscale("log")   # popularity accumulates far more regret; log scale keeps all lines readable
            ylabel += ", log scale"
        finish(ax, title, X_LABEL, ylabel, ncol=4)
        save(fig, out, fname)

    fig, ax = plt.subplots(figsize=(10, 6.2))
    for cfg in COLD_MAIN:
        plot_config(ax, results, cfg, "period_avg_reward")
    plot_config(ax, results, "egreedy_cold", "period_avg_rating_all_samples",
                style=STYLE["baseline"], label="Average rating of all samples")
    finish(ax, "Cold start: average reward", X_LABEL, Y_REWARD, ncol=3)
    save(fig, out, "fig04_cold_average_reward.png")

    nu = pd.read_csv(os.path.join(results, "dataset_new_users.csv"))
    fig, ax = plt.subplots(figsize=(10, 6.2))
    ax.plot(nu["sample_index"] / 1e6, nu["new_users"], color="#000000", lw=2)
    block = int(nu["sample_index"].iloc[0])
    finish(ax, "New users over time", X_LABEL, f"New users per {block:,} samples (count)", legend=False)
    save(fig, out, "fig03_new_users.png")


def warm_figures(results, out):
    pairs = [("egreedy_cold_testperiod", "egreedy_warm", "ε-greedy"),
             ("ucb1_cold_testperiod", "ucb1_warm", "UCB1")]
    for fname, column, ylabel, title in [
        ("fig06_warm_cumulative_regret.png", "cum_regret", Y_CUM_REGRET, "cumulative regret"),
        ("fig07_warm_average_regret.png", "period_avg_regret", Y_AVG_REGRET, "average regret"),
        ("fig08_warm_average_reward.png", "period_avg_reward", Y_REWARD, "average reward"),
        ("fig09_warm_match_rate.png", "period_match_rate", Y_MATCH, "sample match rate"),
    ]:
        fig, axes = plt.subplots(1, 2, figsize=(14, 6.4))
        if column == "cum_regret":
            ylabel = "Cumulative regret (millions of rating points)"
        for ax, (cold, warm, name) in zip(axes, pairs):
            if column == "cum_regret":
                for cfg in (cold, warm):
                    runs = load_series(results, cfg)
                    x = runs[0]["sample_index"] / 1e6
                    y = np.vstack([r["cum_regret"].to_numpy() for r in runs]).mean(0) / 1e6
                    ax.plot(x, y, color=STYLE[cfg]["color"], lw=1.8, label=LABELS[cfg])
            else:
                plot_config(ax, results, cold, column)
                plot_config(ax, results, warm, column)
            if column == "period_avg_reward":
                plot_config(ax, results, cold, "period_avg_rating_all_samples",
                            style=STYLE["baseline"], label="Average rating of all samples")
            finish(ax, f"{name}: {title}", X_LABEL, ylabel, legend=False)
        if column != "cum_regret":          # policies with very different scales keep their own axis
            shared_ylim(axes)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False, fontsize=12, handlelength=2)
        fig.tight_layout(rect=(0, 0.07, 1, 1))
        fig.savefig(os.path.join(out, fname), dpi=300)
        plt.close(fig)
        print("  wrote", fname)


def regret_by_user_round(results, out, max_round=200):
    fig, ax = plt.subplots(figsize=(10, 6.2))
    for cfg in ["egreedy_cold", "ucb1_cold", "random_cold", "popularity_cold"]:
        files = sorted(glob.glob(os.path.join(results, "by_user_round", f"{cfg}_seed*.csv")))
        if not files:
            continue
        frames = [pd.read_csv(f) for f in files]
        k = frames[0]["user_round"]
        reg = np.vstack([f["avg_regret"].to_numpy() for f in frames]).mean(0)
        n = frames[0]["n_users"].to_numpy()
        ok = (n >= 1000) & (k <= max_round)       # only plot rounds reached by >= 1,000 users
        st = STYLE[cfg]
        ax.plot(k[ok], reg[ok], color=st["color"], ls="-", lw=1.8, label=LABELS[cfg])
    finish(ax, "Regret at each user's k-th evaluated round", "k (evaluated round for that user)", Y_AVG_REGRET)
    save(fig, out, "fig10_regret_by_user_round.png")


def sensitivity(report, out):
    runs = pd.DataFrame([r for r in report["runs"] if r["run"].startswith("sweep")])
    if runs.empty:
        return None
    eg = runs[runs.policy == "egreedy"].sort_values("epsilon")
    ucb = runs[runs.policy == "ucb1"].sort_values("ucb_c")
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    for row, (df, xcol, xlabel, cfg) in enumerate([(eg, "epsilon", "Exploration rate ε", "egreedy_cold"),
                                                    (ucb, "ucb_c", "Exploration coefficient c", "ucb1_cold")]):
        for ax, col, ylabel, name in zip(axes[row], ["avg_reward", "avg_regret", "match_rate"],
                                         [Y_REWARD, Y_AVG_REGRET, Y_MATCH],
                                         ["average reward", "average regret", "match rate"]):
            ax.plot(df[xcol], df[col], "-", color=STYLE[cfg]["color"], lw=1.8)
            finish(ax, f"{LABELS[cfg]}: {name}", xlabel, ylabel, legend=False)
    save(fig, out, "fig11_sensitivity.png")
    keep = ["policy", "epsilon", "ucb_c", "evaluated_rounds", "match_rate", "avg_reward", "avg_regret",
            "avg_lift_vs_user_mean", "pct_users_observed_all_genres"]
    return pd.concat([eg, ucb])[keep]


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------
def fmt_mean_sd(s):
    return f"{s.mean():.3f} ± {s.std(ddof=1):.3f}" if len(s) > 1 else f"{s.mean():.3f}"


def main_table(report):
    runs = pd.DataFrame(report["runs"])
    rows = []
    for cfg in COLD_MAIN + ["egreedy_cold_testperiod", "egreedy_warm", "ucb1_cold_testperiod", "ucb1_warm"]:
        r = runs[runs.config == cfg]
        if r.empty:
            continue
        s0 = r.iloc[0]
        rows.append({
            "Configuration": LABELS[cfg] + (" (test period)" if "testperiod" in cfg or "warm" in cfg else ""),
            "Seeds": len(r),
            "Total samples": f"{int(s0.samples):,}",
            "Evaluated rounds (mean)": f"{r.evaluated_rounds.mean():,.0f}",
            "Match rate (%)": fmt_mean_sd(100 * r.match_rate),
            "Average reward (stars)": fmt_mean_sd(r.avg_reward),
            "95% CI reward (seed 0, users)": f"[{s0.ci95_avg_reward[0]:.3f}, {s0.ci95_avg_reward[1]:.3f}]",
            "Average rating of same samples": f"{s0.avg_rating_of_all_samples:.3f}",
            "Lift vs user's own mean": fmt_mean_sd(r.avg_lift_vs_user_mean),
            "Average regret": fmt_mean_sd(r.avg_regret),
            "Cumulative regret (mean)": f"{r.cumulative_regret.mean():,.0f}",
            "Mean evaluated rounds per user": f"{r.mean_evaluated_rounds_per_user.mean():.1f}",
            "Users who observed all genres (%)": f"{r.pct_users_observed_all_genres.mean():.1f}",
            "Runtime (s)": f"{r.runtime_seconds.mean():.1f}",
            "Policy state memory (MB)": f"{s0.policy_state_memory_mb:.0f}",
        })
    return pd.DataFrame(rows)


def warm_table(report):
    rows = []
    for r in report["runs"]:
        if r.get("config") not in ("egreedy_warm", "egreedy_cold_testperiod", "ucb1_warm", "ucb1_cold_testperiod"):
            continue
        if r["seed"] != 0:
            continue
        for key, group in [("users_present_in_pretraining_period", "Seen in pretraining"),
                           ("users_arriving_after_pretraining_period", "Arrived later")]:
            g = r[key]
            rows.append({"Configuration": LABELS[r["config"]], "User group": group, "Users": f"{g['users']:,}",
                         "Samples": f"{g['samples']:,}", "Evaluated rounds": f"{g['evaluated_rounds']:,}",
                         "Match rate (%)": f"{100 * g['match_rate']:.2f}" if g["match_rate"] is not None else "–",
                         "Average reward": f"{g['avg_reward']:.3f}" if g["avg_reward"] is not None else "–",
                         "Average regret": f"{g['avg_regret']:.3f}" if g["avg_regret"] is not None else "–",
                         "Lift vs user's own mean": f"{g['avg_lift_vs_user_mean']:.3f}" if g["avg_lift_vs_user_mean"] is not None else "–"})
    return pd.DataFrame(rows)


VERSION = "v4 (14 Dec): solid lines, no markers, no smoothing"


def main():
    print(f"make_figures.py {VERSION}")
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="figures")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.results, "summary.json"), encoding="utf-8") as f:
        report = json.load(f)

    print("Figures:")
    cold_figures(args.results, args.out)
    warm_figures(args.results, args.out)
    regret_by_user_round(args.results, args.out)
    sens = sensitivity(report, args.out)

    print("Tables:")
    t2, t3 = main_table(report), warm_table(report)
    t4 = pd.read_csv(os.path.join(args.results, "genre_benchmark_uncertainty.csv"))
    t2.to_csv(os.path.join(args.out, "table2_main_results.csv"), index=False)
    t3.to_csv(os.path.join(args.out, "table3_warm_vs_cold.csv"), index=False)
    t4.to_csv(os.path.join(args.out, "table4_genre_benchmark.csv"), index=False)
    parts = ["## Table 2 - main results\n", t2.T.to_markdown(), "\n\n## Table 3 - warm vs cold, same test period, by user group\n",
             t3.to_markdown(index=False), "\n\n## Table 4 - reliability of the regret benchmark per genre\n",
             t4.to_markdown(index=False)]
    if sens is not None:
        sens.to_csv(os.path.join(args.out, "table5_sensitivity.csv"), index=False)
        parts += ["\n\n## Table 5 - sensitivity\n", sens.to_markdown(index=False)]
    parts += ["\n\n## Paired differences (seed 0, 95% CI from resampling users)\n",
              "```\n" + json.dumps(report["paired_comparisons"], indent=1) + "\n```\n",
              f"\nDataset: {json.dumps(report['dataset'])}\nMachine: {json.dumps(report['machine'])}\n"]
    with open(os.path.join(args.out, "tables.md"), "w", encoding="utf-8") as f:
        f.write("".join(parts))
    print("  wrote tables.md and table CSVs")


if __name__ == "__main__":
    main()
