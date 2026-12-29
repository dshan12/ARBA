"""Figures for the reallocation-timing study.

Reads the CSVs written by ``run_reallocation_study``,
``run_reallocation_sensitivity``, and ``run_reallocation_equity`` and writes
five vector PDFs into ``paper/``:

    fig_realloc_regimes.pdf     unmet demand by policy and regime (+SE)
    fig_realloc_duration.pdf    CT - fixed vs shift duration (the crossover)
    fig_realloc_threshold.pdf   false-alarm tax vs detection-speed tradeoff
    fig_realloc_switchcost.pdf  CT - fixed total cost vs switching cost
    fig_realloc_equity.pdf      efficiency/equity frontier + price of equity

Usage:
    python -m experiments.make_reallocation_figures
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RESULTS = Path(__file__).resolve().parent.parent / "results"
PAPER = Path(__file__).resolve().parent.parent / "paper"

mpl.rcParams.update({
    "figure.dpi": 120,
    "savefig.bbox": "tight",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "legend.fontsize": 8,
    "axes.grid": True,
    "grid.alpha": 0.3,
})

POLICIES = ["fixed", "periodic", "change_triggered", "oracle"]
LABEL = {
    "fixed": "Fixed",
    "periodic": "Periodic",
    "change_triggered": "Change-triggered",
    "oracle": "Oracle",
}
COLOR = {
    "fixed": "#444444",
    "periodic": "#1f77b4",
    "change_triggered": "#d62728",
    "oracle": "#2ca02c",
}


def _regime_order(df: pd.DataFrame) -> list[str]:
    order = ["stable", "sudden", "gradual", "spike", "volume"]
    return [r for r in order if r in set(df["regime"])]


def fig_regimes() -> None:
    summ = pd.read_csv(RESULTS / "reallocation_summary.csv")
    regimes = _regime_order(summ)
    x = np.arange(len(regimes))
    width = 0.2
    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    for i, pol in enumerate(POLICIES):
        sub = summ[summ["policy"] == pol].set_index("regime").loc[regimes]
        ax.bar(x + (i - 1.5) * width, sub["unmet_weighted_mean"], width,
               yerr=sub["unmet_weighted_se"], capsize=2,
               label=LABEL[pol], color=COLOR[pol])
    ax.set_xticks(x)
    ax.set_xticklabels([r.capitalize() for r in regimes])
    ax.set_ylabel("Unmet demand (weighted patient count)")
    ax.set_title("Unmet demand by allocation rule and regime (mean $\\pm$ SE)")
    ax.legend(ncol=4, frameon=False)
    fig.savefig(PAPER / "fig_realloc_regimes.pdf")
    plt.close(fig)


def fig_duration() -> None:
    df = pd.read_csv(RESULTS / "reallocation_sweep_duration.csv")
    fig, ax = plt.subplots(figsize=(6.0, 3.4))
    ax.axhline(0.0, color="k", lw=0.8)
    ax.plot(df["duration"], df["ct_minus_fixed"], "o-", color=COLOR["change_triggered"])
    ax.set_xscale("log")
    ax.set_xticks(df["duration"], labels=[f"{hours:g}" for hours in df["duration"]])
    ax.set_xlabel("Shift duration (hours)")
    ax.set_ylabel("Change-triggered $-$ Fixed unmet demand")
    ax.set_title("Unmet demand across shift durations")
    fig.savefig(PAPER / "fig_realloc_duration.pdf")
    plt.close(fig)


def fig_threshold() -> None:
    df = pd.read_csv(RESULTS / "reallocation_sweep_threshold.csv")
    fig, ax = plt.subplots(figsize=(6.0, 3.4))
    ax.bar(df["threshold"], df["stable_switch_cost"], width=0.5,
           color="0.75", label="false-alarm switching cost (stable)")
    ax.set_xlabel("CUSUM alarm threshold $h$")
    ax.set_ylabel("Switching cost under stable demand")
    ax2 = ax.twinx()
    ax2.plot(df["threshold"], df["sudden_unmet"], "o-",
             color=COLOR["change_triggered"], label="unmet on shift")
    ax2.set_ylabel("Unmet demand on sustained shift", color=COLOR["change_triggered"])
    ax2.grid(False)
    ax.set_title("Switching cost and unmet demand by CUSUM threshold")
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, frameon=False, loc="upper right")
    fig.savefig(PAPER / "fig_realloc_threshold.pdf")
    plt.close(fig)


def fig_switchcost() -> None:
    df = pd.read_csv(RESULTS / "reallocation_sweep_switchcost.csv")
    fig, ax = plt.subplots(figsize=(6.0, 3.4))
    ax.axhline(0.0, color="k", lw=0.8)
    for regime, color, label in [
        ("sudden", COLOR["oracle"], "sustained shift"),
        ("spike", COLOR["change_triggered"], "transient spike"),
    ]:
        d = df[f"{regime}_change_triggered_cost"] - df[f"{regime}_fixed_cost"]
        ax.plot(df["switch_cost"], d, "o-", color=color, label=label)
    ax.set_xlabel("Switching cost per bed moved")
    ax.set_ylabel("Change-triggered $-$ Fixed total cost")
    ax.set_title("Total cost difference by switching price")
    ax.legend(frameon=False)
    fig.savefig(PAPER / "fig_realloc_switchcost.pdf")
    plt.close(fig)


def fig_equity() -> None:
    front = pd.read_csv(RESULTS / "reallocation_equity_frontier.csv")
    des = pd.read_csv(RESULTS / "reallocation_equity_designs.csv")
    summ = pd.read_csv(RESULTS / "reallocation_equity_summary.csv")
    eq_color = "#2ca02c"
    cost_color = "#d62728"

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.6))

    for regime, color in (
        ("stable", COLOR["periodic"]),
        ("sudden", COLOR["change_triggered"]),
        ("volume", COLOR["oracle"]),
    ):
        d = front[front["regime"] == regime].sort_values("equity")
        ax1.plot(d["equity"], d["efficiency"], "o-", ms=3.5, lw=1.2,
                 color=color, label=regime.capitalize())
        e = d.iloc[-1]
        ax1.scatter([e["equity"]], [e["efficiency"]], marker="*", s=90,
                    color=color, zorder=5)
        # Mark the 50%-cap design actually used in the simulation.
        cap = des[(des["regime"] == regime)
                  & (des["method"] == "cap50")]
        if not cap.empty:
            c = cap.iloc[0]
            ax1.scatter([c["equity"]], [c["efficiency"]], marker="D", s=26,
                        color=color, edgecolor="k", linewidth=0.4, zorder=6)
    ax1.set_xlabel("Equity: SAD of per-unit blocking probabilities")
    ax1.set_ylabel("Weighted blocked patients / h")
    ax1.set_title("(a) Exact efficiency/equity frontier")
    ax1.legend(frameon=False, fontsize=7.5)

    regimes = [r for r in ("stable", "sudden", "gradual", "spike", "volume")
               if r in set(summ["regime"])]

    def pct(regime, metric):
        eff = summ[(summ["regime"] == regime)
                   & (summ["policy"] == "periodic_eff")].iloc[0]
        eq = summ[(summ["regime"] == regime)
                  & (summ["policy"] == "periodic_eq")].iloc[0]
        base = float(eff[f"{metric}_mean"])
        return (float(eq[f"{metric}_mean"]) - base) / base * 100.0

    x = np.arange(len(regimes))
    width = 0.38
    ax2.bar(x - width / 2, [pct(r, "unmet_weighted") for r in regimes],
            width, color=cost_color, label="unmet demand")
    ax2.bar(x + width / 2, [pct(r, "realized_sad") for r in regimes],
            width, color=eq_color, label="blocking disparity")
    ax2.axhline(0.0, color="k", lw=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels([r.capitalize() for r in regimes], fontsize=8)
    ax2.set_ylabel("Change vs efficiency-only periodic (%)")
    ax2.set_title("(b) Periodic allocation with an equity cap")
    ax2.legend(frameon=False, fontsize=7.5)

    fig.savefig(PAPER / "fig_realloc_equity.pdf")
    plt.close(fig)


def main() -> None:
    fig_regimes()
    fig_duration()
    fig_threshold()
    fig_switchcost()
    fig_equity()
    print(f"Wrote 5 figures to {PAPER}")


if __name__ == "__main__":
    main()
