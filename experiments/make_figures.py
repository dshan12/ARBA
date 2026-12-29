r"""Generate the paper's figures from the on-disk results CSVs.

Reads
    results/multi_rep_summary.csv       (30-rep closed-loop summary)
    results/multi_rep_epoch_detail.csv  (8h-epoch cost detail)
    results/acuity_waits.csv            (acuity-stratified waits, equity)
    results/long_horizon.csv            (T=168h hourly trajectories)

Writes vector PDFs into paper/:
    fig_cumulative_cost.pdf     2x2 panels, per scenario
    fig_detection_delay.pdf     observed mean delay per scenario
    fig_acuity_waits.pdf        acuity-stratified mean waits per policy
    fig_long_horizon.pdf        T=168h paired cost savings

The 48-hour charts accumulate realized costs by arrival epoch. They do not
subtract or prorate the full-horizon hindsight benchmark.

Usage:
    python -m experiments.make_figures
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.run_stress_tests import SCENARIO_LABELS, SCENARIOS

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
PAPER_DIR = Path(__file__).resolve().parent.parent / "paper"

EPOCH_HOURS = 8.0
N_EPOCHS = 6
SCENARIO_ORDER = list(SCENARIOS)
ACUITY_ORDER = ["critical", "urgent", "routine"]

POLICY_STYLE = {
    # Colorblind-friendly (Wong 2011) to match src/plotting.py::CB_PALETTE.
    "robust": {"color": "#D55E00", "marker": "o", "ls": "-"},
    "adaptive": {"color": "#0072B2", "marker": "s", "ls": "-"},
}


# ---------------------------------------------------------------------------
# Style: mirror src/plotting.py::set_pub_style() rcParams, minus seaborn.
# ---------------------------------------------------------------------------
def set_pub_style() -> list[str]:
    mpl.rcParams.update({
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.format": "pdf",  # vector
        "pdf.fonttype": 42,       # embed TrueType, not Type 3
        "ps.fonttype": 42,
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "lines.linewidth": 1.4,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.axisbelow": True,
    })
    cb_palette = [
        "#0072B2",
        "#D55E00",
        "#009E73",
        "#F0E442",
        "#56B4E9",
        "#CC79A7",
        "#E69F00",
        "#000000",
    ]
    mpl.rcParams["axes.prop_cycle"] = mpl.cycler(color=cb_palette)
    return cb_palette


def save_fig(fig, name: str) -> Path:
    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    path = PAPER_DIR / name
    fig.savefig(path, format="pdf")
    plt.close(fig)
    return path


def _mean_ci(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean with a normal-approximation 95% CI (mean +/- 1.96 * sem)."""
    mean = values.mean(axis=0)
    n = values.shape[0]
    sem = values.std(axis=0, ddof=1) / np.sqrt(n) if n > 1 else np.zeros_like(mean)
    return mean, mean - 1.96 * sem, mean + 1.96 * sem


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_summary() -> pd.DataFrame:
    return pd.read_csv(RESULTS_DIR / "multi_rep_summary.csv")


def epoch_cost_curves() -> pd.DataFrame:
    """Cumulative realized cost for arrivals through each epoch."""
    df = pd.read_csv(RESULTS_DIR / "multi_rep_epoch_detail.csv")
    df = df.sort_values(["scenario", "policy", "rep", "epoch"])

    df["cum_cost"] = df.groupby(["scenario", "policy", "rep"])["epoch_cost"].cumsum()

    df["hour"] = (df["epoch"] + 1) * EPOCH_HOURS
    return df[["scenario", "policy", "rep", "epoch", "hour", "cum_cost"]]


def sanity_check_curves(curves: pd.DataFrame) -> None:
    """Check the final point against total cost, allowing per-epoch rounding."""
    summary = load_summary()
    final = (
        curves.sort_values("epoch")
        .groupby(["scenario", "policy", "rep"])
        .tail(1)
        .set_index(["scenario", "policy", "rep"])["cum_cost"]
    )
    ref = summary.set_index(["scenario", "policy", "rep"])["total_cost"]
    diff = (final - ref).abs()
    tolerance = (N_EPOCHS + 1) * 0.005 + 1e-9
    if diff.isna().any() or diff.max() > tolerance:
        raise SystemExit("Final-epoch costs disagree with summary totals")
    print(f"  sanity check OK: final-epoch cost matches summary (max diff {diff.max():.3g})")


def mean_detect_delay(summary: pd.DataFrame) -> dict[str, float]:
    """Mean detection delay per scenario (adaptive arm only)."""
    out = {}
    sub = summary[summary["policy"] == "adaptive"]
    for scen in SCENARIO_ORDER:
        vals = sub[sub["scenario"] == scen]["detect_delay"].dropna()
        out[scen] = float(vals.mean()) if len(vals) else float("nan")
    return out


# ---------------------------------------------------------------------------
# Figure 1: cumulative cost, 2x2
# ---------------------------------------------------------------------------
def fig_cumulative_cost(curves: pd.DataFrame, delays: dict[str, float]):
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.8), sharex=True)

    for ax, scen in zip(axes.ravel(), SCENARIO_ORDER):
        meta = SCENARIOS[scen]
        for policy in ("robust", "adaptive"):
            piv = (
                curves[(curves["scenario"] == scen) & (curves["policy"] == policy)]
                .pivot_table(index="rep", columns="hour", values="cum_cost")
                .sort_index(axis=1)
            )
            arr = piv.to_numpy()
            hours = piv.columns.to_numpy().astype(float)
            mean, lo, hi = _mean_ci(arr)
            st = POLICY_STYLE[policy]
            ax.fill_between(hours, lo, hi, color=st["color"], alpha=0.18, linewidth=0)
            ax.plot(
                hours, mean, color=st["color"], ls=st["ls"],
                label=f"{policy.capitalize()} (n={arr.shape[0]})",
            )

        surge_start = meta["surge_start"]
        if surge_start is not None:
            ax.axvline(
                surge_start, color="0.35", ls="--", lw=1.1,
                label="Surge onset",
            )
            d = delays[scen]
            if np.isfinite(d):
                t_det = surge_start + d
                piv_a = (
                    curves[(curves["scenario"] == scen)
                           & (curves["policy"] == "adaptive")]
                    .pivot_table(index="rep", columns="hour", values="cum_cost")
                    .sort_index(axis=1)
                )
                y = _mean_ci(piv_a.to_numpy())[0]
                h = piv_a.columns.to_numpy().astype(float)
                y_at = float(np.interp(t_det, h, y))
                ax.plot(
                    [t_det], [y_at], marker="*", ms=11, color="none",
                    markeredgecolor=st_color("adaptive"), markeredgewidth=1.3,
                    linestyle="none", zorder=5,
                    label=f"Mean detection (+{d:.1f}h)",
                )

        ax.set_title(SCENARIO_LABELS[scen])
        ax.set_xlim(0, N_EPOCHS * EPOCH_HOURS)
        ax.legend(loc="upper left", frameon=False, fontsize=7)
        # Headroom so bar/label tops never clip the axes frame.
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi + 0.16 * (hi - lo))

    for ax in axes[1]:
        ax.set_xlabel("Time (h)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Cumulative cost")
    axes.ravel()[0].annotate(
        "curves coincide exactly:\ndetector never fires",
        xy=(0.97, 0.06), xycoords="axes fraction", ha="right",
        fontsize=7, style="italic", color="0.35",
    )
    fig.suptitle(
        "Cumulative cost by arrival epoch (mean $\\pm$ 95% CI)",
        fontsize=10, y=0.995,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return save_fig(fig, "fig_cumulative_cost.pdf")


def st_color(policy: str) -> str:
    return POLICY_STYLE[policy]["color"]


# ---------------------------------------------------------------------------
# Figure 2: observed detection delay
# ---------------------------------------------------------------------------
def fig_detection_delay(summary: pd.DataFrame, delays: dict[str, float]):
    scen = [s for s in SCENARIO_ORDER if s != "baseline"]
    labels = [SCENARIO_LABELS[s] for s in scen]
    obs = [delays[s] for s in scen]

    x = np.arange(len(scen), dtype=float)

    # Standard error of the mean detection delay, 30 reps.
    sub = summary[summary["policy"] == "adaptive"]
    err = []
    for s in scen:
        v = sub[sub["scenario"] == s]["detect_delay"].dropna().to_numpy()
        err.append(1.96 * v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0.0)

    fig, ax = plt.subplots(figsize=(5.0, 3.1))
    ax.bar(
        x, obs, width=0.5, color=st_color("adaptive"),
        yerr=err, capsize=3, ecolor="0.25", error_kw={"lw": 1},
        label="Observed mean $\\pm$ 95% CI",
    )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Detection delay (h)")
    ax.legend(loc="upper left", frameon=False, fontsize=7.5)
    ax.set_title(
        "Observed CUSUM detection delay",
        fontsize=9.5,
    )
    fig.tight_layout()
    return save_fig(fig, "fig_detection_delay.pdf")


# ---------------------------------------------------------------------------
# Figure 3: acuity-stratified waits (equity diagnostic)
# ---------------------------------------------------------------------------
def fig_acuity_waits():
    """Acuity-stratified mean wait per policy.

    Diverted patients are excluded from the wait statistics (they are counted
    in n_diverted by experiments/run_stress_tests.py::compute_acuity_waits),
    so a lower routine mean wait under adaptive is a *selection* effect of
    diverting routine load, not an improvement in the treated population.
    The diverted counts are annotated on each panel for that reason.
    """
    df = pd.read_csv(RESULTS_DIR / "acuity_waits.csv")

    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.8), sharey=True)
    x = np.arange(len(ACUITY_ORDER), dtype=float)
    w = 0.38

    for ax, scen in zip(axes.ravel(), SCENARIO_ORDER):
        for k, policy in enumerate(("robust", "adaptive")):
            sub = df[(df["scenario"] == scen) & (df["policy"] == policy)]
            means = [
                sub[sub["acuity"] == a]["mean_wait"].mean() for a in ACUITY_ORDER
            ]
            div = [sub[sub["acuity"] == a]["n_diverted"].mean() for a in ACUITY_ORDER]
            st = POLICY_STYLE[policy]
            off = (k - 0.5) * w
            ax.bar(x + off, means, width=w, color=st["color"],
                   label=policy.capitalize())
            for xi, (m, nd) in enumerate(zip(means, div)):
                ax.text(xi + off, m, f"{m:.1f}", ha="center", va="bottom",
                        fontsize=6.4)

        # Diverted counts as a separate row of small grey text under the axis,
        # so they never collide with the wait-value labels.
        for xi, ac in enumerate(ACUITY_ORDER):
            sub = df[(df["scenario"] == scen) & (df["acuity"] == ac)]
            nd = sub["n_diverted"].mean()
            if nd > 0.5:
                ax.text(
                    xi, -0.19, f"{nd:.0f} diverted", ha="center", va="top",
                    fontsize=5.8, color="0.35", transform=ax.get_xaxis_transform(),
                )

        ax.set_xticks(x)
        ax.set_xticklabels([a.capitalize() for a in ACUITY_ORDER])
        ax.set_title(SCENARIO_LABELS[scen])
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi + 0.08 * (hi - lo))

    for ax in axes[1]:
        ax.set_xlabel("Acuity stratum")
    for ax in axes[:, 0]:
        ax.set_ylabel("Mean wait (h)")

    axes.ravel()[0].legend(loc="upper left", frameon=False, fontsize=7.5)
    fig.suptitle(
        "Acuity-stratified mean wait by policy (mean of 30 reps).\n"
        "Diverted patients are excluded from the wait statistics; the grey "
        "count under Routine is the mean number diverted\nunder the adaptive "
        "arm, so a lower routine wait there is a selection effect of diversion, "
        "not a faster service time.",
        fontsize=8.2, y=1.02,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    return save_fig(fig, "fig_acuity_waits.pdf")


# ---------------------------------------------------------------------------
# Figure 4: long-horizon (T=168h)
# ---------------------------------------------------------------------------
def fig_long_horizon():
    """Paired savings in the separate long-horizon experiment."""
    df = pd.read_csv(RESULTS_DIR / "long_horizon.csv")
    labels = {
        "baseline": "Baseline",
        "flash_flood": "Transient surge",
        "creeping_crisis": "Compounded drift",
    }
    fig, ax = plt.subplots(figsize=(7.0, 3.2))
    for scenario, rows in df[df["policy"] == "adaptive"].groupby("scenario"):
        gains = rows.pivot(index="rep", columns="t", values="gain_vs_robust").sort_index(axis=1)
        mean, lo, hi = _mean_ci(gains.to_numpy())
        line, = ax.plot(gains.columns, mean, label=labels.get(scenario, scenario))
        ax.fill_between(gains.columns, lo, hi, color=line.get_color(), alpha=0.18, linewidth=0)
    ax.set_xlabel("Arrival hour")
    ax.set_ylabel("Cumulative cost savings")
    ax.set_title("Long-horizon paired cost savings")
    ax.legend(frameon=False)
    fig.tight_layout()
    return save_fig(fig, "fig_long_horizon.pdf")


# ---------------------------------------------------------------------------
def main() -> None:
    set_pub_style()
    summary = load_summary()
    curves = epoch_cost_curves()
    sanity_check_curves(curves)
    delays = mean_detect_delay(summary)

    written = [
        fig_cumulative_cost(curves, delays),
        fig_detection_delay(summary, delays),
        fig_acuity_waits(),
        fig_long_horizon(),
    ]
    for p in written:
        size = p.stat().st_size
        status = "OK" if size > 1000 else "SUSPICIOUSLY SMALL"
        print(f"  wrote {p}  ({size} bytes) [{status}]")


if __name__ == "__main__":
    main()
