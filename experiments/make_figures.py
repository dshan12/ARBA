r"""Generate the paper's figures from the on-disk results CSVs.

Reads
    results/multi_rep_summary.csv       (30-rep closed-loop summary)
    results/multi_rep_epoch_detail.csv  (8h-epoch cost detail)
    results/acuity_waits.csv            (acuity-stratified waits, equity)
    results/long_horizon.csv            (T=168h hourly trajectories)

Writes vector PDFs into paper/:
    fig_cumulative_regret.pdf   2x2 panels, per scenario
    fig_detection_delay.pdf     mean delay per scenario + Lorden bound
    fig_acuity_waits.pdf        acuity-stratified mean waits per policy
    fig_long_horizon.pdf        T=168h regret trajectories (+ descriptive inset)

Cumulative-regret convention
----------------------------
``multi_rep_epoch_detail.csv`` ships a ``cumulative_regret`` column that is
documented-broken: it subtracts the FULL-horizon hindsight optimum V_star
from a PARTIAL-horizon cost, so it is negative for every epoch but the last.
This script never reads that column. Instead it recomputes the trajectory
from ``epoch_cost`` as

    R(t_e) = sum_{i<=e} epoch_cost_i  -  V_star * (e + 1) / n_epochs

i.e. cumulative cost minus the linearly prorated oracle share. At the final
epoch this reduces exactly to the summary ``regret`` column. ``\caption``s in
the paper state this convention; keep them in sync if you change it here.

Usage:
    python -m experiments.make_figures
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
PAPER_DIR = Path(__file__).resolve().parent.parent / "paper"

EPOCH_HOURS = 8.0
N_EPOCHS = 6
N_REPS = 30
CUSUM_THRESHOLD = 5.0
LAMBDA_0 = 10.0

# Scenario metadata mirroring experiments/run_stress_tests.py::SCENARIOS.
# lambda_1 is the rate the Lorden bound is evaluated at. For the two step-shift
# scenarios it is the surge rate; for the gradual drift we use the *minimum*
# shift delta_min=2 (Lorden's bound is worst-case over shifts, so the
# conservative value is the smallest one the detector must handle).
SCENARIOS: dict[str, dict] = {
    "baseline": {
        "label": "Baseline (no surge)",
        "surge_start": None,
        "lambda_1": None,
    },
    "flash_flood": {
        "label": "Flash Flood",
        "surge_start": 24.0,
        "lambda_1": 30.0,  # lambda_0 * surge_mult (3x)
    },
    "creeping_crisis": {
        "label": "Creeping Crisis",
        "surge_start": 12.0,
        "lambda_1": 12.0,  # lambda_0 + delta_min (minimum detectable shift)
    },
    "acuity_flip": {
        "label": "Acuity Flip",
        "surge_start": 24.0,
        "lambda_1": 20.0,  # lambda_0 * surge_mult (2x)
    },
}

SCENARIO_ORDER = ["baseline", "flash_flood", "creeping_crisis", "acuity_flip"]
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


def _lorden_bound(lambda_1: float) -> float:
    """Lorden (1971) expected detection delay (h + kappa)/D_KL, crude overshoot.

    Matches the numbers in Table~\\ref{tab:detect} of the paper (2.93 / 38.26 /
    4.89 for flash flood / creeping crisis / acuity flip).
    """
    from src.theory import _lorden_delay

    return float(_lorden_delay(CUSUM_THRESHOLD, LAMBDA_0, lambda_1, "crude"))


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_summary() -> pd.DataFrame:
    return pd.read_csv(RESULTS_DIR / "multi_rep_summary.csv")


def epoch_regret_curves() -> pd.DataFrame:
    """Recomputed per-(scenario, policy, rep) cumulative regret trajectories.

    Deliberately ignores the shipped ``cumulative_regret`` column (see module
    docstring). Returns one row per (scenario, policy, rep, epoch) with
    columns ``hour`` (end of the epoch, in hours) and ``cum_regret``.
    """
    df = pd.read_csv(RESULTS_DIR / "multi_rep_epoch_detail.csv")
    df = df.sort_values(["scenario", "policy", "rep", "epoch"])

    df["cum_cost"] = df.groupby(["scenario", "policy", "rep"])["epoch_cost"].cumsum()

    # V_star is the full-horizon hindsight optimum. It is a property of the
    # (scenario, rep) patient stream, so read it off the robust arm (whose
    # arrivals are not perturbed by diversion) and broadcast to both arms.
    # multi_rep_summary.csv carries it directly; take it from there so this
    # script does not have to re-infer it from cost columns.
    summary = load_summary()
    vstar_lookup = (
        summary[summary["policy"] == "robust"]
        .set_index(["scenario", "rep"])["V_star"]
    )
    keys = pd.MultiIndex.from_arrays([df["scenario"], df["rep"]])
    v_star = pd.Series(vstar_lookup.reindex(keys).to_numpy(), index=df.index)
    if v_star.isna().any():
        raise SystemExit("V_star missing for some (scenario, rep); check summary CSV")

    n_epochs = df.groupby(["scenario", "policy", "rep"])["epoch"].transform("max") + 1
    df["cum_regret"] = df["cum_cost"] - v_star * ((df["epoch"] + 1) / n_epochs)
    df["hour"] = (df["epoch"] + 1) * EPOCH_HOURS
    return df[["scenario", "policy", "rep", "epoch", "hour", "cum_regret"]]


def sanity_check_curves(curves: pd.DataFrame) -> None:
    """The final-epoch curve point must equal the summary ``regret`` column."""
    summary = load_summary()
    final = (
        curves.sort_values("epoch")
        .groupby(["scenario", "policy", "rep"])
        .tail(1)
        .set_index(["scenario", "policy", "rep"])["cum_regret"]
    )
    ref = summary.set_index(["scenario", "policy", "rep"])["regret"]
    diff = (final - ref).abs().max()
    if diff > 1e-6 * max(1.0, float(ref.abs().max())):
        raise SystemExit(
            f"recomputed regret curves disagree with summary regret "
            f"(max abs diff {diff:.4g}); refusing to write figures"
        )
    print(f"  sanity check OK: final-epoch regret matches summary (max diff {diff:.3g})")


def mean_detect_delay(summary: pd.DataFrame) -> dict[str, float]:
    """Mean detection delay per scenario (adaptive arm only)."""
    out = {}
    sub = summary[summary["policy"] == "adaptive"]
    for scen in SCENARIO_ORDER:
        vals = sub[sub["scenario"] == scen]["detect_delay"].dropna()
        out[scen] = float(vals.mean()) if len(vals) else float("nan")
    return out


# ---------------------------------------------------------------------------
# Figure 1: cumulative regret, 2x2
# ---------------------------------------------------------------------------
def fig_cumulative_regret(curves: pd.DataFrame, delays: dict[str, float]):
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.8), sharex=True)

    for ax, scen in zip(axes.ravel(), SCENARIO_ORDER):
        meta = SCENARIOS[scen]
        for policy in ("robust", "adaptive"):
            piv = (
                curves[(curves["scenario"] == scen) & (curves["policy"] == policy)]
                .pivot_table(index="rep", columns="hour", values="cum_regret")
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
                    .pivot_table(index="rep", columns="hour", values="cum_regret")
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

        ax.set_title(meta["label"])
        ax.set_xlim(0, N_EPOCHS * EPOCH_HOURS)
        ax.legend(loc="upper left", frameon=False, fontsize=7)
        # Headroom so bar/label tops never clip the axes frame.
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi + 0.16 * (hi - lo))

    for ax in axes[1]:
        ax.set_xlabel("Time (h)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Cumulative regret")
    axes.ravel()[0].annotate(
        "curves coincide exactly:\ndetector never fires",
        xy=(0.97, 0.06), xycoords="axes fraction", ha="right",
        fontsize=7, style="italic", color="0.35",
    )
    fig.suptitle(
        "Cumulative regret vs prorated hindsight optimum "
        "(mean $\\pm$ 95% CI, 30 reps)", fontsize=10, y=0.995,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return save_fig(fig, "fig_cumulative_regret.pdf")


def st_color(policy: str) -> str:
    return POLICY_STYLE[policy]["color"]


# ---------------------------------------------------------------------------
# Figure 2: detection delay + Lorden bound
# ---------------------------------------------------------------------------
def fig_detection_delay(summary: pd.DataFrame, delays: dict[str, float]):
    scen = [s for s in SCENARIO_ORDER if s != "baseline"]
    labels = [SCENARIOS[s]["label"] for s in scen]
    obs = [delays[s] for s in scen]
    bound = [_lorden_bound(SCENARIOS[s]["lambda_1"]) for s in scen]

    x = np.arange(len(scen), dtype=float)
    w = 0.38

    # Standard error of the mean detection delay, 30 reps.
    sub = summary[summary["policy"] == "adaptive"]
    err = []
    for s in scen:
        v = sub[sub["scenario"] == s]["detect_delay"].dropna().to_numpy()
        err.append(1.96 * v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0.0)

    fig, ax = plt.subplots(figsize=(5.0, 3.1))
    ax.bar(
        x - w / 2, obs, width=w, color=st_color("adaptive"),
        yerr=err, capsize=3, ecolor="0.25", error_kw={"lw": 1},
        label="Observed mean $\\pm$ 95% CI",
    )
    ax.bar(
        x + w / 2, bound, width=w, color="0.72", edgecolor="0.4",
        label="Lorden bound $(h+\\kappa)/D_{\\mathrm{KL}}$",
    )
    for xi, (o, b) in enumerate(zip(obs, bound)):
        ax.text(xi - w / 2, o, f"{o:.1f}", ha="center", va="bottom", fontsize=7)
        ax.text(xi + w / 2, b, f"{b:.1f}", ha="center", va="bottom", fontsize=7)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Detection delay (h)")
    ax.set_yscale("log")
    ax.set_ylim(1.0, max(bound) * 2.2)
    ax.legend(loc="upper left", frameon=False, fontsize=7.5)
    ax.set_title(
        f"CUSUM detection delay vs Lorden bound ($h={CUSUM_THRESHOLD:g}$)",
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
        ax.set_title(SCENARIOS[scen]["label"])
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
    """Regret-vs-time at T=168h, robust vs adaptive, baseline + flash flood.

    The log-log inset is *descriptive only*. A prior audit found that
    exponent fits to these trajectories are unsupported (the horizon is too
    short and the prorated-oracle definition makes early-time values
    negative), so no exponent is fitted and no growth claim is made.
    """
    df = pd.read_csv(RESULTS_DIR / "long_horizon.csv")

    scen_present = [s for s in ("baseline", "flash_flood") if s in set(df["scenario"])]
    fig, axes = plt.subplots(1, len(scen_present), figsize=(7.0, 3.2))
    if len(scen_present) == 1:
        axes = [axes]

    n_points = int(df["t"].nunique())
    allow_inset = n_points >= 48

    for ax, scen in zip(axes, scen_present):
        for policy in ("robust", "adaptive"):
            piv = (
                df[(df["scenario"] == scen) & (df["policy"] == policy)]
                .pivot_table(index="rep", columns="t", values="cumulative_regret")
                .sort_index(axis=1)
            )
            arr = piv.to_numpy()
            t = piv.columns.to_numpy().astype(float)
            mean, lo, hi = _mean_ci(arr)
            st = POLICY_STYLE[policy]
            ax.fill_between(t, lo, hi, color=st["color"], alpha=0.18, linewidth=0)
            ax.plot(t, mean, color=st["color"], label=f"{policy.capitalize()}")

        if scen == "flash_flood":
            ax.axvline(24.0, color="0.35", ls="--", lw=1.1, label="Surge onset")
        ax.set_title(
            "Flash Flood" if scen == "flash_flood" else "Baseline (no surge)"
        )
        ax.set_xlabel("Time (h)")
        ax.set_ylabel("Cumulative regret (prorated oracle)")
        ax.legend(loc="upper left", frameon=False, fontsize=7.5)
        if allow_inset and scen == "flash_flood":
            # Headroom at the bottom so the inset never sits on the curves.
            lo, hi = ax.get_ylim()
            ax.set_ylim(lo - 0.46 * (hi - lo), hi)

        # Descriptive log-log inset on the robust-minus-adaptive gap.
        if allow_inset and scen == "flash_flood":
            piv_r = (
                df[(df["scenario"] == scen) & (df["policy"] == "robust")]
                .pivot_table(index="rep", columns="t", values="cumulative_regret")
                .sort_index(axis=1)
            )
            piv_a = (
                df[(df["scenario"] == scen) & (df["policy"] == "adaptive")]
                .pivot_table(index="rep", columns="t", values="cumulative_regret")
                .sort_index(axis=1)
            )
            gap = (piv_r - piv_a).mean(axis=0).to_numpy()
            t = piv_r.columns.to_numpy().astype(float)
            m = (t > 0) & (gap > 0)
            # Placed low-left, in the band the trajectories never enter, so it
            # cannot occlude data.
            axi = ax.inset_axes([0.11, 0.10, 0.46, 0.24])
            axi.plot(t[m], gap[m], color=st_color("robust"), lw=1.1)
            axi.set_xscale("log")
            axi.set_yscale("log")
            axi.tick_params(
                axis="both", which="both", labelbottom=False,
                labelsize=5.5, pad=1, length=2,
            )
            axi.grid(True, alpha=0.3)
            axi.set_facecolor("white")
            axi.text(
                0.03, 0.92, "gap, log--log", transform=axi.transAxes,
                fontsize=6.2, va="top", ha="left", color="0.25",
            )

    fig.suptitle(
        f"Long-horizon cumulative regret, $T=168$h (mean $\\pm$ 95% CI, "
        f"{int(df['rep'].nunique())} reps). The log--log inset is "
        "descriptive only: no growth exponent is fitted or claimed.",
        fontsize=8.2, y=1.0,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    return save_fig(fig, "fig_long_horizon.pdf")


# ---------------------------------------------------------------------------
def main() -> None:
    set_pub_style()
    summary = load_summary()
    curves = epoch_regret_curves()
    sanity_check_curves(curves)
    delays = mean_detect_delay(summary)

    written = [
        fig_cumulative_regret(curves, delays),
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
