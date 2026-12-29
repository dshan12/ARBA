"""Main experiment: does detecting a demand change before reallocating beds help?

Design
------
Four allocation rules are compared on an identical, pre-generated demand
stream (common random numbers, so every difference is attributable to
allocation *timing*):

* ``fixed``            -- never revise the split (do-nothing benchmark).
* ``periodic``         -- revise every ``period`` hours on a clock.
* ``change_triggered`` -- revise only when a per-unit two-sided CUSUM fires.
* ``oracle``           -- clairvoyant receding-horizon benchmark.

Five demand regimes isolate *when* each rule wins:

* ``stable``      : no change              (false-alarm control).
* ``sudden``      : sustained composition shift (high-acuity up, general down).
* ``gradual``     : slow composition ramp.
* ``spike``       : transient composition shift (the over-reaction trap).
* ``volume``      : pure volume surge       (capacity-bound boundary case).

Outcomes are reported separately --- unmet demand, unused capacity, and
adjustment (switching) cost --- plus a price-weighted composite. Paired
per-seed differences against ``fixed``/``periodic``/``oracle`` are tested with
a paired t-test and Wilcoxon signed-rank.

Outputs
-------
results/reallocation_study.csv    one row per (regime, rep, policy)
results/reallocation_summary.csv  mean/SE and paired deltas per (regime, policy)

Usage
-----
    python -m experiments.run_reallocation_study --reps 40
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy import stats

from experiments.manifest import write_manifest
from src.reallocation.model import FlexibleCapacityEnv, Unit, generate_stream
from src.reallocation.policies import (
    ChangeTriggeredAllocation,
    FixedAllocation,
    OracleAllocation,
    PeriodicAllocation,
)
from src.reallocation.scenarios import (
    COMPOSITION_MULT,
    VOLUME_MULT,
    GradualDrift,
    StableDemand,
    SuddenStep,
    TemporarySpike,
)

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"

#: Default service lines: a small high-acuity unit and a large general unit.
DEFAULT_UNITS = [Unit("crit", 1.0, 3.0), Unit("gen", 1.0, 1.5)]
DEFAULT_BASE_RATE = np.array([2.0, 8.0])


def build_regimes(t0: float = 48.0, spike_dur: float = 12.0):
    """Return the ordered regime registry used by the study."""
    return {
        "stable": StableDemand(DEFAULT_BASE_RATE),
        "sudden": SuddenStep(DEFAULT_BASE_RATE, COMPOSITION_MULT, t0=t0),
        "gradual": GradualDrift(DEFAULT_BASE_RATE, COMPOSITION_MULT,
                                t0=t0, dur=48.0),
        "spike": TemporarySpike(DEFAULT_BASE_RATE, COMPOSITION_MULT,
                                t0=t0, dur=spike_dur),
        "volume": SuddenStep(DEFAULT_BASE_RATE, VOLUME_MULT, t0=t0,
                             name="volume"),
    }


def build_policies(units, B, weights, mean_service, base_rate, regime,
                   *, period: float, threshold: float, rel_shift: float,
                   est_window: int):
    """Instantiate the four policies with shared configuration."""
    common = dict(units=units, B=B, weights=weights,
                  mean_service=mean_service, base_rate=base_rate)
    return [
        FixedAllocation(**common),
        PeriodicAllocation(**common, period=period),
        ChangeTriggeredAllocation(**common, threshold=threshold,
                                  rel_shift=rel_shift, est_window=est_window),
        OracleAllocation(**common, regime=regime),
    ]


def run_one(units, B, horizon, switching_cost, regime, seed,
            policy_kwargs) -> list[dict]:
    """Run all four policies on one shared demand stream; return rows."""
    env = FlexibleCapacityEnv(
        units, B, horizon, switching_cost=switching_cost,
    )
    stream = generate_stream(regime, horizon, seed, units)
    rows = []
    for policy in build_policies(
        units, B, env.weights, env.mean_service, regime.base_rate, regime,
        **policy_kwargs,
    ):
        m = env.run(policy, stream, regime.base_rate)
        rows.append({
            "policy": policy.name,
            "unmet_count": m.unmet_count,
            "unmet_weighted": round(m.unmet_weighted, 3),
            "unmet_rate": round(m.unmet_rate, 5),
            "idle_bed_hours": round(m.idle_bed_hours, 3),
            "idle_fraction": round(m.idle_fraction, 5),
            "beds_moved": m.beds_moved,
            "n_moves": m.n_moves,
            "switching_cost": round(m.switching_cost, 3),
            "total_cost": round(m.total_cost, 3),
            "n_detections": len(getattr(policy, "detections", [])),
            "first_detection": (
                getattr(policy, "detections", [None])[0]
                if getattr(policy, "detections", []) else -1.0
            ),
        })
    return rows


SUMMARY_METRICS = [
    "unmet_count", "unmet_weighted", "idle_bed_hours",
    "switching_cost", "beds_moved", "total_cost",
]


def _paired_block(diffs: np.ndarray) -> dict:
    """Mean/SE and paired t / Wilcoxon p-values for a paired difference."""
    n = diffs.size
    mean = float(np.mean(diffs))
    se = float(np.std(diffs, ddof=1) / np.sqrt(n)) if n > 1 else 0.0
    if n > 1 and np.allclose(diffs, 0):
        t_p = w_p = 1.0
    else:
        t_p = float(stats.ttest_rel(np.zeros(n), diffs).pvalue) if n > 1 else 1.0
        try:
            w_p = float(stats.wilcoxon(diffs).pvalue) if n > 1 else 1.0
        except ValueError:
            w_p = 1.0
    return {"mean": mean, "se": se, "t_p": t_p, "w_p": w_p}


def summarize(rows: list[dict], policies: list[str]) -> list[dict]:
    """Build per-(regime, policy) means and paired deltas vs baselines."""
    regimes = []
    for r in rows:
        if r["regime"] not in regimes:
            regimes.append(r["regime"])
    out = []
    for regime in regimes:
        by_policy: dict[str, dict[str, list[float]]] = {}
        for pol in policies:
            sub = [r for r in rows if r["regime"] == regime and r["policy"] == pol]
            by_policy[pol] = {
                m: np.array([float(r[m]) for r in sub]) for m in SUMMARY_METRICS
            }
        for pol in policies:
            rec = {"regime": regime, "policy": pol}
            for m in SUMMARY_METRICS:
                rec[f"{m}_mean"] = round(float(np.mean(by_policy[pol][m])), 3)
                arr = by_policy[pol][m]
                rec[f"{m}_se"] = (
                    round(float(np.std(arr, ddof=1) / np.sqrt(arr.size)), 3)
                    if arr.size > 1 else 0.0
                )
            # Paired deltas on the two headline outcomes.
            for base in ("fixed", "periodic", "oracle"):
                if pol == base:
                    continue
                for m in ("unmet_weighted", "total_cost"):
                    d = by_policy[pol][m] - by_policy[base][m]
                    blk = _paired_block(d)
                    rec[f"{m}_vs_{base}"] = round(blk["mean"], 3)
                    rec[f"{m}_vs_{base}_p"] = round(blk["t_p"], 5)
                    rec[f"{m}_vs_{base}_w_p"] = round(blk["w_p"], 5)
            out.append(rec)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Reallocation-timing study")
    ap.add_argument("--reps", type=int, default=40)
    ap.add_argument("--horizon", type=float, default=168.0)
    ap.add_argument("--b-max", type=int, default=20)
    ap.add_argument("--switching-cost", type=float, default=5.0)
    ap.add_argument("--period", type=float, default=12.0)
    ap.add_argument("--threshold", type=float, default=8.0)
    ap.add_argument("--rel-shift", type=float, default=1.0)
    ap.add_argument("--est-window", type=int, default=6)
    ap.add_argument("--seed-base", type=int, default=9000)
    ap.add_argument("--tau", type=float, default=48.0)
    ap.add_argument("--spike-duration", type=float, default=12.0)
    ap.add_argument("--regimes", nargs="+",
                    default=["stable", "sudden", "gradual", "spike", "volume"])
    args = ap.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    regimes = build_regimes(t0=args.tau, spike_dur=args.spike_duration)
    seeds = [args.seed_base + rep for rep in range(args.reps)]
    policy_kwargs = dict(
        period=args.period, threshold=args.threshold,
        rel_shift=args.rel_shift, est_window=args.est_window,
    )
    policies = ["fixed", "periodic", "change_triggered", "oracle"]

    rows: list[dict] = []
    for regime_name in args.regimes:
        regime = regimes[regime_name]
        print(f"  Regime: {regime_name}")
        for rep, seed in enumerate(seeds):
            for r in run_one(
                DEFAULT_UNITS, args.b_max, args.horizon, args.switching_cost,
                regime, seed, policy_kwargs,
            ):
                r.update(regime=regime_name, rep=rep, seed=seed)
                rows.append(r)
            if (rep + 1) % max(1, args.reps // 5) == 0:
                print(f"    rep {rep + 1}/{args.reps}")

    fields = [
        "regime", "rep", "seed", "policy", "unmet_count", "unmet_weighted",
        "unmet_rate", "idle_bed_hours", "idle_fraction", "beds_moved",
        "n_moves", "switching_cost", "total_cost", "n_detections",
        "first_detection",
    ]
    csv_path = RESULTS_DIR / "reallocation_study.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    summary = summarize(rows, policies)
    summ_path = RESULTS_DIR / "reallocation_summary.csv"
    summ_fields = list(summary[0].keys())
    for r in summary:
        for k in r:
            if k not in summ_fields:
                summ_fields.append(k)
    with open(summ_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=summ_fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(summary)

    manifest = write_manifest(
        csv_path,
        params={
            "reps": args.reps, "horizon": args.horizon, "B_max": args.b_max,
            "switching_cost": args.switching_cost, "period": args.period,
            "threshold": args.threshold, "rel_shift": args.rel_shift,
            "est_window": args.est_window, "tau": args.tau,
            "spike_duration": args.spike_duration, "regimes": args.regimes,
            "units": [(u.name, u.weight, u.mean_service) for u in DEFAULT_UNITS],
            "base_rate": DEFAULT_BASE_RATE.tolist(),
            "composition_mult": COMPOSITION_MULT.tolist(),
            "volume_mult": VOLUME_MULT.tolist(),
            "pairing": "one NHPP stream per seed shared by all four policies",
            "idle_def": "B*horizon - integrated occupied bed-hours",
        },
        seeds=seeds,
    )
    print(f"Wrote {len(rows)} rows -> {csv_path}")
    print(f"Wrote summary -> {summ_path}")
    print(f"Wrote manifest -> {manifest}")

    # Console summary of the headline outcome.
    print("\nunmet_weighted (mean):")
    header = "  " + "regime".ljust(10) + "".join(
        p.rjust(17) for p in policies
    )
    print(header)
    for regime_name in args.regimes:
        line = "  " + regime_name.ljust(10)
        for pol in policies:
            rec = next(r for r in summary
                       if r["regime"] == regime_name and r["policy"] == pol)
            line += f"{rec['unmet_weighted_mean']:9.1f}±{rec['unmet_weighted_se']:<6.1f}"
        print(line)


if __name__ == "__main__":
    main()
