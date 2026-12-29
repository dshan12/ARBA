"""Sensitivity sweeps: *when* does change-triggered reallocation pay?

Three sweeps, each a one-dimensional slice through the design:

1. ``duration``   -- lifetime of a composition shift. Short shifts are the
   over-reaction trap (reallocate in, then out); long ones are where adaptation
   pays. Finds the crossover where change-triggered overtakes fixed.
2. ``threshold``  -- CUSUM alarm threshold ``h``. Traces the classical
   sensitivity/false-alarm tradeoff: small ``h`` detects fast but switches on
   noise, large ``h`` is quiet but slow.
3. ``switchcost`` -- cost per bed moved. Higher switching cost should erode
   (and eventually reverse) the advantage of adapting.

Outputs (in ``results/``):
    reallocation_sweep_duration.csv
    reallocation_sweep_threshold.csv
    reallocation_sweep_switchcost.csv
plus ``.manifest.json`` sidecars.

Usage:
    python -m experiments.run_reallocation_sensitivity --sweep duration
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from experiments.manifest import write_manifest
from experiments.run_reallocation_study import (
    DEFAULT_BASE_RATE,
    DEFAULT_UNITS,
    run_one,
)
from src.reallocation.scenarios import (
    COMPOSITION_MULT,
    StableDemand,
    SuddenStep,
    TemporarySpike,
)

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
POLICIES = ["fixed", "periodic", "change_triggered", "oracle"]


def _mean(rows, policy, metric):
    vals = [float(r[metric]) for r in rows if r["policy"] == policy]
    return float(np.mean(vals)) if vals else float("nan")


def _se(rows, policy, metric):
    vals = np.array([float(r[metric]) for r in rows if r["policy"] == policy])
    return float(np.std(vals, ddof=1) / np.sqrt(vals.size)) if vals.size > 1 else 0.0


def _sweep_rows(label, seeds, horizon, B, switch_cost, regime, policy_kwargs):
    rows = []
    for rep, seed in enumerate(seeds):
        for r in run_one(DEFAULT_UNITS, B, horizon, switch_cost, regime, seed,
                         policy_kwargs):
            r.update(sweep_value=label, rep=rep, seed=seed)
            rows.append(r)
    return rows


def sweep_duration(args, seeds, policy_kwargs):
    out = []
    for dur in args.durations:
        regime = TemporarySpike(DEFAULT_BASE_RATE, COMPOSITION_MULT,
                                t0=args.tau, dur=dur)
        rows = _sweep_rows(dur, seeds, args.horizon, args.b_max,
                           args.switching_cost, regime, policy_kwargs)
        rec = {"duration": dur}
        for pol in POLICIES:
            rec[f"unmet_{pol}"] = round(_mean(rows, pol, "unmet_weighted"), 2)
            rec[f"switch_{pol}"] = round(_mean(rows, pol, "switching_cost"), 2)
            rec[f"cost_{pol}"] = round(_mean(rows, pol, "total_cost"), 2)
        rec["ct_minus_fixed"] = round(rec["unmet_change_triggered"]
                                      - rec["unmet_fixed"], 2)
        rec["ct_wins"] = bool(rec["ct_minus_fixed"] < 0)
        out.append(rec)
        print(f"    dur={dur:5.1f}  fixed={rec['unmet_fixed']:7.1f} "
              f"CT={rec['unmet_change_triggered']:7.1f} "
              f"CT-fixed={rec['ct_minus_fixed']:7.1f}  wins={rec['ct_wins']}")
    return out, "reallocation_sweep_duration.csv"


def sweep_threshold(args, seeds, policy_kwargs):
    out = []
    for h in args.thresholds:
        kw = dict(policy_kwargs, threshold=h)
        # Stable: false alarms / unnecessary switching.
        stable_rows = _sweep_rows(
            h, seeds, args.horizon, args.b_max, args.switching_cost,
            StableDemand(DEFAULT_BASE_RATE), kw,
        )
        # Sudden: detection delay cost on a genuine sustained shift.
        sudden_rows = _sweep_rows(
            h, seeds, args.horizon, args.b_max, args.switching_cost,
            SuddenStep(DEFAULT_BASE_RATE, COMPOSITION_MULT, t0=args.tau), kw,
        )
        rec = {
            "threshold": h,
            "stable_switch_cost": round(
                _mean(stable_rows, "change_triggered", "switching_cost"), 2),
            "stable_unmet": round(
                _mean(stable_rows, "change_triggered", "unmet_weighted"), 2),
            "stable_detections": round(
                _mean(stable_rows, "change_triggered", "n_detections"), 2),
            "sudden_unmet": round(
                _mean(sudden_rows, "change_triggered", "unmet_weighted"), 2),
            "sudden_first_detection": round(
                _mean(sudden_rows, "change_triggered", "first_detection"), 2),
        }
        rec["false_alarm_tax"] = round(rec["stable_switch_cost"] / max(
            1e-9, _mean(stable_rows, "fixed", "switching_cost") + 1.0), 2)
        out.append(rec)
        print(f"    h={h:5.1f}  stable_switch={rec['stable_switch_cost']:6.1f} "
              f"stable_det={rec['stable_detections']:4.1f} "
              f"sudden_unmet={rec['sudden_unmet']:7.1f} "
              f"first_det={rec['sudden_first_detection']:6.1f}")
    return out, "reallocation_sweep_threshold.csv"


def sweep_switchcost(args, seeds, policy_kwargs):
    out = []
    for c in args.switch_costs:
        rec = {"switch_cost": c}
        for regime_name, regime in [
            ("sudden", SuddenStep(DEFAULT_BASE_RATE, COMPOSITION_MULT,
                                  t0=args.tau)),
            ("spike", TemporarySpike(DEFAULT_BASE_RATE, COMPOSITION_MULT,
                                     t0=args.tau, dur=args.spike_duration)),
        ]:
            rows = _sweep_rows(c, seeds, args.horizon, args.b_max, c,
                               regime, policy_kwargs)
            for pol in POLICIES:
                rec[f"{regime_name}_{pol}_unmet"] = round(
                    _mean(rows, pol, "unmet_weighted"), 2)
                rec[f"{regime_name}_{pol}_cost"] = round(
                    _mean(rows, pol, "total_cost"), 2)
            rec[f"{regime_name}_ct_minus_fixed"] = round(
                rec[f"{regime_name}_change_triggered_unmet"]
                - rec[f"{regime_name}_fixed_unmet"], 2)
            rec[f"{regime_name}_ct_wins"] = bool(
                rec[f"{regime_name}_ct_minus_fixed"] < 0)
        out.append(rec)
        print(f"    c={c:5.1f}  sudden CT-fixed="
              f"{rec['sudden_ct_minus_fixed']:7.1f} "
              f"(wins={rec['sudden_ct_wins']})  spike CT-fixed="
              f"{rec['spike_ct_minus_fixed']:7.1f} "
              f"(wins={rec['spike_ct_wins']})")
    return out, "reallocation_sweep_switchcost.csv"


def main() -> None:
    ap = argparse.ArgumentParser(description="Reallocation sensitivity sweeps")
    ap.add_argument("--sweep", required=True,
                    choices=["duration", "threshold", "switchcost"])
    ap.add_argument("--reps", type=int, default=24)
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
    ap.add_argument("--durations", nargs="+", type=float,
                    default=[2, 4, 6, 9, 12, 18, 24, 36, 60])
    ap.add_argument("--thresholds", nargs="+", type=float,
                    default=[1, 2, 3, 5, 8, 12])
    ap.add_argument("--switch-costs", nargs="+", type=float,
                    default=[0, 5, 15, 30, 50, 80])
    args = ap.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    seeds = [args.seed_base + rep for rep in range(args.reps)]
    policy_kwargs = dict(period=args.period, threshold=args.threshold,
                         rel_shift=args.rel_shift, est_window=args.est_window)

    if args.sweep == "duration":
        rows, fname = sweep_duration(args, seeds, policy_kwargs)
    elif args.sweep == "threshold":
        rows, fname = sweep_threshold(args, seeds, policy_kwargs)
    else:
        rows, fname = sweep_switchcost(args, seeds, policy_kwargs)

    path = RESULTS_DIR / fname
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    manifest = write_manifest(
        path,
        params={"sweep": args.sweep, "reps": args.reps,
                "horizon": args.horizon, "B_max": args.b_max,
                "switching_cost": args.switching_cost, "period": args.period,
                "threshold": args.threshold, "rel_shift": args.rel_shift,
                "est_window": args.est_window, "tau": args.tau,
                "spike_duration": args.spike_duration,
                "durations": args.durations, "thresholds": args.thresholds,
                "switch_costs": args.switch_costs},
        seeds=seeds,
    )
    print(f"Wrote {path}")
    print(f"Wrote {manifest}")


if __name__ == "__main__":
    main()
