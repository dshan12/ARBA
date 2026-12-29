"""Equity- and uncertainty-aware reallocation (Sun et al., 2023).

The main reallocation study compares *when* to revise a bed split under a
single efficiency objective. Sun et al. (2023) argue that equity should be
part of the optimisation, that an :math:`\\varepsilon`-constraint sweep should
trace the efficiency/equity frontier, and that demand uncertainty should enter
through CVaR constraints. This experiment adds those three elements to the
allocation decision and asks what they cost.

Two analyses
------------
**Analytic frontier.** For each regime's post-shift offered-load vector,
enumerate every integer split and trace the exact nondominated
``(equity, efficiency)`` frontier. Report the price of a 25/50/75% reduction
in disparity, and the price of CVaR robustness under a +/-15% load stress set.

**Paired simulation.** On common random numbers, compare the existing
efficiency-only policies against the same timing rules using:

* an ``epsilon``-constrained allocator (cap = 50% of the efficiency split's
  disparity, re-computed at every revision);
* a CVaR-robust allocator (``alpha=0.8`` over the stress set);
* the combination.

All policies start from the *same* efficiency split, so differences are
attributable to the adaptation target, not the starting point. Equity is
scored *ex post* as the sum of absolute deviations of the realized per-unit
blocking fractions, which is the empirical analogue of the analytic metric.

Outputs
-------
results/reallocation_equity_frontier.csv  exact Pareto points per regime
results/reallocation_equity_designs.csv   efficiency/equity/CVaR designs
results/reallocation_equity_sim.csv       one row per (regime, rep, policy)
results/reallocation_equity_summary.csv   means, SEs, paired deltas

Usage
-----
    python -m experiments.run_reallocation_equity --reps 20
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy import stats

from experiments.manifest import write_manifest
from experiments.run_reallocation_study import (
    DEFAULT_BASE_RATE,
    DEFAULT_UNITS,
    build_regimes,
)
from src.reallocation.allocation import optimal_split, patient_alloc_weights
from src.reallocation.equity import (
    best_split,
    empirical_cvar,
    make_allocator,
    pareto_frontier,
    total_blocking,
)
from src.reallocation.model import FlexibleCapacityEnv, generate_stream
from src.reallocation.policies import (
    ChangeTriggeredAllocation,
    FixedAllocation,
    PeriodicAllocation,
)

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"

B = 20
WEIGHTS = np.array([u.weight for u in DEFAULT_UNITS], dtype=float)
MEAN_SERVICE = np.array([u.mean_service for u in DEFAULT_UNITS], dtype=float)
ALLOC_W = patient_alloc_weights(WEIGHTS, MEAN_SERVICE)

#: Additive load stress set: each unit +/-15% around its reference load.
SCEN_MULT = np.array(
    [[a, b] for a in (0.85, 1.0, 1.15) for b in (0.85, 1.0, 1.15)],
    dtype=float,
)

#: Representative post-shift time used to read off each regime's loads.
T_EVAL = {
    "stable": 72.0,
    "sudden": 96.0,
    "gradual": 96.0,
    "spike": 54.0,
    "volume": 96.0,
}


def _scenario_values(loads, x, scenarios):
    return np.array(
        [total_blocking(s, x, ALLOC_W) for s in scenarios], dtype=float
    )


def frontier_rows(regimes) -> list[dict]:
    """Exact Pareto frontier for each regime's evaluation-time load vector."""
    rows: list[dict] = []
    for name, regime in regimes.items():
        t = T_EVAL[name]
        loads = regime.rate(t) * MEAN_SERVICE
        pts = pareto_frontier(loads, B, ALLOC_W, MEAN_SERVICE)
        for i, p in enumerate(pts):
            rows.append({
                "regime": name,
                "t_eval": t,
                "load_crit": round(float(loads[0]), 4),
                "load_gen": round(float(loads[1]), 4),
                "point": i,
                "split_crit": p["split"][0],
                "split_gen": p["split"][1],
                "efficiency": round(float(p["efficiency"]), 6),
                "equity": round(float(p["equity"]), 6),
                "is_efficiency": bool(i == len(pts) - 1),
                "is_min_equity": bool(i == 0),
            })
        print(
            f"  {name:7s} loads={np.round(loads, 2)} "
            f"frontier points={len(pts)} "
            f"(min equity {pts[0]['equity']:.3f}, "
            f"efficiency split equity {pts[-1]['equity']:.3f})"
        )
    return rows


def design_rows(regimes) -> list[dict]:
    """Efficiency, epsilon-constrained, CVaR, and combined designs."""
    rows: list[dict] = []
    for name, regime in regimes.items():
        t = T_EVAL[name]
        loads = regime.rate(t) * MEAN_SERVICE
        scenarios = loads * SCEN_MULT
        eff = best_split(loads, B, ALLOC_W, MEAN_SERVICE)
        eff_eq = eff.equity
        designs = [("efficiency", eff, np.inf)]
        for frac in (0.25, 0.50, 0.75):
            cap = frac * eff_eq
            designs.append((
                f"cap{int(frac * 100)}",
                best_split(loads, B, ALLOC_W, MEAN_SERVICE, epsilon=cap),
                cap,
            ))
        for alpha in (0.80, 0.90):
            designs.append((
                f"cvar{int(alpha * 100)}",
                best_split(
                    loads, B, ALLOC_W, MEAN_SERVICE,
                    scenarios=scenarios, alpha=alpha,
                ),
                np.inf,
            ))
        cap = 0.50 * eff_eq
        designs.append((
            "cap50_cvar80",
            best_split(
                loads, B, ALLOC_W, MEAN_SERVICE,
                epsilon=cap, scenarios=scenarios, alpha=0.80,
            ),
            cap,
        ))

        for method, res, cap in designs:
            vals = _scenario_values(loads, res.x, scenarios)
            rows.append({
                "regime": name,
                "t_eval": t,
                "load_crit": round(float(loads[0]), 4),
                "load_gen": round(float(loads[1]), 4),
                "method": method,
                "epsilon": (round(float(cap), 6)
                            if np.isfinite(cap) else ""),
                "split_crit": int(res.x[0]),
                "split_gen": int(res.x[1]),
                "efficiency": round(float(res.efficiency), 6),
                "equity": round(float(res.equity), 6),
                "expected_loss": round(float(vals.mean()), 6),
                "cvar80": round(float(empirical_cvar(vals, 0.80)), 6),
                "cvar90": round(float(empirical_cvar(vals, 0.90)), 6),
                "feasible": bool(res.feasible),
            })
    return rows


def print_prices(designs: list[dict]) -> None:
    """Console summary of the price of equity and robustness."""
    regimes = []
    for r in designs:
        if r["regime"] not in regimes:
            regimes.append(r["regime"])

    def get(regime, method):
        return next(r for r in designs
                    if r["regime"] == regime and r["method"] == method)

    print("\nPrice of equity (blocked patients/hour, analytic):")
    print("  " + "regime".ljust(9) + "eff".rjust(9) + "eq@eff".rjust(9)
          + "eff@50%".rjust(10) + "d_eff%".rjust(9) + "d_eq%".rjust(8))
    for reg in regimes:
        e = get(reg, "efficiency")
        q = get(reg, "cap50")
        d_eff = (q["efficiency"] - e["efficiency"]) / e["efficiency"] * 100
        d_eq = (q["equity"] - e["equity"]) / e["equity"] * 100
        print(f"  {reg:9s}{e['efficiency']:9.3f}{e['equity']:9.3f}"
              f"{q['efficiency']:10.3f}{d_eff:8.1f}%{d_eq:7.0f}%")

    print("\nPrice of robustness (expected and CVaR80 loss):")
    print("  " + "regime".ljust(9) + "E_eff".rjust(9) + "E_cvar".rjust(9)
          + "d_E%".rjust(8) + "C_eff".rjust(9) + "C_cvar".rjust(9)
          + "d_C%".rjust(8))
    for reg in regimes:
        e = get(reg, "efficiency")
        c = get(reg, "cvar80")
        d_e = (c["expected_loss"] - e["expected_loss"]) / e["expected_loss"] * 100
        d_c = (c["cvar80"] - e["cvar80"]) / e["cvar80"] * 100
        print(f"  {reg:9s}{e['expected_loss']:9.3f}{c['expected_loss']:9.3f}"
              f"{d_e:7.1f}%{e['cvar80']:9.3f}{c['cvar80']:9.3f}{d_c:7.1f}%")


def _make_policies(common, x0, *, period, threshold, rel_shift, est_window,
                   frac, alpha):
    """Nine policies: efficiency, equity, CVaR, and combined x 2 timers."""
    eq = make_allocator(epsilon_fraction=frac, kind="sad")
    cvar = make_allocator(scenarios=SCEN_MULT, alpha=alpha, kind="sad")
    combo = make_allocator(
        epsilon_fraction=frac, scenarios=SCEN_MULT, alpha=alpha, kind="sad"
    )
    ct = dict(threshold=threshold, rel_shift=rel_shift,
              est_window=est_window)
    return [
        ("fixed", FixedAllocation(**common, initial_split=x0)),
        ("periodic_eff", PeriodicAllocation(
            **common, period=period, initial_split=x0)),
        ("periodic_eq", PeriodicAllocation(
            **common, period=period, allocator=eq, initial_split=x0)),
        ("periodic_cvar", PeriodicAllocation(
            **common, period=period, allocator=cvar, initial_split=x0)),
        ("periodic_eq_cvar", PeriodicAllocation(
            **common, period=period, allocator=combo, initial_split=x0)),
        ("ct_eff", ChangeTriggeredAllocation(
            **common, **ct, initial_split=x0)),
        ("ct_eq", ChangeTriggeredAllocation(
            **common, **ct, allocator=eq, initial_split=x0)),
        ("ct_cvar", ChangeTriggeredAllocation(
            **common, **ct, allocator=cvar, initial_split=x0)),
        ("ct_eq_cvar", ChangeTriggeredAllocation(
            **common, **ct, allocator=combo, initial_split=x0)),
    ]


def _arrivals_by_unit(stream, K: int) -> np.ndarray:
    counts = np.zeros(K, dtype=int)
    for (_t, k, _s) in stream.arrivals:
        counts[k] += 1
    return counts


def _realized_sad(unmet_by_unit, arrivals_by_unit) -> float:
    unmet = np.asarray(unmet_by_unit, dtype=float)
    arrivals = np.asarray(arrivals_by_unit, dtype=float)
    frac = np.divide(unmet, arrivals, out=np.zeros_like(unmet),
                     where=arrivals > 0)
    return float(np.abs(frac - frac.mean()).sum())


def run_sim(regimes, reps, seed_base, policy_kwargs) -> list[dict]:
    rows: list[dict] = []
    for name, regime in regimes.items():
        print(f"  Regime: {name}")
        for rep in range(reps):
            seed = seed_base + rep
            env = FlexibleCapacityEnv(
                DEFAULT_UNITS, B, policy_kwargs["horizon"],
                switching_cost=policy_kwargs["switching_cost"],
            )
            stream = generate_stream(
                regime, policy_kwargs["horizon"], seed, DEFAULT_UNITS
            )
            base_loads = regime.base_rate * MEAN_SERVICE
            x0 = optimal_split(base_loads, B, ALLOC_W)
            arrivals = _arrivals_by_unit(stream, len(DEFAULT_UNITS))
            common = dict(
                units=DEFAULT_UNITS, B=B, weights=env.weights,
                mean_service=env.mean_service, base_rate=regime.base_rate,
            )
            for pol_name, policy in _make_policies(
                common, x0,
                period=policy_kwargs["period"],
                threshold=policy_kwargs["threshold"],
                rel_shift=policy_kwargs["rel_shift"],
                est_window=policy_kwargs["est_window"],
                frac=policy_kwargs["frac"],
                alpha=policy_kwargs["alpha"],
            ):
                m = env.run(policy, stream, regime.base_rate)
                rows.append({
                    "regime": name,
                    "rep": rep,
                    "seed": seed,
                    "policy": pol_name,
                    "unmet_weighted": m.unmet_weighted,
                    "unmet_count": m.unmet_count,
                    "unmet_rate": round(m.unmet_rate, 5),
                    "idle_bed_hours": round(m.idle_bed_hours, 3),
                    "switching_cost": round(m.switching_cost, 3),
                    "beds_moved": m.beds_moved,
                    "n_moves": m.n_moves,
                    "realized_sad": round(
                        _realized_sad(m.unmet_by_unit, arrivals), 6
                    ),
                    "blocked_crit": round(
                        m.unmet_by_unit[0] / max(arrivals[0], 1), 5
                    ),
                    "blocked_gen": round(
                        m.unmet_by_unit[1] / max(arrivals[1], 1), 5
                    ),
                    "n_detections": len(getattr(policy, "detections", [])),
                    "first_detection": (
                        getattr(policy, "detections", [None])[0]
                        if getattr(policy, "detections", []) else -1.0
                    ),
                })
            if (rep + 1) % max(1, reps // 5) == 0:
                print(f"    rep {rep + 1}/{reps}")
    return rows


SUMMARY_METRICS = [
    "unmet_weighted", "realized_sad", "switching_cost", "beds_moved",
]


def _paired_block(diffs: np.ndarray) -> dict:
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
    regimes = []
    for r in rows:
        if r["regime"] not in regimes:
            regimes.append(r["regime"])
    out: list[dict] = []
    for regime in regimes:
        by: dict[str, dict[str, np.ndarray]] = {}
        for pol in policies:
            sub = [r for r in rows
                   if r["regime"] == regime and r["policy"] == pol]
            by[pol] = {
                m: np.array([float(r[m]) for r in sub]) for m in SUMMARY_METRICS
            }
        for pol in policies:
            rec: dict = {"regime": regime, "policy": pol}
            for m in SUMMARY_METRICS:
                arr = by[pol][m]
                rec[f"{m}_mean"] = round(float(arr.mean()), 3)
                rec[f"{m}_se"] = (
                    round(float(arr.std(ddof=1) / np.sqrt(arr.size)), 3)
                    if arr.size > 1 else 0.0
                )
            # Paired deltas against the do-nothing baseline and, where it
            # exists, the efficiency-only policy with the same timing rule.
            baselines = ["fixed"]
            if pol.startswith("periodic_") and pol != "periodic_eff":
                baselines.append("periodic_eff")
            if pol.startswith("ct_") and pol != "ct_eff":
                baselines.append("ct_eff")
            for base in baselines:
                for m in ("unmet_weighted", "realized_sad"):
                    blk = _paired_block(by[pol][m] - by[base][m])
                    rec[f"{m}_vs_{base}"] = round(blk["mean"], 3)
                    rec[f"{m}_vs_{base}_p"] = round(blk["t_p"], 5)
                    rec[f"{m}_vs_{base}_w_p"] = round(blk["w_p"], 5)
            out.append(rec)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Equity/CVaR-aware reallocation experiment"
    )
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--horizon", type=float, default=168.0)
    ap.add_argument("--switching-cost", type=float, default=5.0)
    ap.add_argument("--period", type=float, default=12.0)
    ap.add_argument("--threshold", type=float, default=8.0)
    ap.add_argument("--rel-shift", type=float, default=1.0)
    ap.add_argument("--est-window", type=int, default=6)
    ap.add_argument("--frac", type=float, default=0.5,
                    help="equity cap as a fraction of the efficiency "
                         "split's disparity")
    ap.add_argument("--alpha", type=float, default=0.8)
    ap.add_argument("--seed-base", type=int, default=9000)
    ap.add_argument("--tau", type=float, default=48.0)
    ap.add_argument("--spike-duration", type=float, default=12.0)
    ap.add_argument("--regimes", nargs="+",
                    default=["stable", "sudden", "gradual", "spike", "volume"])
    args = ap.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    regimes = build_regimes(t0=args.tau, spike_dur=args.spike_duration)
    regimes = {k: regimes[k] for k in args.regimes}

    print("Exact efficiency/equity frontier")
    f_rows = frontier_rows(regimes)
    f_path = RESULTS_DIR / "reallocation_equity_frontier.csv"
    with open(f_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(f_rows[0].keys()))
        w.writeheader()
        w.writerows(f_rows)

    print("\nAllocation designs")
    d_rows = design_rows(regimes)
    d_path = RESULTS_DIR / "reallocation_equity_designs.csv"
    with open(d_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(d_rows[0].keys()))
        w.writeheader()
        w.writerows(d_rows)
    print_prices(d_rows)

    print("\nPaired simulation")
    policy_kwargs = dict(
        horizon=args.horizon,
        switching_cost=args.switching_cost,
        period=args.period,
        threshold=args.threshold,
        rel_shift=args.rel_shift,
        est_window=args.est_window,
        frac=args.frac,
        alpha=args.alpha,
    )
    s_rows = run_sim(
        regimes, args.reps, args.seed_base, policy_kwargs
    )
    s_path = RESULTS_DIR / "reallocation_equity_sim.csv"
    with open(s_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(s_rows[0].keys()))
        w.writeheader()
        w.writerows(s_rows)

    policies = [
        "fixed", "periodic_eff", "periodic_eq", "periodic_cvar",
        "periodic_eq_cvar", "ct_eff", "ct_eq", "ct_cvar", "ct_eq_cvar",
    ]
    summary = summarize(s_rows, policies)
    summ_path = RESULTS_DIR / "reallocation_equity_summary.csv"
    summ_fields: list[str] = []
    for rec in summary:
        for key in rec:
            if key not in summ_fields:
                summ_fields.append(key)
    with open(summ_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=summ_fields,
                           extrasaction="ignore")
        w.writeheader()
        w.writerows(summary)

    manifest = write_manifest(
        s_path,
        params={
            "reps": args.reps, "horizon": args.horizon,
            "switching_cost": args.switching_cost, "period": args.period,
            "threshold": args.threshold, "rel_shift": args.rel_shift,
            "est_window": args.est_window, "frac": args.frac,
            "alpha": args.alpha, "tau": args.tau,
            "spike_duration": args.spike_duration, "regimes": args.regimes,
            "B": B, "units": [(u.name, u.weight, u.mean_service)
                              for u in DEFAULT_UNITS],
            "base_rate": DEFAULT_BASE_RATE.tolist(),
            "scenario_mult": SCEN_MULT.tolist(),
            "t_eval": T_EVAL,
            "equity": "SAD of per-unit blocking probabilities",
            "pairing": "one NHPP stream per seed shared by all policies",
            "initial_split": "efficiency split at base loads, shared by all",
        },
        seeds=[args.seed_base + r for r in range(args.reps)],
    )

    print(f"\nWrote {len(f_rows)} frontier rows -> {f_path}")
    print(f"Wrote {len(d_rows)} design rows -> {d_path}")
    print(f"Wrote {len(s_rows)} sim rows -> {s_path}")
    print(f"Wrote summary -> {summ_path}")
    print(f"Wrote manifest -> {manifest}")

    print("\nSimulated outcomes (mean):")
    header = ("  " + "regime".ljust(9) + "policy".ljust(18)
              + "unmet".rjust(9) + "sad".rjust(9) + "switch".rjust(9))
    print(header)
    for regime in args.regimes:
        for pol in policies:
            rec = next(r for r in summary
                       if r["regime"] == regime and r["policy"] == pol)
            print(f"  {regime:9s}{pol:18s}"
                  f"{rec['unmet_weighted_mean']:9.1f}"
                  f"{rec['realized_sad_mean']:9.3f}"
                  f"{rec['switching_cost_mean']:9.1f}")


if __name__ == "__main__":
    main()
