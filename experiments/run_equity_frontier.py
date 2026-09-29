"""Multiobjective evaluation of the admission-control policy.

The headline experiments score the adaptive policy under a single
scalarization: the 1/10/100 acuity-weighted wait. That number is an
*efficiency* score, and it prices a diverted patient at a flat
``divert_cost`` regardless of how long they would actually have waited in
the ED. This experiment re-scores the same runs under three objectives and
reports how much of the efficiency gain survives the harsher accounting:

1. **Efficiency** -- total 1/10/100 weighted wait (the headline metric).
2. **Equity (Rawlsian)** -- the wait of the worst-off acuity class. The
   whole gain accrues to routine patients, so a max-min score over acuity
   classes should barely move.
3. **Opportunity cost** -- diverted patients charged their *counterfactual*
   ED wait, measured with ``shadow_diversion=True``. Diverted patients are
   replayed into the queue but served without consuming a bed, so policy
   dynamics and every headline number are unchanged while the true
   "what did we cost them?" becomes observable.

The headline honesty check is ``gain_survival_pct``: the share of the
efficiency gain that remains once diversion is charged at its counterfactual
opportunity cost. Near zero means the gain is a transfer of burden rather
than a welfare improvement, and we report the number either way.

We also solve for ``c*`` -- the flat divert price at which diversion would
be opportunity-cost neutral -- and sweep ``divert_cost`` to trace the
efficiency/equity tradeoff frontier.

Usage:
    python -m experiments.run_equity_frontier [--reps 20] [--duration 48]
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as st

from experiments.manifest import write_manifest
from src.equity import (
    EquityObjective,
    MissingCounterfactualError,
    neutral_divert_cost,
    pareto_front,
    policy_equity_report,
    score_run,
)
from src.simulation import SimulationRunner

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"

SCENARIOS: dict[str, dict] = {
    "flash_flood": {
        "scenario": "flash_flood",
        "scenario_params": {
            "surge_start": 24,
            "surge_mult": 3.0,
            "surge_duration": 12,
        },
    },
    "creeping_crisis": {
        "scenario": "creeping_crisis",
        "scenario_params": {
            "surge_start": 12,
            "surge_mult": 2.5,
            "surge_duration": 36,
            "drift_rate": 0.01,
            "drift_start": 12,
        },
    },
}


def _run(scenario: str, policy: str, seed: int, duration: float,
         lambda_base: float, b_max: int, divert_cost: float,
         shadow: bool) -> tuple[dict, list]:
    cfg = SCENARIOS[scenario]
    kwargs = {}
    if divert_cost is not None:
        kwargs["divert_cost"] = divert_cost
    runner = SimulationRunner(B_max=b_max, duration=duration, seed=seed)
    metrics = runner.run_scenario(
        lambda_base=lambda_base,
        policy_type=policy,
        scenario=cfg["scenario"],
        scenario_params=cfg["scenario_params"],
        policy_kwargs=kwargs or None,
        return_patients=True,
        shadow_diversion=shadow,
    )
    return metrics, metrics["patients"]


def main() -> None:
    ap = argparse.ArgumentParser(description="Multiobjective equity experiment")
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--duration", type=float, default=48.0)
    ap.add_argument("--lambda-base", type=float, default=10.0)
    ap.add_argument("--b-max", type=int, default=20)
    ap.add_argument("--seed-base", type=int, default=5000)
    ap.add_argument("--scenarios", nargs="+", default=list(SCENARIOS))
    args = ap.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    neutral_costs: list[float] = []
    sweep_rows: list[dict] = []

    for scenario in args.scenarios:
        for rep in range(args.reps):
            seed = args.seed_base + rep
            scores = {}
            for policy in ("robust", "adaptive"):
                # The adaptive arm needs shadow mode to price diversion.
                shadow = policy == "adaptive"
                metrics, patients = _run(
                    scenario, policy, seed, args.duration, args.lambda_base,
                    args.b_max, divert_cost=None, shadow=shadow,
                )
                scores[policy] = score_run(
                    patients, args.duration, label=policy,
                    baseline=scores.get("robust"),
                )
                if policy == "adaptive":
                    try:
                        neutral_costs.append(neutral_divert_cost(patients, args.duration))
                    except MissingCounterfactualError:
                        pass

            for row in policy_equity_report(
                [scores["robust"], scores["adaptive"]], baseline_label="robust"
            ):
                # `label` is the policy name ("robust"/"adaptive"); rename it
                # to `policy` so the grouped summaries below read naturally.
                rows.append({
                    "scenario": scenario, "rep": rep,
                    "policy": row.pop("label"), **row,
                })

        # divert_cost sweep traces the efficiency/equity tradeoff
        for dc in (2.0, 4.0, 8.0, 16.0):
            eff, eq, opp, nd = [], [], [], []
            for rep in range(min(args.reps, 10)):
                seed = args.seed_base + rep
                # shadow=True keeps the opportunity objective evaluable
                # across the sweep; it does not perturb policy dynamics
                # or the efficiency number.
                _, patients = _run(
                    scenario, "adaptive", seed, args.duration, args.lambda_base,
                    args.b_max, divert_cost=dc, shadow=True,
                )
                s = score_run(patients, args.duration, label=f"adaptive_dc{dc}")
                eff.append(s.efficiency_cost)
                eq.append(s.equity_min_wait)
                opp.append(s.opportunity_cost)
                nd.append(s.n_diverted)
            sweep_rows.append({
                "scenario": scenario, "divert_cost": dc,
                "efficiency_cost": float(np.mean(eff)),
                "equity_min_wait": float(np.mean(eq)),
                "opportunity_cost": float(np.mean(opp)),
                "n_diverted": float(np.mean(nd)),
            })

    df = pd.DataFrame(rows)
    sweep = pd.DataFrame(sweep_rows)
    out = RESULTS_DIR / "equity_frontier.csv"
    df.to_csv(out, index=False)
    (RESULTS_DIR / "equity_frontier_sweep.csv").write_text(sweep.to_csv(index=False))

    # ---- printed report -------------------------------------------------
    for scenario in args.scenarios:
        sub = df[df.scenario == scenario]
        agg = sub.groupby("policy").agg({
            "efficiency_cost": "mean", "equity_min_wait": "mean",
            "opportunity_cost": "mean", "n_diverted": "mean",
            "mean_wait_critical": "mean", "mean_wait_urgent": "mean",
            "mean_wait_routine": "mean",
        }).round(2)
        print(f"\n=== {scenario} (n={sub.rep.nunique()} reps) ===")
        print(agg.to_string())

        ad = sub[sub.policy == "adaptive"]
        rb = sub[sub.policy == "robust"]
        for metric in ("efficiency_cost", "opportunity_cost"):
            r = rb[metric].values
            a = ad[metric].values
            t, p = st.ttest_rel(r, a)
            red = 100.0 * (r.mean() - a.mean()) / r.mean()
            print(f"  {metric:18s}: reduction={red:6.2f}%  t={t:7.2f}  p={p:.2e}")
        surv = ad["gain_survival_pct"].mean()
        eq_delta = ad["equity_delta"].mean()
        print(f"  gain_survival_pct (opportunity/efficiency) = {surv:.1f}%")
        print(f"  equity_min_wait delta (robustmin - adaptive) = {eq_delta:+.2f} h")
        print(f"  mean wait critical: robust={rb['mean_wait_critical'].mean():.2f} "
              f"adaptive={ad['mean_wait_critical'].mean():.2f}")
        print(f"  mean wait routine : robust={rb['mean_wait_routine'].mean():.2f} "
              f"adaptive={ad['mean_wait_routine'].mean():.2f}")

    if neutral_costs:
        print(f"\nc* (opportunity-cost-neutral divert price) = "
              f"{np.mean(neutral_costs):.2f} h  (configured divert_cost = 4.0)")
        print("  => the fast-track wait assumption is optimistic by a factor of "
              f"{np.mean(neutral_costs) / 4.0:.1f}x")

    print("\n=== divert_cost sweep (tradeoff) ===")
    print(sweep.round(2).to_string(index=False))

    write_manifest(
        out,
        params={
            "reps": args.reps, "duration": args.duration,
            "lambda_base": args.lambda_base, "B_max": args.b_max,
            "scenarios": args.scenarios, "seed_base": args.seed_base,
            "objectives": ["efficiency(1/10/100)", "equity_min_wait(maxmin)",
                           "opportunity_cost(counterfactual)"],
            "c_star_mean": float(np.mean(neutral_costs)) if neutral_costs else None,
        },
        seeds=[args.seed_base + r for r in range(args.reps)],
    )
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
