"""Long-horizon (T=168h) experiment: Flash Flood + Baseline, both policies.

The T=48h horizon is too short to distinguish log vs linear regret growth.
This script reuses SimulationRunner (no duplicated env/policy wiring) and
records hourly cumulative-regret trajectories so growth exponents can be fit.

Cumulative regret at hour t is defined as
    cum_cost(t) - V_star * (t / T),
where cum_cost(t) is the acuity-weighted wait cost of patients arrived by t
(unserved patients penalized with the full horizon, as in SimulationRunner)
and V_star is the full-horizon hindsight optimum, linearly prorated. The
prorating is an approximation; the trajectory *shape* (log vs linear) is
what distinguishes the growth regimes.

Usage:
    python -m experiments.run_long_horizon [--duration 168] [--reps 15]

Output: results/long_horizon.csv with columns
(rep, t, policy, cumulative_regret) plus a scenario column (the two
scenarios are stacked in one file), and a .manifest.json sidecar.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from experiments.manifest import write_manifest
from src.patient import ACUITY_WEIGHTS
from src.simulation import SimulationRunner

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"

SCENARIOS: dict[str, dict] = {
    "baseline": {"scenario": None, "scenario_params": None},
    "flash_flood": {
        "scenario": "flash_flood",
        "scenario_params": {
            "surge_start": 24,
            "surge_mult": 3.0,
            "surge_duration": 12,
        },
    },
}


def hourly_cumulative_regret(patients, V_star: float, duration: float) -> np.ndarray:
    """Hourly cumulative regret trajectory for one run."""
    n_hours = int(np.ceil(duration))
    hourly_cost = np.zeros(n_hours)
    for p in patients:
        h = int(p.arrival_time)
        if h >= n_hours:
            continue
        if getattr(p, "diverted", False):
            hourly_cost[h] += float(getattr(p, "divert_cost", 4.0))
            continue
        w = duration if p.service_start is None else p.wait_time
        hourly_cost[h] += ACUITY_WEIGHTS[p.acuity] * w
    cum_cost = np.cumsum(hourly_cost)
    # Linearly prorated oracle share (see module docstring).
    oracle_share = V_star * (np.arange(1, n_hours + 1) / duration)
    return cum_cost - oracle_share


def main() -> None:
    parser = argparse.ArgumentParser(description="Long-horizon regret experiment")
    parser.add_argument("--duration", type=float, default=168.0)
    parser.add_argument("--reps", type=int, default=15)
    parser.add_argument("--lambda-base", type=float, default=10.0)
    parser.add_argument("--b-max", type=int, default=20)
    parser.add_argument("--seed-base", type=int, default=3000)
    parser.add_argument(
        "--scenarios", nargs="+", default=["baseline", "flash_flood"],
        choices=list(SCENARIOS),
    )
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    seeds = [args.seed_base + rep for rep in range(args.reps)]

    rows: list[dict] = []
    for scenario_name in args.scenarios:
        cfg = SCENARIOS[scenario_name]
        print(f"  Scenario: {scenario_name}")
        for rep, seed in enumerate(seeds):
            for policy_type in ("robust", "adaptive"):
                runner = SimulationRunner(
                    B_max=args.b_max, duration=args.duration, seed=seed
                )
                metrics = runner.run_scenario(
                    lambda_base=args.lambda_base,
                    policy_type=policy_type,
                    scenario=cfg["scenario"],
                    scenario_params=cfg["scenario_params"],
                    return_patients=True,
                )
                traj = hourly_cumulative_regret(
                    metrics["patients"], metrics["V_star"], args.duration
                )
                for t, cr in enumerate(traj):
                    rows.append({
                        "scenario": scenario_name,
                        "rep": rep,
                        "t": t,
                        "policy": policy_type,
                        "cumulative_regret": round(float(cr), 2),
                    })
            print(f"    rep {rep + 1}/{args.reps} done")

    csv_path = RESULTS_DIR / "long_horizon.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["scenario", "rep", "t", "policy", "cumulative_regret"]
        )
        writer.writeheader()
        writer.writerows(rows)

    manifest_path = write_manifest(
        csv_path,
        params={
            "duration": args.duration,
            "n_reps": args.reps,
            "lambda_base": args.lambda_base,
            "B_max": args.b_max,
            "scenarios": args.scenarios,
            "scenario_configs": {k: SCENARIOS[k] for k in args.scenarios},
            "cumulative_regret_def": "cum_cost(t) - V_star*(t/T)",
        },
        seeds=seeds,
    )
    print(f"Wrote {len(rows)} rows to {csv_path}")
    print(f"Wrote manifest to {manifest_path}")


if __name__ == "__main__":
    main()
