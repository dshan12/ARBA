"""Long-horizon (T=168h) experiment measuring the *adaptive gain curve*.

Why this script exists
----------------------
The T=48h headline experiments are too short to say anything about regret
growth rates, and the honest statement in the paper is that total regret
versus a hindsight oracle is linear with a smaller slope (Theorem 2a), while
only the detection-plus-estimation overhead is O(log T) (Theorem 2b). To test
that prediction we need a long horizon and an estimable growth statistic.

The key simplification: the regret GAIN cancels the oracle exactly.

    G(t) = R_robust(t) - R_adaptive(t)
         = [C_robust(t) - V*(t)] - [C_adaptive(t) - V*(t)]
         = C_robust(t) - C_adaptive(t)

The hindsight optimum V*(t) is computed once per replication from the same
arrival stream and shared by both policies, so it drops out of the difference.
This removes the main approximation in earlier versions of this script, which
prorated the full-horizon V* linearly and produced a curve whose sign depended
on the proration convention rather than on either policy.

Theorem 2(a) predicts G(t) ~ (1 - rho) * C * (t - tau*)^+ : linear in t after
the change point, with a constant per-hour margin. That is a sharp,
falsifiable prediction, and it is what this script measures.

Paired-seed bookkeeping
-----------------------
Both policies are run from the same seed per replication, so they observe an
identical arrival stream. This is what makes G(t) meaningful: it isolates the
policy difference from arrival noise. The RNG is a single ``default_rng``
instance per environment, and the adaptive policy draws no randomness of its
own (diversion is a deterministic function of the state), so the streams stay
aligned for the whole run.

Output: results/long_horizon.csv with columns
    (scenario, rep, t, policy, cumulative_cost, gain_vs_robust, n_diverted,
     tau_star)
where cumulative_cost is the oracle-free realized cost curve and
gain_vs_robust is G(t) (identical on both policy rows by construction). A
.manifest.json sidecar records provenance.

Usage:
    python -m experiments.run_long_horizon [--duration 168] [--reps 20]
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

# Creeping Crisis is included because it produced the largest gain at T=48
# (39.2%) and its 36h drift window is the regime where a sustained per-hour
# margin should be most visible. Acuity Flip is omitted: its 2.3% gain is
# within the noise of a long run and would only add runtime.
SCENARIOS: dict[str, dict] = {
    "baseline": {"scenario": None, "scenario_params": None, "tau_star": None},
    "flash_flood": {
        "scenario": "flash_flood",
        "scenario_params": {
            "surge_start": 24,
            "surge_mult": 3.0,
            "surge_duration": 12,
        },
        "tau_star": 24,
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
        "tau_star": 12,
    },
}


def hourly_cumulative_cost(patients, duration: float) -> np.ndarray:
    """Oracle-free hourly cumulative realized cost for one run.

    A patient's entire weighted-wait cost is charged in the hour they arrive
    (their waiting is determined by that decision), which makes the curve
    monotone and interpretable. Diverted patients contribute their fixed
    divert cost. Never-served patients contribute weight * full horizon,
    matching the headline cost accounting in `SimulationRunner`.
    """
    n_hours = int(np.ceil(duration))
    hourly = np.zeros(n_hours)
    for p in patients:
        h = int(p.arrival_time)
        if h >= n_hours:
            continue
        if getattr(p, "diverted", False):
            hourly[h] += float(getattr(p, "divert_cost", 4.0))
            continue
        w = duration if p.service_start is None else p.wait_time
        hourly[h] += ACUITY_WEIGHTS[p.acuity] * w
    return np.cumsum(hourly)


def _as_hour(value):
    return -1 if value is None else int(value)


def main() -> None:
    parser = argparse.ArgumentParser(description="Long-horizon adaptive-gain experiment")
    parser.add_argument("--duration", type=float, default=168.0)
    parser.add_argument("--reps", type=int, default=20)
    parser.add_argument("--lambda-base", type=float, default=10.0)
    parser.add_argument("--b-max", type=int, default=20)
    parser.add_argument("--seed-base", type=int, default=3000)
    parser.add_argument(
        "--scenarios", nargs="+",
        default=["baseline", "flash_flood", "creeping_crisis"],
        choices=list(SCENARIOS),
    )
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    seeds = [args.seed_base + rep for rep in range(args.reps)]

    rows: list[dict] = []
    for scenario_name in args.scenarios:
        cfg = SCENARIOS[scenario_name]
        tau_star = cfg["tau_star"]
        print(f"  Scenario: {scenario_name}")
        for rep, seed in enumerate(seeds):
            curves: dict[str, np.ndarray] = {}
            meta: dict[str, dict] = {}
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
                curves[policy_type] = hourly_cumulative_cost(
                    metrics["patients"], args.duration
                )
                meta[policy_type] = metrics

            # Oracle-free gain: the shared hindsight optimum cancels exactly.
            gain = curves["robust"] - curves["adaptive"]

            n_diverted = meta["adaptive"].get("n_diverted", 0)
            # First trigger hour: divergence should not precede detection.
            trigger = meta["adaptive"].get("trigger_time")
            for t in range(len(gain)):
                for policy_type in ("robust", "adaptive"):
                    rows.append({
                        "scenario": scenario_name,
                        "rep": rep,
                        "t": t,
                        "policy": policy_type,
                        "cumulative_cost": round(float(curves[policy_type][t]), 2),
                        "gain_vs_robust": round(float(gain[t]), 2),
                        "n_diverted": int(n_diverted) if policy_type == "adaptive" else 0,
                        "tau_star": _as_hour(tau_star),
                        "trigger_t": -1 if trigger is None else int(trigger),
                    })
            print(f"    rep {rep + 1}/{args.reps}  final gain={gain[-1]:.0f}  "
                  f"diverted={n_diverted}  trigger={trigger}")
            _ = meta["adaptive"].get("V_star")  # oracle still recorded by runner

    csv_path = RESULTS_DIR / "long_horizon.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "scenario", "rep", "t", "policy", "cumulative_cost",
                "gain_vs_robust", "n_diverted", "tau_star", "trigger_t",
            ],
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
            "cost_def": "weight*wait charged in arrival hour; diverted=divert_cost; unserved=weight*duration",
            "gain_def": "G(t)=C_robust(t)-C_adaptive(t) (oracle cancels exactly)",
            "pairing": "same seed per rep for both policies; adaptive policy draws no RNG",
        },
        seeds=seeds,
    )
    print(f"Wrote {len(rows)} rows to {csv_path}")
    print(f"Wrote manifest to {manifest_path}")


if __name__ == "__main__":
    main()
