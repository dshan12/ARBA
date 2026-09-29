import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.manifest import write_manifest
from src.environment import EDEnvironment
from src.oracle import HindsightOracle
from src.patient import ACUITY_WEIGHTS, Acuity
from src.policies import AdaptivePolicy, RobustPolicy

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"

DURATION = 48.0
N_REPS = 10

LAMBDA_BASE_VALS = [5, 10, 20]
SURGE_MULT_VALS = [2, 3, 5]
SCENARIO_KEYS = ["flash_flood", "creeping_crisis", "acuity_flip"]
H_VALS = [3, 5, 8]
B_MAX_VALS = [10, 20, 30]
GAMMA_VALS = [0.1, 0.2, 0.3]
WINDOW_VALS = [4, 6, 12]

SCENARIO_PARAMS = {
    "flash_flood": {
        "surge_start": 24,
        "surge_duration": 12,
    },
    "creeping_crisis": {
        "surge_start": 12,
        "surge_duration": 36,
    },
    "acuity_flip": {
        "surge_start": 24,
        "surge_duration": 24,
        "acuity_composition": {
            Acuity.CRITICAL: 0.25,
            Acuity.URGENT: 0.45,
            Acuity.ROUTINE: 0.30,
        },
    },
}


def run_config(lambda_base, surge_mult, scenario_key, H, B_max, rep, seed,
               gamma=0.2, fast_window=6, duration=DURATION):
    scenario = SCENARIO_PARAMS[scenario_key]

    env_r = EDEnvironment(
        B_max=B_max,
        lambda_base=lambda_base,
        surge_mult=surge_mult,
        seed=seed,
        **scenario,
    )
    env_a = EDEnvironment(
        B_max=B_max,
        lambda_base=lambda_base,
        surge_mult=surge_mult,
        seed=seed,
        **scenario,
    )

    robust_policy = RobustPolicy(lambda_adv=lambda_base, B_max=B_max, gamma=gamma)
    adaptive_policy = AdaptivePolicy(
        lambda_adv=lambda_base, B_max=B_max, threshold=H,
        gamma=gamma, fast_window=fast_window,
    )

    pat_r = env_r.run(duration=duration, allocation_policy=robust_policy)
    pat_a = env_a.run(duration=duration, allocation_policy=adaptive_policy)

    cost_r = _total_weighted_wait(pat_r, duration)
    cost_a = _total_weighted_wait(pat_a, duration)

    oracle = HindsightOracle(B_max=B_max)
    V_star = oracle.compute_optimal(pat_r, total_time=duration)

    regret_r = cost_r - V_star
    regret_a = cost_a - V_star

    return {
        "lambda_base": lambda_base,
        "surge_mult": surge_mult,
        "scenario": scenario_key,
        "H": H,
        "B_max": B_max,
        "gamma": gamma,
        "fast_window": fast_window,
        "rep": rep,
        "V_star": round(V_star, 2),
        "cost_robust": round(cost_r, 2),
        "cost_adaptive": round(cost_a, 2),
        "regret_robust": round(regret_r, 2),
        "regret_adaptive": round(regret_a, 2),
        "n_patients_robust": len(pat_r),
        "n_patients_adaptive": len(pat_a),
        "avg_wait_robust": round(
            float(np.mean([p.wait_time for p in pat_r if p.service_start is not None])), 4
        ),
        "avg_wait_adaptive": round(
            float(np.mean([p.wait_time for p in pat_a if p.service_start is not None])), 4
        ),
        "p95_wait_robust": round(
            float(np.percentile([p.wait_time for p in pat_r if p.service_start is not None], 95)), 4
        ),
        "p95_wait_adaptive": round(
            float(np.percentile([p.wait_time for p in pat_a if p.service_start is not None], 95)), 4
        ),
    }


def _total_weighted_wait(patients, total_time: float):
    total = 0.0
    for p in patients:
        if getattr(p, "diverted", False):
            total += float(getattr(p, "divert_cost", 4.0))
            continue
        w = total_time if p.service_start is None else p.wait_time
        total += ACUITY_WEIGHTS[p.acuity] * w
    return total


def parse_args():
    parser = argparse.ArgumentParser(description="Factorial sensitivity sweep")
    parser.add_argument("--lambda-base", type=float, nargs="+", default=LAMBDA_BASE_VALS)
    parser.add_argument("--surge-mult", type=float, nargs="+", default=SURGE_MULT_VALS)
    parser.add_argument("--scenarios", nargs="+", default=SCENARIO_KEYS)
    parser.add_argument("--h", type=float, nargs="+", default=H_VALS,
                        help="CUSUM thresholds")
    parser.add_argument("--b-max", type=int, nargs="+", default=B_MAX_VALS)
    parser.add_argument("--gamma", type=float, nargs="+", default=GAMMA_VALS,
                        help="Reservation fractions")
    parser.add_argument("--window", type=int, nargs="+", default=WINDOW_VALS,
                        help="AdaptivePolicy fast_window values")
    parser.add_argument("--reps", type=int, default=N_REPS)
    parser.add_argument("--duration", type=float, default=DURATION)
    parser.add_argument("--seed-base", type=int, default=2000)
    parser.add_argument("--output", type=str, default="factorial_results.csv")
    return parser.parse_args()


def main():
    args = parse_args()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    factors = list(itertools.product(
        args.lambda_base, args.surge_mult, args.scenarios,
        args.h, args.b_max, args.gamma, args.window,
    ))
    total = len(factors)
    print(f"Running {total} configurations × {args.reps} reps = {total * args.reps} simulations")

    rows = []
    idx = 0
    all_seeds = []
    for lambda_base, surge_mult, scenario_key, H, B_max, gamma, window in factors:
        for rep in range(args.reps):
            seed = args.seed_base + idx * 100 + rep
            all_seeds.append(seed)
            row = run_config(lambda_base, surge_mult, scenario_key, H, B_max,
                             rep, seed, gamma=gamma, fast_window=window,
                             duration=args.duration)
            rows.append(row)
        idx += 1
        if idx % 10 == 0:
            print(f"  {idx}/{total} configurations done")

    df = pd.DataFrame(rows)
    csv_path = RESULTS_DIR / args.output
    df.to_csv(csv_path, index=False)
    write_manifest(
        csv_path,
        params={
            "lambda_base_vals": args.lambda_base,
            "surge_mult_vals": args.surge_mult,
            "scenarios": args.scenarios,
            "H_vals": args.h,
            "B_max_vals": args.b_max,
            "gamma_vals": args.gamma,
            "window_vals": args.window,
            "n_reps": args.reps,
            "duration": args.duration,
            "seed_base": args.seed_base,
            "scenario_configs": {k: str(v) for k, v in SCENARIO_PARAMS.items()},
        },
        seeds=all_seeds,
    )
    print(f"Wrote {len(df)} rows to {csv_path.name}")
    print(df.groupby(["scenario", "H"]).agg({
        "cost_robust": "mean",
        "cost_adaptive": "mean",
        "avg_wait_robust": "mean",
        "avg_wait_adaptive": "mean",
    }).round(2))


if __name__ == "__main__":
    main()
