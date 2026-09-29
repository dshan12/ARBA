"""Multi-replication experiment using MIMIC-calibrated parameters.

Usage:
    python -m experiments.mimic_validation [--synthetic] [--reps 10] [--duration 48]
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from src.environment import EDEnvironment
from experiments.manifest import write_manifest
from src.mimic_calibrator import get_mimic_calibrated_params
from src.oracle import HindsightOracle
from src.patient import ACUITY_WEIGHTS
from src.policies import AdaptivePolicy, RobustPolicy

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
DURATION = 48.0
B_MAX = 20
N_REPS = 10


def run_single_rep(
    seed: int,
    lambda_base: float,
    amplitude: float,
    phase: float,
    duration: float = DURATION,
    B_max: int = B_MAX,
    acuity_mix: dict | None = None,
    surge_start: int | None = 24,
    surge_mult: float = 3.0,
    surge_duration: int = 12,
) -> dict:
    """Run one replication comparing robust vs adaptive on MIMIC params.

    Applies the MIMIC-calibrated diurnal shape AND acuity mix, and runs the
    same flash-flood surge as the main experiments. The previous version set
    ``env.amplitude`` after construction (ignored, since lambda_t() hardcoded
    0.3), never passed ``acuity_mix`` (so it silently ran the NHAMCS 10/30/60
    mix while reporting "MIMIC validation"), and ran with no surge at all --
    which is why it reported a 0% difference.
    """
    from src.patient import Acuity

    # Keys may be Acuity members, their .value ("critical"), or bare names
    # ("CRITICAL") depending on the calibrator's output format.
    def _key(k):
        if isinstance(k, Acuity):
            return k
        try:
            return Acuity(k)
        except ValueError:
            return Acuity[str(k).upper()]

    mix = {_key(k): float(v) for k, v in acuity_mix.items()} if acuity_mix else None

    def make_env():
        return EDEnvironment(
            B_max=B_max,
            lambda_base=lambda_base,
            seed=seed,
            amplitude=amplitude,
            phase=phase,
            acuity_composition=mix,
            surge_start=surge_start,
            surge_mult=surge_mult,
            surge_duration=surge_duration,
        )

    env_r, env_a = make_env(), make_env()

    robust = RobustPolicy(lambda_adv=lambda_base, B_max=B_max)
    adaptive = AdaptivePolicy(lambda_adv=lambda_base, B_max=B_max)
    adaptive.surge_start_time = surge_start

    pat_r = env_r.run(duration=duration, allocation_policy=robust)
    pat_a = env_a.run(duration=duration, allocation_policy=adaptive)

    oracle = HindsightOracle(B_max=B_max)
    V_star = oracle.compute_optimal(pat_r, total_time=duration)

    def compute_cost(patients) -> float:
        total = 0.0
        for p in patients:
            if getattr(p, "diverted", False):
                total += float(getattr(p, "divert_cost", 4.0))
                continue
            w = p.wait_time if p.service_start is not None else duration
            total += ACUITY_WEIGHTS[p.acuity] * w
        return total

    cost_r = compute_cost(pat_r)
    cost_a = compute_cost(pat_a)

    trigger = adaptive.trigger_times[0] if adaptive.trigger_times else None
    detect_delay = (
        float(trigger - surge_start)
        if trigger is not None and surge_start is not None and trigger >= surge_start
        else float("nan")
    )

    return {
        "robust_cost": cost_r,
        "adaptive_cost": cost_a,
        "V_star": V_star,
        "robust_regret": cost_r - V_star,
        "adaptive_regret": cost_a - V_star,
        "n_patients": len(pat_r),
        "n_diverted": sum(1 for p in pat_a if getattr(p, "diverted", False)),
        "detect_delay": detect_delay,
    }


def main():
    parser = argparse.ArgumentParser(description="MIMIC validation experiment")
    parser.add_argument("--synthetic", action="store_true",
                        help="Use synthetic data instead of MIMIC")
    parser.add_argument("--reps", type=int, default=N_REPS,
                        help="Number of replications")
    parser.add_argument("--duration", type=float, default=DURATION,
                        help="Simulation duration (hours)")
    parser.add_argument("--surge-start", type=int, default=24,
                        help="Surge onset hour; pass a negative value for no surge")
    parser.add_argument("--surge-mult", type=float, default=3.0,
                        help="Surge rate multiplier")
    args = parser.parse_args()
    surge_start = None if args.surge_start < 0 else args.surge_start

    # Get MIMIC-calibrated parameters
    if args.synthetic:
        from src.mimic_calibrator import calibrate_from_mimic
        params = calibrate_from_mimic(use_synthetic=True, synthetic_seed=42)
    else:
        params = get_mimic_calibrated_params()

    lambda_base = params["lambda_base"]
    amplitude = params["amplitude"]
    phase = params["phase"]

    print("=== MIMIC Validation Experiment ===")
    print(f"Source: {params['source']}")
    print(f"λ_base = {lambda_base:.2f}, amplitude = {amplitude:.2f}, phase = {phase:.2f}")
    print(f"Acuity mix: {params['acuity_mix']}")
    print(f"Replications: {args.reps}, Duration: {args.duration}h")
    print()

    robust_regrets = []
    adaptive_regrets = []
    n_diverted = []
    detect_delays = []

    for rep in range(args.reps):
        seed = 42 + rep
        result = run_single_rep(
            seed=seed,
            lambda_base=lambda_base,
            amplitude=amplitude,
            phase=phase,
            duration=args.duration,
            acuity_mix=params.get("acuity_mix"),
            surge_start=args.surge_start,
            surge_mult=args.surge_mult,
        )
        robust_regrets.append(result["robust_regret"])
        adaptive_regrets.append(result["adaptive_regret"])
        n_diverted.append(result["n_diverted"])
        detect_delays.append(result["detect_delay"])
        print(f"  Rep {rep+1:2d}/{args.reps}: robust={result['robust_regret']:.0f} "
              f"adaptive={result['adaptive_regret']:.0f} V*={result['V_star']:.0f} "
              f"diverted={result['n_diverted']} delay={result['detect_delay']}")

    rr = np.array(robust_regrets)
    ar = np.array(adaptive_regrets)

    def mean_ci(arr):
        m = float(np.mean(arr))
        se = float(np.std(arr, ddof=1)) / np.sqrt(len(arr))
        return m, 1.96 * se

    rm, rci = mean_ci(rr)
    am, aci = mean_ci(ar)

    print()
    print("=== Results ===")
    print(f"{'Metric':<25} {'Robust':<15} {'Adaptive':<15}")
    print("-" * 55)
    print(f"{'Mean Regret':<25} {rm:<15.0f} {am:<15.0f}")
    print(f"{'95% CI':<25} ±{rci:<13.0f} ±{aci:<13.0f}")
    improvement = rm - am
    pct = (improvement / rm * 100) if rm != 0 else 0
    print(f"{'Improvement':<25} {improvement:<15.0f} ({pct:.1f}%)")

    from scipy import stats as _st
    if len(robust_regrets) > 1 and np.std(rr - ar) > 0:
        tstat, pval = _st.ttest_rel(rr, ar)
        try:
            _, wval = _st.wilcoxon(rr, ar)
        except ValueError:
            wval = float("nan")
        print(f"{'Paired t':<25} {tstat:<15.2f} p={pval:.3e}")
        print(f"{'Wilcoxon p':<25} {wval:.3e}")
    dd = np.array([d for d in detect_delays if not np.isnan(d)])
    if len(dd):
        print(f"{'Mean detect delay (h)':<25} {np.mean(dd):.2f}")
    print(f"{'Mean diverted':<25} {np.mean(n_diverted):.1f}")

    # Save CSV
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = RESULTS_DIR / f"mimic_validation_{args.reps}rep.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["rep", "robust_regret", "adaptive_regret",
                         "n_diverted", "detect_delay", "source"])
        for rep in range(args.reps):
            writer.writerow([rep, robust_regrets[rep], adaptive_regrets[rep],
                             n_diverted[rep], detect_delays[rep], params["source"]])
        writer.writerow([])
        writer.writerow(["robust_mean", rm])
        writer.writerow(["robust_ci95", rci])
        writer.writerow(["adaptive_mean", am])
        writer.writerow(["adaptive_ci95", aci])
        writer.writerow(["improvement", improvement])
        writer.writerow(["improvement_pct", pct])
        writer.writerow(["mean_diverted", float(np.mean(n_diverted))])
        if len(dd):
            writer.writerow(["mean_detect_delay", float(np.mean(dd))])

    print(f"\nResults saved to {csv_path}")
    write_manifest(
        csv_path,
        params={
            "synthetic": args.synthetic,
            "reps": args.reps,
            "duration": args.duration,
            "B_max": B_MAX,
            "seed_base": 42,
            "source": params["source"],
            "lambda_base": lambda_base,
            "amplitude": amplitude,
            "phase": phase,
        },
        seeds=[42 + rep for rep in range(args.reps)],
    )


if __name__ == "__main__":
    main()
