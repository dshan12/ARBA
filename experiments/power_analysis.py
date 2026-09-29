"""Power analysis for paired policy comparisons.

Given observed effect sizes and variances from results/stress_*.csv files
(paired robust vs adaptive regrets per rep), compute the number of reps
needed for 80% power at alpha=0.05 (two-sided paired t-test).

Sample-size equation (iterative, exact t quantiles):
    n = ((t_{1-a/2, n-1} + t_{1-b, n-1}) * s_d / d_bar)^2
starting from the normal approximation and iterating to convergence.

Usage:
    python -m experiments.power_analysis --report
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
ALPHA = 0.05
POWER = 0.80


def required_n_paired_t(
    mean_diff: float, sd_diff: float, alpha: float = ALPHA, power: float = POWER
) -> int:
    """Reps needed for a paired t-test to detect mean_diff with given power."""
    if sd_diff <= 0 or mean_diff == 0:
        raise ValueError("need positive sd_diff and nonzero mean_diff")
    # Normal-approximation starting point.
    z = stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)
    n = max(2, math.ceil((z * sd_diff / abs(mean_diff)) ** 2))
    # Iterate with exact t quantiles until the fixed point stabilizes.
    for _ in range(100):
        t = stats.t.ppf(1 - alpha / 2, n - 1) + stats.t.ppf(power, n - 1)
        n_new = max(2, math.ceil((t * sd_diff / abs(mean_diff)) ** 2))
        if n_new == n:
            break
        n = n_new
    return n


def load_paired_diffs(csv_path: Path) -> pd.Series:
    df = pd.read_csv(csv_path)
    # Footer summary rows have non-numeric rep; keep only data rows.
    df = df[pd.to_numeric(df["rep"], errors="coerce").notna()]
    return df["robust_regret"].astype(float) - df["adaptive_regret"].astype(float)


def analyze(csv_path: Path) -> dict:
    diffs = load_paired_diffs(csv_path).to_numpy()
    n_obs = len(diffs)
    d_bar = float(diffs.mean())
    s_d = float(diffs.std(ddof=1)) if n_obs > 1 else float("nan")
    degenerate = not (s_d > 0 and d_bar != 0)
    n_req = None if degenerate else required_n_paired_t(d_bar, s_d)
    # Achieved power at current n (noncentral t).
    if not degenerate and n_obs > 1:
        ncp = d_bar / (s_d / math.sqrt(n_obs))
        tcrit = stats.t.ppf(1 - ALPHA / 2, n_obs - 1)
        # nan_to_num: far-tail nct.cdf underflows to nan; that tail is ~0.
        upper = float(np.nan_to_num(stats.nct.sf(tcrit, n_obs - 1, ncp)))
        lower = float(np.nan_to_num(stats.nct.cdf(-tcrit, n_obs - 1, ncp)))
        achieved = upper + lower
    else:
        achieved = float("nan")
    return {
        "scenario": csv_path.stem.replace("stress_", ""),
        "n_obs": n_obs,
        "mean_diff": d_bar,
        "sd_diff": s_d,
        "cohens_dz": d_bar / s_d if s_d > 0 else float("nan"),
        "required_n": n_req,
        "achieved_power": achieved,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Paired-t power analysis")
    parser.add_argument(
        "--results-dir", type=Path, default=RESULTS_DIR,
        help="Directory containing stress_*.csv files",
    )
    parser.add_argument(
        "--report", action="store_true",
        help="Print required-n table per scenario",
    )
    args = parser.parse_args()

    csvs = sorted(args.results_dir.glob("stress_*.csv"))
    if not csvs:
        raise SystemExit(f"No stress_*.csv files in {args.results_dir}")
    rows = [analyze(p) for p in csvs]

    if args.report:
        print(f"Paired t-test power analysis (alpha={ALPHA}, target power={POWER})")
        print(f"{'scenario':<20}{'n_obs':>7}{'mean_diff':>12}{'sd_diff':>12}"
              f"{'dz':>8}{'req_n':>7}{'power_now':>10}")
        for r in rows:
            req = str(r["required_n"]) if r["required_n"] is not None else "n/a*"
            print(f"{r['scenario']:<20}{r['n_obs']:>7d}{r['mean_diff']:>12.1f}"
                  f"{r['sd_diff']:>12.1f}{r['cohens_dz']:>8.2f}"
                  f"{req:>7}{r['achieved_power']:>10.2f}")
        if any(r["required_n"] is None for r in rows):
            print("(* n/a: degenerate input — zero variance or zero mean diff, "
                  "no effect to power.)")
    else:
        for r in rows:
            print(f"{r['scenario']}: required_n={r['required_n']} "
                  f"(observed n={r['n_obs']})")


if __name__ == "__main__":
    main()
