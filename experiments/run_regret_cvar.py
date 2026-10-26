"""Tail risk of the adaptive policy's regret saving.

Sun et al. (2023) judge schedules on CVaR rather than the mean, because a policy
that wins on average can still lose badly in a minority of runs. This script
applies that lens to the existing ARBA comparison without touching the model: it
reads the paired per-replication regrets already produced by
``experiments/run_stress_tests.py`` and reports the mean and the lower-tail CVaR
of the saving (robust regret minus adaptive regret).

No simulation is run here, and no policy is changed. If the input file is
missing, run the stress tests first.

Output: results/regret_cvar.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.manifest import write_manifest
from src.risk import lower_tail_cvar

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
INPUT = RESULTS_DIR / "multi_rep_summary.csv"
LEVELS = (0.8, 0.9)


def paired_gains(runs: pd.DataFrame) -> pd.DataFrame:
    """One row per (scenario, replication) with both regrets and their gap."""
    paired = runs.pivot_table(
        index=["scenario", "rep"], columns="policy", values="regret"
    ).reset_index()
    missing = {"robust", "adaptive"} - set(paired.columns)
    if missing:
        raise ValueError(f"input is missing policies: {sorted(missing)}")
    paired["gain"] = paired["robust"] - paired["adaptive"]
    return paired


def summarise(paired: pd.DataFrame, levels: tuple[float, ...] = LEVELS) -> pd.DataFrame:
    """Mean and lower-tail saving per scenario, with relative sizes."""
    rows = []
    for scenario, group in paired.groupby("scenario"):
        gains = group["gain"].to_numpy()
        mean_robust = float(group["robust"].mean())
        row = {
            "scenario": scenario,
            "n_reps": int(len(group)),
            "mean_regret_robust": mean_robust,
            "mean_regret_adaptive": float(group["adaptive"].mean()),
            "mean_gain": float(gains.mean()),
            "min_gain": float(gains.min()),
            "share_positive": float(np.mean(gains > 0)),
        }
        for level in levels:
            tag = f"{int(round(level * 100))}"
            tail = lower_tail_cvar(gains, level=level)
            row[f"cvar{tag}_gain"] = tail
            row[f"cvar{tag}_gain_pct"] = 100.0 * tail / mean_robust if mean_robust else np.nan
        row["mean_gain_pct"] = (
            100.0 * row["mean_gain"] / mean_robust if mean_robust else np.nan
        )
        rows.append(row)
    return pd.DataFrame(rows)


def main(input_path: Path = INPUT, out_path: Path | None = None) -> pd.DataFrame:
    if not input_path.exists():
        raise SystemExit(
            f"{input_path} not found. Run `python -m experiments.run_stress_tests` first."
        )

    runs = pd.read_csv(input_path)
    summary = summarise(paired_gains(runs))

    out_path = out_path or RESULTS_DIR / "regret_cvar.csv"
    summary.to_csv(out_path, index=False)
    write_manifest(
        out_path,
        {
            "input": input_path.name,
            "levels": list(LEVELS),
            "n_reps": int(summary["n_reps"].max()),
        },
    )
    print(summary.round(3).to_string(index=False))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=INPUT)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    main(input_path=args.input, out_path=args.out)
