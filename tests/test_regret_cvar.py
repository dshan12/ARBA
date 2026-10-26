"""Tests for the regret-CVaR summary (no simulation)."""

import pandas as pd

from experiments.run_regret_cvar import paired_gains, summarise


def _runs(rows):
    return pd.DataFrame(
        rows, columns=["scenario", "policy", "rep", "regret"]
    )


def test_paired_gains_uses_robust_minus_adaptive():
    runs = _runs(
        [
            ["flash", "robust", 0, 100.0],
            ["flash", "adaptive", 0, 60.0],
            ["flash", "robust", 1, 90.0],
            ["flash", "adaptive", 1, 70.0],
        ]
    )
    paired = paired_gains(runs)
    assert paired["gain"].tolist() == [40.0, 20.0]


def test_summary_reports_mean_and_lower_tail():
    runs = _runs(
        [
            ["flash", "robust", 0, 100.0],
            ["flash", "adaptive", 0, 60.0],
            ["flash", "robust", 1, 100.0],
            ["flash", "adaptive", 1, 80.0],
            ["flash", "robust", 2, 100.0],
            ["flash", "adaptive", 2, 0.0],  # adaptive does much worse here
            ["flash", "robust", 3, 100.0],
            ["flash", "adaptive", 3, 90.0],
        ]
    )
    row = summarise(paired_gains(runs), levels=(0.5,)).iloc[0]
    assert row["mean_gain"] == 42.5
    assert row["cvar50_gain"] == 15.0  # mean of the two worst savings
    assert row["min_gain"] == 10.0
    assert row["share_positive"] == 1.0


def test_summary_handles_zero_gain_by_avoiding_division():
    runs = _runs(
        [
            ["baseline", "robust", 0, 50.0],
            ["baseline", "adaptive", 0, 50.0],
        ]
    )
    row = summarise(paired_gains(runs)).iloc[0]
    assert row["mean_gain"] == 0.0
    assert row["mean_gain_pct"] == 0.0
