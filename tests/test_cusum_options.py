"""Tests for AdaptivePolicy deseasonalize + weighted-CUSUM options.

Defaults must preserve legacy behavior; the flags only change the
pre-processing of observations before the CUSUM update.
"""

import numpy as np

from src.environment import EDEnvironment
from src.policies import AdaptivePolicy
from src.patient import ACUITY_WEIGHTS, Acuity


def test_defaults_preserve_behavior():
    p = AdaptivePolicy(lambda_adv=10.0, B_max=20)
    assert p.deseasonalize is False
    assert p.weighted_cusum is False
    # Legacy call signature still works.
    p.update([12.0, 9.0], current_time=3.0)
    assert len(p.arrival_history) == 2


def test_seasonal_factor_matches_environment():
    env = EDEnvironment(B_max=10, lambda_base=10.0, seed=0)
    p = AdaptivePolicy(lambda_adv=10.0, B_max=20, deseasonalize=True)
    for t in [0.0, 6.0, 12.0, 18.0]:
        assert abs(p.seasonal_factor(t) - env.lambda_t(t) / 10.0) < 1e-9


def test_deseasonalize_reduces_false_alarms_on_baseline():
    # Diurnal baseline stream, no surge: every trigger is a false alarm.
    # At h=3.0 the raw CUSUM is fooled by diurnal peaks; de-seasonalized
    # counts (as the theory assumes) should trigger no more often.
    raw_total, des_total = 0, 0
    for seed in range(6):
        rng = np.random.default_rng(seed)
        counts = [
            float(rng.poisson(
                10.0 * (1 + 0.3 * np.sin(2 * np.pi * t / 24 + np.pi / 2))))
            for t in range(168)
        ]
        raw = AdaptivePolicy(lambda_adv=10.0, B_max=20, threshold=3.0)
        des = AdaptivePolicy(
            lambda_adv=10.0, B_max=20, threshold=3.0, deseasonalize=True
        )
        for t, c in enumerate(counts):
            raw.update([c], current_time=float(t))
            des.update([c], current_time=float(t))
        raw_total += len(raw.trigger_times)
        des_total += len(des.trigger_times)
    assert raw_total >= 1  # diurnal peaks fool the raw CUSUM
    assert des_total <= raw_total


def test_weighted_cusum_detects_composition_shift_faster():
    w_bar = 0.1 * 100 + 0.3 * 10 + 0.6 * 1  # 13.6, null-mix expected weight
    n_pre, n_post, count = 50, 50, 10.0
    raw = AdaptivePolicy(lambda_adv=10.0, B_max=20, threshold=5.0)
    wtd = AdaptivePolicy(
        lambda_adv=10.0, B_max=20, threshold=5.0,
        weighted_cusum=True, weight_baseline=w_bar,
    )
    for t in range(n_pre + n_post):
        w = w_bar if t < n_pre else float(ACUITY_WEIGHTS[Acuity.CRITICAL])
        raw.update([count], current_time=float(t))
        wtd.update([count], current_time=float(t), arrival_weights=[w])
    assert len(wtd.trigger_times) >= 1  # composition shift detected
    raw_first = raw.trigger_times[0] if raw.trigger_times else float("inf")
    assert wtd.trigger_times[0] < raw_first


def test_weighted_without_weights_falls_back_to_raw():
    p = AdaptivePolicy(lambda_adv=10.0, B_max=20, weighted_cusum=True)
    p.update([10.0, 10.0])  # no arrival_weights -> raw counts used
    assert p.arrival_history == [10.0, 10.0]
