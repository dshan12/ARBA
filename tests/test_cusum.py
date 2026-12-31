import numpy as np
import pytest

from src.cusum import CUSUMMinus, CUSUMModule, TwoSidedCUSUM
from src.theory import (
    _overshoot_best,
    _overshoot_bound,
    _overshoot_tight,
    _poisson_kl,
    bound_adaptive_gain,
    bound_adaptive_regret,
    bound_total_vs_oracle,
    expected_cost_bound,
    poisson_cusum_delay_bound,
    worst_cost_bound,
)

rng = np.random.default_rng(42)


def test_matched_poisson_delay_bound_uses_crossing_overshoot():
    log_ratio = np.log(3)
    assert poisson_cusum_delay_bound(5, 10, 30) == pytest.approx(
        (5 + 31 * log_ratio) / (30 * log_ratio - 20)
    )
    with pytest.raises(ValueError):
        poisson_cusum_delay_bound(5, 10, 10)


def test_cusum_no_drift():
    cusum = CUSUMModule(lambda_0=10.0, lambda_1=11.0, threshold=20.0)
    for _ in range(50):
        x = rng.poisson(10.0)
        cusum.update(x)
    assert not cusum.is_triggered()


def test_cusum_drift_detected():
    cusum = CUSUMModule(lambda_0=10.0, lambda_1=15.0, threshold=5.0)
    for _ in range(30):
        x = rng.poisson(15.0)
        cusum.update(x)
    assert cusum.is_triggered()


def test_cusum_reset():
    cusum = CUSUMModule(lambda_0=10.0, lambda_1=11.0, threshold=5.0)
    for _ in range(30):
        cusum.update(rng.poisson(15.0))
    assert cusum.S_t > 0
    cusum.reset(lambda_0=15.0)
    assert cusum.S_t == 0.0
    assert cusum.lambda_0 == 15.0


def test_cusum_lambda_1():
    cusum = CUSUMModule(lambda_0=10.0, lambda_1=12.0, threshold=5.0)
    expected_k = (12.0 - 10.0) / np.log(12.0 / 10.0)
    assert abs(cusum.k - expected_k) < 1e-10
    assert cusum.lambda_1 == 12.0


def test_cusum_calibrate_threshold():
    cusum = CUSUMModule(lambda_0=10.0, lambda_1=12.0, threshold=5.0)
    h = cusum.calibrate_threshold(arl_target=100.0, n_sim=2000, seed=42)
    assert 1.0 <= h <= 50.0
    assert cusum.threshold == h


def test_cusum_reset_preserves_gap():
    cusum = CUSUMModule(lambda_0=10.0, lambda_1=11.0, threshold=5.0)
    cusum.reset(lambda_0=15.0)
    assert cusum.S_t == 0.0
    assert cusum.lambda_0 == 15.0
    assert cusum.lambda_1 == 16.0
    assert cusum.lambda_1 > cusum.lambda_0
    assert cusum.k > 0


def test_cusum_reset_with_delta():
    cusum = CUSUMModule(lambda_0=10.0, lambda_1=11.0, threshold=5.0)
    cusum.reset(lambda_0=20.0, delta=0.5)
    assert cusum.lambda_0 == 20.0
    assert cusum.lambda_1 == 21.0
    assert cusum.k > 0


def test_cusum_reset_rejects_degenerate():
    import pytest

    cusum = CUSUMModule(lambda_0=10.0, lambda_1=11.0, threshold=5.0)
    with pytest.raises(ValueError):
        cusum.reset(lambda_0=11.0, lambda_1=11.0)
    with pytest.raises(ValueError):
        cusum.reset(lambda_0=-1.0)
    with pytest.raises(ValueError):
        cusum.reset(lambda_0=10.0, delta=0.0)


# --- Theory tightening (Task 2): overshoot, C_bar, Theorems 3a/3b ---

def test_overshoot_tight_closed_form():
    """Closed form (c^2*l1 + D^2)/D matches a brute-force truncated sum."""
    from scipy.stats import poisson

    for l0, l1 in [(10.0, 12.0), (10.0, 30.0)]:
        r = l1 / l0
        c = np.log(r)
        d = l1 - l0
        xs = np.arange(0, 400)
        pmf = poisson.pmf(xs, l1)
        y = c * xs - d
        m = y > 0
        ratio = float(np.sum(y[m] ** 2 * pmf[m]) / _poisson_kl(l1, l0))
        closed = _overshoot_tight(l0, l1)
        # E[Y_+^2] <= E[Y^2]: closed form (which bounds Y_+^2 by Y^2) is
        # an upper bound on the exact truncated ratio.
        assert closed >= ratio * (1 - 1e-9)
        # ... and not vacuous: within 2x of the exact ratio.
        assert closed <= 2.0 * ratio


def test_overshoot_tight_vs_monte_carlo():
    """True simulated overshoot <= tight bound <= crude bound (10->30)."""
    seed_rng = np.random.default_rng(7)
    l0, l1, h = 10.0, 30.0, 5.0
    c = np.log(l1 / l0)
    d = l1 - l0
    overs = []
    for _ in range(20_000):
        s = 0.0
        while True:
            x = seed_rng.poisson(l1)
            s = max(0.0, s + c * x - d)
            if s >= h:
                overs.append(s - h)
                break
    mc = float(np.mean(overs))
    tight = _overshoot_tight(l0, l1)
    crude = _overshoot_bound(l0, l1)
    assert mc >= 0.0
    assert mc <= tight, f"bound violated: mc={mc}, tight={tight}"
    assert tight <= crude, f"not tighter: tight={tight}, crude={crude}"


def test_overshoot_best_is_min():
    for l0, l1 in [(10.0, 12.0), (10.0, 30.0)]:
        assert _overshoot_best(l0, l1) == min(
            _overshoot_bound(l0, l1), _overshoot_tight(l0, l1))


def test_expected_cost_bound():
    assert worst_cost_bound(20) == 2000.0
    assert expected_cost_bound(20) == 20 * 13.6
    assert expected_cost_bound(20) < worst_cost_bound(20)
    # Expected-cost regret bound is ~7.4x tighter with identical asymptotics.
    b_worst = bound_adaptive_regret(T=48, delta_min=2.0, B_max=20,
                                    lambda_0=10.0)
    b_exp = bound_adaptive_regret(T=48, delta_min=2.0, B_max=20,
                                  lambda_0=10.0, cost="expected")
    assert b_exp < b_worst
    assert abs(b_worst / b_exp - 100.0 / 13.6) < 0.15


def test_theorem_3a_3b_split():
    g = bound_adaptive_gain(T=48, delta_min=2.0, B_max=20, lambda_0=10.0)
    assert 0.0 < g["rho"] < 1.0
    assert abs(g["rho"] - 0.12 / 0.2) < 1e-12
    assert g["slope_win"] > 0.0
    assert np.isfinite(g["overhead"])
    t = bound_total_vs_oracle(T=48, delta_min=2.0, B_max=20, lambda_0=10.0)
    assert np.isfinite(t["total"])
    assert t["total"] > g["overhead"]  # total adds pre + linear tail
    # Linear tail grows with horizon while overhead is O(log T).
    t2 = bound_total_vs_oracle(T=480, delta_min=2.0, B_max=20, lambda_0=10.0)
    assert t2["linear_tail"] > t["linear_tail"]


# --- Two-sided CUSUM (detection only, not wired into any policy) ---

def test_cusum_minus_detects_decrease():
    rng = np.random.default_rng(11)
    det = CUSUMMinus(lambda_0=30.0, lambda_dec=10.0, threshold=5.0)
    for _ in range(30):
        det.update(rng.poisson(10.0))
    assert det.is_triggered()


def test_cusum_minus_no_false_alarm_at_baseline():
    rng = np.random.default_rng(12)
    det = CUSUMMinus(lambda_0=30.0, lambda_dec=10.0, threshold=20.0)
    for _ in range(50):
        det.update(rng.poisson(30.0))
    assert not det.is_triggered()


def test_cusum_minus_rejects_wrong_direction():
    try:
        CUSUMMinus(lambda_0=10.0, lambda_dec=12.0)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for lambda_dec >= lambda_0")


def test_two_sided_detects_up_and_down():
    rng = np.random.default_rng(13)
    det = TwoSidedCUSUM(lambda_0=10.0, lambda_up=30.0, lambda_dec=3.0,
                        threshold=5.0)
    for _ in range(30):
        det.update(rng.poisson(30.0))
    assert det.direction() == "up"
    det.reset()
    assert det.direction() is None
    for _ in range(60):
        det.update(rng.poisson(3.0))
    assert det.direction() == "down"
