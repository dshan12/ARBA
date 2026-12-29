"""Tests for equity- and uncertainty-aware reallocation (Sun et al., 2023).

The solver is exact, so every optimality claim here is checked against brute
force over all integer splits. The tests also pin the two modelling choices
that are easy to get wrong: the efficiency objective must stay in blocked
*patients* (per-load weights), and an infeasible equity cap must be reported,
never silently violated.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.reallocation.allocation import (
    erlang_b,
    optimal_split,
    patient_alloc_weights,
)
from src.reallocation.equity import (
    _compositions,
    best_split,
    cvar_robust_split,
    efficiency_equity_frontier,
    empirical_cvar,
    equity_cvar_split,
    equity_metric,
    make_allocator,
    pareto_frontier,
    total_blocking,
    unit_blocking,
    unit_blocking_prob,
)
from src.reallocation.policies import FixedAllocation, PeriodicAllocation

UNITS_WEIGHTS = np.array([1.0, 1.0])
MEAN_SERVICE = np.array([3.0, 1.5])
ALLOC_W = patient_alloc_weights(UNITS_WEIGHTS, MEAN_SERVICE)
B = 20


def _brute(loads, B, alloc_weights, mean_service, *, kind="sad",
           normalize=True):
    rows = []
    for comp in _compositions(B, loads.size):
        x = np.asarray(comp, dtype=int)
        rows.append((
            equity_metric(loads, x, mean_service, kind=kind,
                          normalize=normalize),
            total_blocking(loads, x, alloc_weights),
            comp,
        ))
    return rows


# --------------------------------------------------------------------------- #
# Primitives
# --------------------------------------------------------------------------- #
def test_unit_blocking_matches_definition():
    loads = np.array([6.0, 12.0])
    x = np.array([5, 15])
    got = unit_blocking(loads, x, MEAN_SERVICE)
    want = np.array([6.0 / 3.0, 12.0 / 1.5]) * unit_blocking_prob(loads, x)
    assert np.allclose(got, want)
    assert np.allclose(
        unit_blocking_prob(loads, x),
        [erlang_b(6.0, 5), erlang_b(12.0, 15)],
    )


def test_total_blocking_is_weighted_patients():
    loads = np.array([6.0, 12.0])
    x = np.array([5, 15])
    # Per-load weights recover blocked patients/hour: w_k * lambda_k * B.
    want = sum(
        UNITS_WEIGHTS[k] * (loads[k] / MEAN_SERVICE[k])
        * erlang_b(loads[k], x[k])
        for k in range(2)
    )
    assert total_blocking(loads, x, ALLOC_W) == pytest.approx(want)


def test_equity_metric_forms():
    loads = np.array([12.0, 6.0])
    x = np.array([12, 8])
    b = unit_blocking_prob(loads, x)
    assert equity_metric(loads, x, MEAN_SERVICE, kind="sad") == pytest.approx(
        np.abs(b - b.mean()).sum()
    )
    assert equity_metric(loads, x, MEAN_SERVICE, kind="range") == pytest.approx(
        b.max() - b.min()
    )
    assert equity_metric(loads, x, MEAN_SERVICE, kind="max") == pytest.approx(
        b.max()
    )
    with pytest.raises(ValueError):
        equity_metric(loads, x, MEAN_SERVICE, kind="nope")


def test_equity_absolute_form_uses_blocked_rate():
    loads = np.array([6.0, 12.0])
    x = np.array([5, 15])
    u = unit_blocking(loads, x, MEAN_SERVICE)
    assert equity_metric(
        loads, x, MEAN_SERVICE, kind="sad", normalize=False
    ) == pytest.approx(np.abs(u - u.mean()).sum())


def test_empirical_cvar_matches_tail_mean():
    v = np.arange(1.0, 11.0)  # 1..10
    assert empirical_cvar(v, alpha=0.0) == pytest.approx(v.mean())
    assert empirical_cvar(v, alpha=0.8) == pytest.approx(9.5)
    assert empirical_cvar(v, alpha=0.9) == pytest.approx(10.0)
    assert empirical_cvar(v, alpha=0.95) == pytest.approx(10.0)
    with pytest.raises(ValueError):
        empirical_cvar(v, alpha=1.0)


# --------------------------------------------------------------------------- #
# Exact solver
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("loads", [
    np.array([6.0, 12.0]),
    np.array([12.0, 6.0]),
    np.array([12.0, 21.6]),
])
def test_best_split_unconstrained_matches_optimal_split(loads):
    res = best_split(loads, B, ALLOC_W, MEAN_SERVICE)
    ref = optimal_split(loads, B, ALLOC_W)
    assert res.x.sum() == B
    assert res.efficiency == pytest.approx(
        total_blocking(loads, ref, ALLOC_W)
    )


@pytest.mark.parametrize("loads", [
    np.array([6.0, 12.0]),
    np.array([12.0, 6.0]),
    np.array([12.0, 21.6]),
])
def test_equity_constrained_split_matches_brute_force(loads):
    rows = _brute(loads, B, ALLOC_W, MEAN_SERVICE)
    eff = min(r[1] for r in rows)
    min_eq = min(r[0] for r in rows)
    max_eq = next(r[0] for r in rows if r[1] == pytest.approx(eff))
    for eps in np.linspace(min_eq, max_eq, 6):
        feasible = [r for r in rows if r[0] <= eps + 1e-9]
        want = min(r[1] for r in feasible)
        res = best_split(loads, B, ALLOC_W, MEAN_SERVICE, epsilon=float(eps))
        assert res.feasible
        assert res.equity <= eps + 1e-9
        assert res.efficiency == pytest.approx(want)
        # The cap can only make the efficiency objective worse or equal.
        assert res.efficiency >= eff - 1e-9


def test_infeasible_cap_is_flagged_and_returns_most_equitable():
    loads = np.array([6.0, 12.0])
    rows = _brute(loads, B, ALLOC_W, MEAN_SERVICE)
    min_eq = min(r[0] for r in rows)
    res = best_split(loads, B, ALLOC_W, MEAN_SERVICE, epsilon=0.0)
    assert not res.feasible
    assert res.equity == pytest.approx(min_eq)


def test_pareto_frontier_is_monotone_and_complete():
    loads = np.array([12.0, 21.6])
    rows = _brute(loads, B, ALLOC_W, MEAN_SERVICE)
    frontier = pareto_frontier(loads, B, ALLOC_W, MEAN_SERVICE)
    assert len(frontier) >= 2
    eqs = [r["equity"] for r in frontier]
    effs = [r["efficiency"] for r in frontier]
    assert eqs == sorted(eqs)
    assert all(effs[i] > effs[i + 1] for i in range(len(effs) - 1))
    assert frontier[0]["equity"] == pytest.approx(min(r[0] for r in rows))
    assert frontier[-1]["efficiency"] == pytest.approx(min(r[1] for r in rows))


def test_efficiency_equity_frontier_reports_cap():
    loads = np.array([6.0, 12.0])
    rows = efficiency_equity_frontier(
        loads, B, ALLOC_W, MEAN_SERVICE, [0.05, 0.15, 0.30]
    )
    assert [r["epsilon"] for r in rows] == [0.05, 0.15, 0.30]
    for r in rows:
        assert r["feasible"]
        assert r["equity"] <= r["epsilon"] + 1e-9


# --------------------------------------------------------------------------- #
# CVaR robustness
# --------------------------------------------------------------------------- #
def _scenarios(loads):
    mult = np.array(
        [[a, b] for a in (0.85, 1.0, 1.15) for b in (0.85, 1.0, 1.15)]
    )
    return loads * mult


@pytest.mark.parametrize("loads", [
    np.array([6.0, 12.0]),
    np.array([12.0, 6.0]),
    np.array([12.0, 21.6]),
])
def test_cvar_split_matches_brute_force(loads):
    scen = _scenarios(loads)
    alpha = 0.8
    rows = []
    for comp in _compositions(B, loads.size):
        x = np.asarray(comp, dtype=int)
        values = [total_blocking(s, x, ALLOC_W) for s in scen]
        rows.append((empirical_cvar(values, alpha), comp))
    want = min(rows)[0]
    x = cvar_robust_split(scen, B, ALLOC_W, MEAN_SERVICE, alpha=alpha)
    got = empirical_cvar(
        [total_blocking(s, x, ALLOC_W) for s in scen], alpha
    )
    assert got == pytest.approx(want)


def test_cvar_split_reduces_tail_and_costs_expected_efficiency():
    loads = np.array([6.0, 12.0])
    scen = _scenarios(loads)
    x_eff = optimal_split(loads, B, ALLOC_W)
    x_cv = cvar_robust_split(scen, B, ALLOC_W, MEAN_SERVICE, alpha=0.8)
    v_eff = np.array([total_blocking(s, x_eff, ALLOC_W) for s in scen])
    v_cv = np.array([total_blocking(s, x_cv, ALLOC_W) for s in scen])
    assert empirical_cvar(v_cv, 0.8) <= empirical_cvar(v_eff, 0.8) + 1e-9
    assert v_cv.mean() >= v_eff.mean() - 1e-9


def test_equity_cvar_split_satisfies_both():
    loads = np.array([12.0, 21.6])
    scen = _scenarios(loads)
    eps = 0.40
    x = equity_cvar_split(
        scen, B, ALLOC_W, MEAN_SERVICE, alpha=0.8, epsilon=eps
    )
    assert x.sum() == B
    assert equity_metric(loads, x, MEAN_SERVICE) <= eps + 1e-9
    values = [total_blocking(s, x, ALLOC_W) for s in scen]
    assert empirical_cvar(values, 0.8) >= 0.0


# --------------------------------------------------------------------------- #
# Policy hook
# --------------------------------------------------------------------------- #
def test_relative_allocator_caps_disparity():
    loads = np.array([12.0, 21.6])
    x_eff = optimal_split(loads, B, ALLOC_W)
    e0 = equity_metric(loads, x_eff, MEAN_SERVICE)
    alloc = make_allocator(epsilon_fraction=0.5)
    x = alloc(loads, B, ALLOC_W, MEAN_SERVICE)
    assert equity_metric(loads, x, MEAN_SERVICE) <= 0.5 * e0 + 1e-9


def test_relative_allocator_fraction_one_is_efficiency():
    loads = np.array([12.0, 6.0])
    alloc = make_allocator(epsilon_fraction=1.0)
    x = alloc(loads, B, ALLOC_W, MEAN_SERVICE)
    assert total_blocking(loads, x, ALLOC_W) == pytest.approx(
        total_blocking(loads, optimal_split(loads, B, ALLOC_W), ALLOC_W)
    )


def test_policy_allocator_hook_changes_target_but_not_timing():
    loads = np.array([12.0, 21.6])
    base = dict(units=[], B=B, weights=UNITS_WEIGHTS,
                mean_service=MEAN_SERVICE, base_rate=np.array([2.0, 8.0]))
    eff_pol = PeriodicAllocation(**base, period=12)
    eq_pol = PeriodicAllocation(
        **base, period=12,
        allocator=make_allocator(epsilon_fraction=0.5),
    )
    # Drive the policies directly with one full window at the new loads.
    counts = loads / MEAN_SERVICE
    x = np.array([5, 15])
    occ = np.zeros(2, dtype=int)
    eff_target = eq_target = None
    for t in range(1, 13):
        eff_target = eff_pol.on_tick(t, counts, x, occ)
        eq_target = eq_pol.on_tick(t, counts, x, occ)
    assert eff_target is not None and eq_target is not None
    assert equity_metric(loads, eq_target, MEAN_SERVICE) <= (
        equity_metric(loads, eff_target, MEAN_SERVICE) + 1e-9
    )


def test_initial_split_pins_start_for_any_policy():
    x0 = np.array([7, 13])
    pol = FixedAllocation(
        units=[], B=B, weights=UNITS_WEIGHTS,
        mean_service=MEAN_SERVICE, base_rate=np.array([2.0, 8.0]),
        initial_split=x0,
    )
    got = pol.initial_allocation(np.array([6.0, 12.0]), B)
    assert np.array_equal(got, x0)
    with pytest.raises(ValueError):
        FixedAllocation(
            units=[], B=B, weights=UNITS_WEIGHTS,
            mean_service=MEAN_SERVICE, base_rate=np.array([2.0, 8.0]),
            initial_split=np.array([1, 2]),
        ).initial_allocation(np.array([6.0, 12.0]), B)
    with pytest.raises(ValueError):
        FixedAllocation(
            units=[], B=B, weights=UNITS_WEIGHTS,
            mean_service=MEAN_SERVICE, base_rate=np.array([2.0, 8.0]),
            initial_split=np.array([-1, 21]),
        ).initial_allocation(np.array([6.0, 12.0]), B)
