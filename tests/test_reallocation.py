"""Tests for the flexible-capacity reallocation study.

Covers the allocation mathematics (Erlang loss, optimal split, feasibility),
the simulation accounting and determinism, the four policies, the demand
stream generator, and the theory propositions.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.reallocation.allocation import (
    apply_feasible_allocation,
    erlang_b,
    expected_lost,
    optimal_split,
    patient_alloc_weights,
)
from src.reallocation.model import FlexibleCapacityEnv, Stream, Unit, generate_stream
from src.reallocation.policies import (
    ChangeTriggeredAllocation,
    FixedAllocation,
    OracleAllocation,
    PeriodicAllocation,
)
from src.reallocation.scenarios import (
    COMPOSITION_MULT,
    VOLUME_MULT,
    GradualDrift,
    StableDemand,
    SuddenStep,
    TemporarySpike,
)
from src.reallocation.theory import (
    fixed_vs_change_triggered,
    misallocation_penalty,
    weighted_loss,
    when_adaptation_pays,
)

UNITS = [Unit("crit", 1.0, 3.0), Unit("gen", 1.0, 1.5)]
BASE = np.array([2.0, 8.0])
B = 20
T = 96.0
SWITCH = 5.0


# --------------------------------------------------------------------------- #
# Erlang loss and optimal split
# --------------------------------------------------------------------------- #
def test_erlang_b_edge_cases():
    assert erlang_b(0.0, 5) == 0.0
    assert erlang_b(5.0, 0) == 1.0
    assert 0.0 <= erlang_b(6.0, 10) <= 1.0


def test_erlang_b_known_value():
    # Erlang-B(1, 1) = 1/2 for an M/M/1/1 system.
    assert erlang_b(1.0, 1) == pytest.approx(0.5)
    # Blocking rises with load and falls with servers.
    assert erlang_b(12.0, 10) > erlang_b(6.0, 10)
    assert erlang_b(12.0, 12) < erlang_b(12.0, 10)


def test_expected_lost_matches_definition():
    load, servers = 8.0, 6
    assert expected_lost(load, servers) == pytest.approx(
        load * erlang_b(load, servers)
    )


def test_optimal_split_sums_to_B():
    x = optimal_split(np.array([6.0, 12.0]), B, np.array([1.0, 1.0]))
    assert x.sum() == B
    assert np.all(x >= 0)


@pytest.mark.parametrize("loads", [(6.0, 12.0), (12.0, 6.0), (18.0, 12.0)])
def test_optimal_split_matches_brute_force(loads):
    w = np.array([1.0, 1.0])
    loads_arr = np.array(loads)
    greedy = optimal_split(loads_arr, B, w)
    greedy_obj = weighted_loss(loads_arr, greedy, w)
    best = min(
        weighted_loss(loads_arr, np.array([a, B - a]), w)
        for a in range(B + 1)
    )
    assert greedy_obj == pytest.approx(best, abs=1e-9)


def test_optimal_split_favours_higher_load():
    # With equal weights, the heavier-loaded unit gets at least as many beds.
    x = optimal_split(np.array([4.0, 14.0]), B, np.array([1.0, 1.0]))
    assert x[1] >= x[0]


def test_optimal_split_favours_higher_weight():
    loads = np.array([6.0, 12.0])
    x_equal = optimal_split(loads, B, np.array([1.0, 1.0]))
    x_weighted = optimal_split(loads, B, np.array([50.0, 1.0]))
    assert x_weighted[0] > x_equal[0]


def test_optimal_split_rejects_bad_input():
    with pytest.raises(ValueError):
        optimal_split(np.array([1.0, -1.0]), B)
    with pytest.raises(ValueError):
        optimal_split(np.array([1.0, 1.0]), B, np.array([1.0]))
    with pytest.raises(ValueError):
        optimal_split(np.array([1.0, 1.0]), B, np.array([0.0, 1.0]))


# --------------------------------------------------------------------------- #
# Feasibility (no eviction, capacity)
# --------------------------------------------------------------------------- #
def test_apply_feasible_respects_occupancy():
    occ = np.array([5, 10])
    target = np.array([2, 18])  # wants to strip unit 0 below occupancy
    x = apply_feasible_allocation(target, occ, B)
    assert x[0] >= occ[0]  # cannot evict
    assert x.sum() <= B


def test_apply_feasible_reaches_target_when_slack():
    occ = np.array([3, 2])
    target = np.array([12, 8])
    x = apply_feasible_allocation(target, occ, B)
    assert np.array_equal(x, target)


def test_apply_feasible_caps_at_capacity():
    occ = np.array([0, 0])
    target = np.array([30, 30])
    x = apply_feasible_allocation(target, occ, B)
    assert x.sum() <= B


# --------------------------------------------------------------------------- #
# Demand stream: exactness and determinism
# --------------------------------------------------------------------------- #
def test_stream_is_deterministic_for_a_seed():
    regime = SuddenStep(BASE, COMPOSITION_MULT, t0=24)
    a = generate_stream(regime, T, 7, UNITS)
    b = generate_stream(regime, T, 7, UNITS)
    assert a.arrivals == b.arrivals


def test_stream_rate_matches_nhpp():
    # Constant rate -> per-unit counts should be near the Poisson mean.
    regime = StableDemand(BASE)
    counts = np.zeros(2)
    n_seeds = 20
    for s in range(n_seeds):
        st = generate_stream(regime, T, 100 + s, UNITS)
        for (_t, k, _svc) in st.arrivals:
            counts[k] += 1
    # Average arrivals per unit over 20 reps.
    per_rep = counts / n_seeds
    expected = BASE * T
    assert np.allclose(per_rep, expected, rtol=0.1)


# --------------------------------------------------------------------------- #
# Simulation accounting and determinism
# --------------------------------------------------------------------------- #
def _env():
    return FlexibleCapacityEnv(UNITS, B, T, switching_cost=SWITCH)


def test_run_accounting_is_consistent():
    regime = SuddenStep(BASE, COMPOSITION_MULT, t0=24)
    st = generate_stream(regime, T, 1, UNITS)
    env = _env()
    m = env.run(FixedAllocation(UNITS, B, env.weights, env.mean_service, BASE),
                st, BASE)
    assert m.served_count + m.unmet_count == m.n_arrivals == len(st)
    assert 0.0 <= m.idle_bed_hours <= B * T
    assert m.switching_cost == 0.0  # fixed never moves


def test_run_is_deterministic():
    regime = GradualDrift(BASE, COMPOSITION_MULT, t0=12, dur=36)
    st = generate_stream(regime, T, 3, UNITS)
    env = _env()

    def make_policy():
        return PeriodicAllocation(UNITS, B, env.weights,
                                  env.mean_service, BASE, period=12)

    m1 = env.run(make_policy(), st, BASE)
    m2 = env.run(make_policy(), st, BASE)
    assert m1.to_dict() == m2.to_dict()


def test_pending_move_completes_and_no_move_is_charged_at_horizon():
    env = FlexibleCapacityEnv(UNITS, 1, 3)

    class OneRevision(FixedAllocation):
        def on_tick(self, t, counts, x, occ):
            if t == 1:
                return [0, 1]
            if t == 3:
                return [1, 0]
            return None

    policy = OneRevision(
        UNITS, 1, env.weights, env.mean_service, BASE, initial_split=[1, 0]
    )
    stream = Stream([(0.5, 0, 1.0), (2.0, 1, 0.25), (3.0, 0, 0.25)], horizon=3)
    result = env.run(policy, stream, BASE)
    assert result.n_arrivals == result.served_count == 2
    assert result.beds_moved == 1


# --------------------------------------------------------------------------- #
# Policies
# --------------------------------------------------------------------------- #
def test_fixed_policy_never_moves():
    regime = SuddenStep(BASE, COMPOSITION_MULT, t0=24)
    st = generate_stream(regime, T, 2, UNITS)
    env = _env()
    p = FixedAllocation(UNITS, B, env.weights, env.mean_service, BASE)
    m = env.run(p, st, BASE)
    assert m.n_moves == 0 and m.beds_moved == 0


def test_change_triggered_detects_composition_shift():
    regime = SuddenStep(BASE, COMPOSITION_MULT, t0=24)
    st = generate_stream(regime, T, 9000, UNITS)
    env = _env()
    p = ChangeTriggeredAllocation(UNITS, B, env.weights, env.mean_service,
                                  BASE, threshold=8.0, rel_shift=1.0)
    env.run(p, st, BASE)
    assert len(p.detections) >= 1
    assert min(p.detections) >= 24.0  # never before the true change


def test_change_triggered_quiet_under_stable():
    regime = StableDemand(BASE)
    env = _env()
    # Large threshold: no false alarms over this horizon.
    p = ChangeTriggeredAllocation(UNITS, B, env.weights, env.mean_service,
                                  BASE, threshold=8.0, rel_shift=1.0)
    m = env.run(p, generate_stream(regime, T, 9000, UNITS), BASE)
    assert m.n_moves == 0


def test_adaptation_beats_fixed_on_sustained_shift():
    regime = SuddenStep(BASE, COMPOSITION_MULT, t0=24)
    env = _env()
    stream = generate_stream(regime, T, 9000, UNITS)
    fixed = env.run(
        FixedAllocation(UNITS, B, env.weights, env.mean_service, BASE),
        stream, BASE)
    ct = env.run(
        ChangeTriggeredAllocation(UNITS, B, env.weights, env.mean_service,
                                  BASE, threshold=8.0, rel_shift=1.0),
        stream, BASE)
    assert ct.unmet_weighted < fixed.unmet_weighted


def test_adaptation_hurts_on_transient_spike():
    regime = TemporarySpike(BASE, COMPOSITION_MULT, t0=24, dur=12)
    env = _env()
    stream = generate_stream(regime, T, 9000, UNITS)
    fixed = env.run(
        FixedAllocation(UNITS, B, env.weights, env.mean_service, BASE),
        stream, BASE)
    ct = env.run(
        ChangeTriggeredAllocation(UNITS, B, env.weights, env.mean_service,
                                  BASE, threshold=8.0, rel_shift=1.0),
        stream, BASE)
    assert ct.switching_cost > 0.0  # it reacted
    assert ct.unmet_weighted >= fixed.unmet_weighted  # and it did not help


def test_oracle_quiet_on_stable_and_moves_on_shift():
    env = _env()
    stable = StableDemand(BASE)
    p = OracleAllocation(UNITS, B, env.weights, env.mean_service, BASE,
                         regime=stable)
    p.bind_horizon(T, SWITCH)
    m = env.run(p, generate_stream(stable, T, 1, UNITS), BASE)
    assert m.n_moves == 0

    shift = SuddenStep(BASE, COMPOSITION_MULT, t0=24)
    p2 = OracleAllocation(UNITS, B, env.weights, env.mean_service, BASE,
                          regime=shift)
    p2.bind_horizon(T, SWITCH)
    m2 = env.run(p2, generate_stream(shift, T, 1, UNITS), BASE)
    assert m2.n_moves >= 1
    assert m2.switching_cost > 0.0


def test_volume_surge_gain_smaller_than_composition():
    # Under a pure volume surge the system saturates and the *relative* value
    # of reallocation is much smaller than for a composition shift.
    env = _env()

    def oracle_gain_fraction(regime):
        stream = generate_stream(regime, T, 1, UNITS)
        fixed = env.run(
            FixedAllocation(UNITS, B, env.weights, env.mean_service, BASE),
            stream, BASE)
        ora = OracleAllocation(UNITS, B, env.weights, env.mean_service, BASE,
                               regime=regime)
        ora.bind_horizon(T, SWITCH)
        m = env.run(ora, stream, BASE)
        return (fixed.unmet_weighted - m.unmet_weighted) / fixed.unmet_weighted

    comp = SuddenStep(BASE, COMPOSITION_MULT, t0=24)
    vol = SuddenStep(BASE, VOLUME_MULT, t0=24, name="volume")
    assert oracle_gain_fraction(comp) > oracle_gain_fraction(vol)


def test_patient_objective_is_minimized():
    # The allocation objective must score blocked *patients*, not bed-hours:
    # w_k * (l_k / E[S_k]) * B_erlang(l_k, x_k).
    w = np.array([1.0, 1.0])
    s = np.array([3.0, 1.5])
    loads = np.array([6.0, 12.0])
    aw = patient_alloc_weights(w, s)
    x = optimal_split(loads, B, aw)

    def obj(z):
        return sum(
            w[k] * (loads[k] / s[k]) * erlang_b(loads[k], int(z[k]))
            for k in range(2)
        )

    best = min(obj(np.array([a, B - a])) for a in range(B + 1))
    assert obj(x) == pytest.approx(best, abs=1e-9)
    # Short-stay unit gets at least as many beds as under equal weights.
    assert x[1] >= optimal_split(loads, B, w)[1]


# --------------------------------------------------------------------------- #
# Theory
# --------------------------------------------------------------------------- #
def test_misallocation_penalty_zero_at_optimum():
    loads = np.array([12.0, 12.0])
    w = np.array([1.0, 1.0])
    x_star = optimal_split(loads, B, w)
    assert misallocation_penalty(loads, x_star, w) == pytest.approx(0.0)


def test_misallocation_penalty_positive_when_stale():
    loads = np.array([12.0, 12.0])
    w = np.array([1.0, 1.0])
    assert misallocation_penalty(loads, np.array([7, 13]), w) > 0.0


def test_fixed_vs_change_triggered_amortization():
    # Long shift, small switching cost -> adaptation pays.
    good = fixed_vs_change_triggered(
        penalty_per_hour=2.0, shift_end=48.0, tau_star=0.0, delay=4.0,
        switch_cost=5.0, beds_moved=2)
    assert good["pays"] is True
    # Short shift -> it does not.
    bad = fixed_vs_change_triggered(
        penalty_per_hour=2.0, shift_end=3.0, tau_star=0.0, delay=4.0,
        switch_cost=5.0, beds_moved=2)
    assert bad["pays"] is False
    assert bad["fixed_loss"] == bad["change_triggered_loss"] == 6.0
    assert bad["gain"] == 0.0


def test_when_adaptation_pays_reports_geometry():
    loads_stale = np.array([6.0, 12.0])
    loads_new = np.array([12.0, 6.0])
    verdict = when_adaptation_pays(
        loads_stale=loads_stale, loads_new=loads_new, B=B,
        weights=np.array([1.0, 1.0]), shift_duration=48.0,
        detection_delay=4.0, switch_cost=5.0)
    assert verdict["penalty_per_hour"] > 0.0
    assert verdict["beds_moved"] > 0
    assert verdict["pays"] is True
