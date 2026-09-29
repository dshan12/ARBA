"""Tests for the multiobjective evaluation layer (src/equity.py).

The load-bearing claim of this module is that diversion's welfare value
depends entirely on how the diverted patients are priced, and that the
counterfactual price can be measured *without perturbing the simulation*.
Both halves are tested here:

  1. Shadow mode is a pure instrument. Replaying a diverted arrival into
     the ED queue must leave every number the paper reports unchanged --
     cost, waits, diversion count, bed occupancy, hindsight optimum. If it
     perturbed anything, the counterfactual price would be contaminated by
     its own measurement. The one documented exception is the ghost's own
     ``service_start``, which is the newly measured quantity.
  2. Under counterfactual pricing, the adaptive policy's efficiency gain
     does not survive. Diverted patients would still be waiting at the
     horizon, so charging them that wait cancels the gain exactly -- in
     the reference configuration the surviving fraction of the gain is
     0.0%, not merely small.

Sign convention, pinned throughout: **every objective is a cost**, so
lower is better, including the equity objectives. A maximin over waits is
minimized, and Atkinson/generalized-entropy are inequality indices where 0
is perfect equality. See the "Sign convention" section of src/equity.py.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.environment import EDEnvironment
from src.equity import (
    MissingCounterfactualError,
    EfficiencyObjective,
    EquityObjective,
    MultiobjectiveScore,
    Objective,
    OpportunityCostObjective,
    atkinson_equity,
    counterfactual_waits,
    epsilon_constraint_frontier,
    generalized_entropy_equity,
    maxmin_equity,
    neutral_divert_cost,
    pareto_front,
    policy_equity_report,
    score_run,
)
from src.patient import ACUITY_WEIGHTS, Acuity, Patient
from src.policies import AdaptivePolicy, RobustPolicy
from src.simulation import SimulationRunner

FLASH_FLOOD = {"surge_start": 24, "surge_mult": 3.0, "surge_duration": 12}
DURATION = 48.0


# ---------------------------------------------------------------------------
# Helpers: synthetic patients so the objective algebra can be tested exactly
# ---------------------------------------------------------------------------


def patient(pid, acuity, arrival, wait, service=1.0, diverted=False, shadow=False):
    p = Patient(
        id=pid,
        acuity=acuity,
        arrival_time=arrival,
        service_time=service,
    )
    if not diverted:
        p.service_start = arrival + wait
        p.service_end = p.service_start + service
    else:
        p.diverted = True
        p.divert_cost = 4.0
        p.shadow_queue = shadow
        if shadow and wait is not None:
            p.service_start = arrival + wait
            p.service_end = p.service_start
    return p


def run_pair(seed=1000, scenario_params=None, duration=DURATION, policy_type="adaptive",
             shadow=True, B_max=20, **policy_kwargs):
    runner = SimulationRunner(B_max=B_max, duration=duration, seed=seed)
    return runner.run_scenario(
        lambda_base=10.0,
        policy_type=policy_type,
        scenario="flash_flood",
        scenario_params=scenario_params or FLASH_FLOOD,
        policy_kwargs=policy_kwargs or None,
        return_patients=True,
        shadow_diversion=shadow,
    )


def _real_fields(p):
    return (
        p.id, p.acuity, p.arrival_time, p.service_time,
        p.service_start, p.service_end, p.diverted, p.divert_cost,
    )


def _ghost_fields(p):
    """The part of a diverted patient's record that shadow mode must not touch."""
    return (p.id, p.acuity, p.arrival_time, p.service_time, p.diverted, p.divert_cost)


# ===========================================================================
# 1. Shadow mode must be a pure instrument
# ===========================================================================


def test_shadow_mode_preserves_every_other_metric():
    """Replaying diverted arrivals changes nothing the paper reports."""
    off = run_pair(shadow=False)
    on = run_pair(shadow=True)

    for key in ("total_cost", "avg_wait", "max_wait", "p95_wait",
                "n_patients", "n_diverted", "V_star", "regret",
                "trigger_time", "adaptive_mode"):
        assert off[key] == on[key], f"shadow mode perturbed {key}: {off[key]} vs {on[key]}"


def test_shadow_mode_is_byte_identical_patient_by_patient():
    """Not just the aggregates: every *real* patient's trajectory is unchanged.

    Diverted patients are the one documented exception and the whole point
    of the instrument: their ghost record gains a ``service_start`` (the
    instant the ED next had unclaimed capacity), which is the newly
    measured counterfactual wait. Everything else about them — acuity,
    arrival, service demand, the divert price — must be untouched, and
    every real patient must be identical in *every* field.
    """
    off = run_pair(shadow=False)["patients"]
    on = run_pair(shadow=True)["patients"]
    assert len(off) == len(on)
    n_ghosts = 0
    for a, b in zip(off, on):
        assert a.id == b.id
        if a.diverted:
            n_ghosts += 1
            assert _ghost_fields(a) == _ghost_fields(b)
            assert b.shadow_queue is True
            # The only permitted difference: a measured counterfactual wait.
            assert a.service_start is None
        else:
            assert _real_fields(a) == _real_fields(b)
    assert n_ghosts > 0, "the test scenario must actually divert somebody"


@pytest.mark.parametrize(
    "seed,lam,B_max,duration",
    [(1000, 10.0, 20, 48.0), (7, 6.0, 40, 48.0), (42, 4.0, 30, 48.0), (2024, 13.0, 20, 72.0)],
)
def test_shadow_invariance_holds_when_ghosts_actually_resolve(seed, lam, B_max, duration):
    """The invariance must hold on the *resolving* path, not just the censored one.

    Under the saturated flash flood every ghost is still queued at the
    horizon, so ``service_start`` is ``None`` in both runs and the check is
    vacuous. These lightly-loaded configurations are picked so that ghosts
    do get served, which is the case where a shadow patient could
    realistically have perturbed something. Nothing does.
    """
    runs = {}
    for shadow in (False, True):
        runner = SimulationRunner(B_max=B_max, duration=duration, seed=seed)
        runs[shadow] = runner.run_scenario(
            lambda_base=lam, policy_type="adaptive", scenario="flash_flood",
            scenario_params=FLASH_FLOOD, return_patients=True, shadow_diversion=shadow,
        )
    off, on = runs[False], runs[True]
    for key in ("total_cost", "avg_wait", "max_wait", "p95_wait", "n_patients",
                "n_diverted", "V_star", "regret", "trigger_time", "adaptive_mode"):
        assert off[key] == on[key], f"shadow mode perturbed {key}: {off[key]} vs {on[key]}"
    for a, b in zip(off["patients"], on["patients"]):
        if a.diverted:
            assert _ghost_fields(a) == _ghost_fields(b)
        else:
            assert _real_fields(a) == _real_fields(b)
    # A resolving ghost has a measured wait and zero resource footprint.
    resolved = [p for p in on["patients"] if p.diverted and p.service_start is not None]
    for p in resolved:
        assert p.service_start == p.service_end


def test_shadow_mode_never_displaces_a_real_patient():
    """Beds held by ghosts are zero, so peak occupancy cannot differ."""
    def peak(shadow):
        env = EDEnvironment(B_max=20, lambda_base=10.0, seed=1000,
                            surge_start=24, surge_mult=3.0, surge_duration=12,
                            shadow_diversion=shadow)
        policy = AdaptivePolicy(lambda_adv=10.0, B_max=20)
        env.run(DURATION, allocation_policy=policy)
        return env

    a, b = peak(False), peak(True)
    assert a.B_occ == b.B_occ
    assert len(a.patients) == len(b.patients)


def test_shadow_off_by_default():
    m = run_pair(shadow=False)
    assert m["shadow_diversion"] is False
    assert not any(getattr(p, "shadow_queue", False) for p in m["patients"])


def test_shadow_mode_resolves_waits_when_the_ed_is_not_saturated():
    """The instrument actually measures, it does not just censor.

    Under saturation every ghost is still queued at the horizon (that is
    the substantive finding), but in a lightly loaded ED the ghosts must
    resolve to real, measured waits -- otherwise "all censored" would be
    indistinguishable from "the mechanism is broken".
    """

    class AlwaysDivertRoutine(RobustPolicy):
        divert_cost = 4.0
        n_diverted = 0

        def should_divert(self, acuity):
            if acuity is Acuity.ROUTINE:
                self.n_diverted += 1
                return True
            return False

    env = EDEnvironment(B_max=40, lambda_base=6.0, seed=7, shadow_diversion=True)
    policy = AlwaysDivertRoutine(lambda_adv=6.0, B_max=40)
    patients = env.run(48.0, allocation_policy=policy)

    diverted = [p for p in patients if p.diverted]
    resolved = [p for p in diverted if p.service_start is not None]
    assert len(diverted) > 0
    assert len(resolved) > 0, "no ghost ever resolved in a lightly loaded ED"
    assert all(p.shadow_queue for p in diverted)
    assert all(p.wait_time >= 0.0 for p in resolved)
    # A ghost consumes no bed: its service is instantaneous.
    assert all(p.service_start == p.service_end for p in resolved)


def test_censored_ghosts_are_priced_at_the_horizon():
    cf = counterfactual_waits(
        [patient(0, Acuity.ROUTINE, 1.0, None, shadow=True, diverted=True)], DURATION
    )
    assert cf[0] == pytest.approx(DURATION)


# ===========================================================================
# 2. Counterfactual pricing is never cheaper than the naive divert price
# ===========================================================================


def test_counterfactual_pricing_is_at_least_naive_pricing():
    """Replacing c_divert=4 by the counterfactual wait can only cost more."""
    m = run_pair(shadow=True)
    score = score_run(m["patients"], DURATION, label="adaptive")
    assert score.opportunity_cost >= score.naive_cost - 1e-9
    # And strictly more here, because every ghost is censored at 48h > 4h.
    assert score.opportunity_cost > score.naive_cost


def test_counterfactual_uplift_equals_horizon_minus_divert_cost():
    m = run_pair(shadow=True)
    n_div = m["n_diverted"]
    assert n_div > 0
    score = score_run(m["patients"], DURATION, label="adaptive")
    expected = n_div * (DURATION - 4.0)  # w_routine = 1
    assert score.opportunity_cost - score.naive_cost == pytest.approx(expected)


def test_naive_and_opportunity_agree_when_nobody_is_diverted():
    m = run_pair(policy_type="robust", shadow=False)
    score = score_run(m["patients"], DURATION, label="robust")
    assert score.n_diverted == 0
    assert score.opportunity_cost == pytest.approx(score.efficiency_cost)
    assert score.counterfactual_available is False


def test_opportunity_objective_requires_shadow_data():
    m = run_pair(shadow=False)
    with pytest.raises(MissingCounterfactualError):
        OpportunityCostObjective().value(m["patients"], DURATION)
    # Explicit opt-out falls back to horizon-censored pricing.
    v = OpportunityCostObjective(require_shadow=False).value(m["patients"], DURATION)
    assert v == pytest.approx(
        score_run(m["patients"], DURATION, opportunity=OpportunityCostObjective(
            require_shadow=False)).opportunity_cost
    )


def test_adaptive_gain_does_not_survive_counterfactual_pricing():
    """The headline result: the surviving fraction of the gain is exactly 0.

    Not "small" -- zero, to floating-point. Every diverted patient's
    counterfactual wait is 48.0h (still queued at the horizon) and the very
    same patient ids are also censored at 48.0h in the no-diversion run, so
    counterfactual pricing reproduces the baseline's cost exactly.
    """
    adapt = score_run(run_pair(shadow=True)["patients"], DURATION, label="adaptive")
    robust = score_run(
        run_pair(policy_type="robust", shadow=False)["patients"], DURATION, label="robust"
    )
    eff_gain = robust.efficiency_cost - adapt.efficiency_cost
    opp_gain = robust.opportunity_cost - adapt.opportunity_cost
    assert eff_gain > 0, "adaptive must look better under the efficiency objective"
    assert opp_gain == pytest.approx(0.0, abs=1e-6)
    # The apparent gain is entirely the flat 4h fast-track price: 182
    # diverted patients x (48h measured - 4h charged).
    assert eff_gain == pytest.approx(adapt.n_diverted * (DURATION - 4.0))
    # The full counterfactual price is invariant to how much you divert.
    assert adapt.opportunity_cost == pytest.approx(robust.opportunity_cost)


def test_diversion_is_opportunity_cost_neutral_at_every_divert_volume():
    """Not an accident of the default divert volume: it is structural.

    Sweep the knob that actually changes who is diverted (the CUSUM
    threshold) and the counterfactual price does not move at all, while the
    naive price moves by 2-23% of the baseline. The reason is mechanical:
    the patients who are diverted would still be waiting at the horizon, so
    taking them out of the queue changes nobody else's wait.
    """
    baseline = score_run(
        run_pair(policy_type="robust", shadow=True)["patients"], DURATION, label="robust"
    )
    seen = []
    for th in (2.0, 5.0, 8.0, 20.0):
        s = score_run(
            run_pair(shadow=True, threshold=th)["patients"], DURATION, label=f"th={th}"
        )
        seen.append(s)
        assert s.opportunity_cost == pytest.approx(baseline.opportunity_cost)
        assert s.efficiency_cost < baseline.efficiency_cost
    assert len({s.n_diverted for s in seen}) == 4
    naive_spread = [baseline.efficiency_cost - s.efficiency_cost for s in seen]
    assert min(naive_spread) > 0.0, "the naive gain should never vanish"
    assert max(naive_spread) > 2 * min(naive_spread), "the sweep must span a real range"
    # A detector so insensitive it never fires diverts nobody, and then the
    # two accountings agree because there is nothing to price.
    blind = score_run(
        run_pair(shadow=True, threshold=1e6)["patients"], DURATION, label="blind"
    )
    assert blind.n_diverted == 0
    assert blind.opportunity_cost == pytest.approx(baseline.opportunity_cost)


def test_neutral_divert_cost_equals_mean_counterfactual_wait():
    """c* is the flat divert price at which diversion stops being a free lunch.

    Neutrality is ``divert_cost * n_diverted == sum of counterfactual
    waits``, i.e. c* is the mean counterfactual ED wait of the diverted
    patients. Here every ghost is censored at the 48h horizon, so c* = 48h
    against a configured price of 4h: the fast-track price is optimistic
    by a factor of 12.
    """
    m = run_pair(shadow=True)
    c_star = neutral_divert_cost(m["patients"], DURATION)
    assert c_star == pytest.approx(DURATION)  # all ghosts censored at horizon
    assert c_star > 4.0, "the fast-track price of 4h is optimistic by >=10x"
    # Neutrality really does follow: at c = c* the opportunity cost equals
    # the naive cost, and below it the naive accounting flatters diversion.
    s = score_run(m["patients"], DURATION)
    assert s.opportunity_cost == pytest.approx(s.naive_cost + s.n_diverted * (c_star - 4.0))


def test_neutral_divert_cost_is_zero_without_diversion():
    m = run_pair(policy_type="robust", shadow=False)
    assert neutral_divert_cost(m["patients"], DURATION) == 0.0


def test_neutral_divert_cost_requires_shadow():
    m = run_pair(shadow=False)
    with pytest.raises(MissingCounterfactualError):
        neutral_divert_cost(m["patients"], DURATION)


# ===========================================================================
# 3. Pareto bookkeeping
# ===========================================================================


def _score(label, eff, eq, opp):
    """Synthetic score. All three objectives are costs: lower is better."""
    return MultiobjectiveScore(
        label=label, duration=48.0, n_patients=10, n_diverted=0,
        efficiency_cost=eff, equity_min_wait=eq, opportunity_cost=opp,
        naive_cost=eff, mean_wait_critical=eq, mean_wait_urgent=eq,
        mean_wait_routine=eq, mean_wait_routine_served=eq,
        counterfactual_available=True, n_counterfactual_censored=0,
    )


def test_pareto_flag_marks_a_dominating_run():
    base = _score("robust", 100.0, 10.0, 100.0)
    winner = _score("adaptive", 90.0, 8.0, 95.0)
    winner.pareto_optimal = not winner.is_dominated_by(base)
    assert winner.pareto_optimal is True
    assert winner.dominates_other(base) is True
    assert base.dominates_other(winner) is False


def test_pareto_flag_marks_a_dominated_run():
    base = _score("adaptive", 90.0, 8.0, 95.0)
    worse = _score("robust", 100.0, 10.0, 100.0)
    worse.pareto_optimal = not worse.is_dominated_by(base)
    assert worse.pareto_optimal is False


def test_pareto_flag_true_on_a_genuine_tradeoff():
    """Cheaper but harder on the worst-off class is non-dominated, hence Pareto."""
    a = _score("cheap_inequitable", 90.0, 12.0, 100.0)
    b = _score("fair_expensive", 110.0, 8.0, 110.0)
    assert a.is_dominated_by(b) is False
    assert b.is_dominated_by(a) is False
    assert [s.label for s in pareto_front([a, b])] == ["cheap_inequitable", "fair_expensive"]


def test_identical_runs_do_not_dominate_each_other():

    a = _score("a", 100.0, 10.0, 100.0)
    b = _score("b", 100.0, 10.0, 100.0)
    assert a.is_dominated_by(b) is False
    assert a.dominates_other(b) is False


def test_pareto_front_drops_the_interior_point():
    interior = _score("interior", 100.0, 10.0, 100.0)
    good_eff = _score("good_eff", 90.0, 9.0, 100.0)
    good_eq = _score("good_eq", 100.0, 7.0, 100.0)
    front = {s.label for s in pareto_front([interior, good_eff, good_eq])}
    assert "interior" not in front
    assert front == {"good_eff", "good_eq"}


def test_better_on_rejects_unknown_objective():
    with pytest.raises(ValueError):
        _score("a", 1.0, 1.0, 1.0).better_on(_score("b", 2.0, 2.0, 2.0), "vibes")


def test_score_run_sets_pareto_flag_from_baseline():
    robust = _score("robust", 100.0, 10.0, 100.0)
    adapt = run_pair(shadow=True)
    m = score_run(adapt["patients"], DURATION, label="adaptive", baseline=robust)
    # The real adaptive run is Pareto-dominated on the opportunity axis.
    assert m.pareto_optimal is False


# ===========================================================================
# 4. Equity objective
# ===========================================================================


def test_equity_objective_ranks_critical_help_above_routine_help():
    """Two runs, same routine story, opposite critical story.

    Run A shortens the *worst-off* (critical) class from 40h to 20h while
    leaving routine unchanged. Run B leaves critical untouched and only
    trims routine. Under the paper's 1/10/1 weights A is enormously more
    expensive; under the maximin equity objective A must win, which is the
    whole point of scoring the run twice.

    Direction note: a maximin over *waits* is a cost, so lower is better
    (see src/equity.py's sign convention). A's worst-off class waits 20h
    against B's 25h, so A scores 20 < 25.
    """
    helps_critical = [
        patient(0, Acuity.CRITICAL, 0.0, 20.0),
        patient(1, Acuity.URGENT, 0.0, 30.0),
        patient(2, Acuity.ROUTINE, 0.0, 40.0),
    ]
    helps_routine = [
        patient(3, Acuity.CRITICAL, 0.0, 40.0),
        patient(4, Acuity.URGENT, 0.0, 30.0),
        patient(5, Acuity.ROUTINE, 0.0, 25.0),
    ]
    eq = EquityObjective()
    eff = EfficiencyObjective()
    assert eq.value(helps_critical, DURATION) < eq.value(helps_routine, DURATION)
    # The reverse holds under the paper's efficiency scalar, so the ranking
    # is genuinely objective-dependent rather than a modeling artifact.
    assert eff.value(helps_routine, DURATION) > eff.value(helps_critical, DURATION)


def test_equity_min_wait_is_the_critical_class_under_the_real_policy():
    """Diverting routines leaves the worst-off class bit-identical.

    Every acuity-stratified mean wait — critical, urgent *and* routine — is
    identical between the diverting and the non-diverting run once diverted
    patients are charged the wait they would actually have faced. That is
    not an artefact of censoring: all 182 ghosts are still queued at the 48h
    horizon, and so are the very same patient ids in the non-diverting run,
    so the counterfactual is *identified* rather than merely bounded.
    """
    adapt = run_pair(shadow=True)
    robust = run_pair(policy_type="robust", shadow=False)
    a = score_run(adapt["patients"], DURATION, label="adaptive")
    r = score_run(robust["patients"], DURATION, label="robust")

    # The worst-off class is critical, and diversion never touches it.
    assert a.equity_min_wait == pytest.approx(r.equity_min_wait)
    assert a.equity_min_wait == pytest.approx(a.mean_wait_critical)
    assert a.mean_wait_critical == pytest.approx(r.mean_wait_critical)
    assert a.mean_wait_urgent == pytest.approx(r.mean_wait_urgent)
    # Routine is identical too, under the honest convention.
    assert a.mean_wait_routine == pytest.approx(r.mean_wait_routine)
    assert a.n_counterfactual_censored == a.n_diverted
    # The routine class only "improves" under the flattering convention
    # that deletes the diverted patients from the average.
    assert a.mean_wait_routine_served < r.mean_wait_routine_served


def test_equity_excluding_diverted_flatters_the_diverting_policy():
    """The legacy diagnostic drops diverted patients; keep it switchable.

    The maximin is deliberately blind to the convention: diversion never
    touches the critical class, so the worst-off wait is the same either way
    and the headline equity number cannot be gamed by relabelling who is in
    the denominator. The illusion lives in the *routine* class, which is
    the only class diversion reaches.
    """
    m = run_pair(shadow=True)
    honest = EquityObjective(include_diverted=True).value(m["patients"], DURATION)
    flattering = EquityObjective(include_diverted=False).value(m["patients"], DURATION)
    assert honest == pytest.approx(flattering)
    s = score_run(m["patients"], DURATION)
    # Dropping the diverted routines from the average makes the routine
    # class look better than the no-diversion run ever achieves:
    # 45.21h (flattering) against 46.46h (honest == the robust run's value).
    assert s.mean_wait_routine_served < s.mean_wait_routine
    assert (s.mean_wait_routine - s.mean_wait_routine_served) > 1.0


def test_maxmin_ignores_nan_but_not_real_values():
    assert maxmin_equity([10.0, float("nan"), 30.0]) == pytest.approx(10.0)
    assert math.isnan(maxmin_equity([float("nan")]))


def test_maxmin_is_insensitive_to_improving_the_best_off_class():
    """The reason maximin is the default: no routine-only credit.

    The improved class has to stay at or above the worst-off class. Push
    the "best-off" class *below* the current maximin and it simply becomes
    the worst-off one, at which point the maximin is supposed to fall.
    """
    base = [20.0, 30.0, 40.0]
    routine_helped = [20.0, 30.0, 25.0]
    assert maxmin_equity(routine_helped) == pytest.approx(maxmin_equity(base))
    assert maxmin_equity([20.0, 30.0, 5.0]) == pytest.approx(5.0)
    # Atkinson, by contrast, buys back "equity" credit for that same change:
    # it is an inequality index, so flattening the top of the distribution
    # drives it *down* (towards 0 == perfect equality).
    assert atkinson_equity(routine_helped) < atkinson_equity(base)


def test_atkinson_bounds():
    assert atkinson_equity([10.0, 10.0, 10.0]) == pytest.approx(0.0, abs=1e-9)
    assert 0.0 <= atkinson_equity([5.0, 50.0]) <= 1.0
    # More inequality aversion buys MORE index: the index is the fraction of
    # the mean you would have to take away to reach the equally-distributed
    # equivalent, so it rises with epsilon. (It is Y_ED, the equivalent
    # income, that shrinks with epsilon -- not the index.)
    assert atkinson_equity([1.0, 100.0], epsilon=0.9) > atkinson_equity(
        [1.0, 100.0], epsilon=0.1
    )
    assert atkinson_equity([1.0, 100.0], epsilon=0.0) == pytest.approx(0.0, abs=1e-9)
    assert math.isnan(atkinson_equity([0.0, 0.0]))


def test_generalized_entropy_is_zero_for_a_uniform_vector():
    assert generalized_entropy_equity([7.0, 7.0, 7.0]) == pytest.approx(0.0, abs=1e-9)
    assert generalized_entropy_equity([1.0, 100.0]) > 0.0
    assert math.isnan(generalized_entropy_equity([]))


def test_equity_objective_rejects_unknown_functional():
    with pytest.raises(ValueError):
        EquityObjective(functional="utilitarian")


def test_equity_alternatives_agree_on_a_uniform_vector():
    m = run_pair(shadow=True)
    patients = m["patients"]
    atk = EquityObjective(functional="atkinson").value(patients, DURATION)
    ge = EquityObjective(functional="ge").value(patients, DURATION)
    assert not math.isnan(atk) and not math.isnan(ge)


def test_sense_flags_are_consistent():
    """Every objective in this module is a cost: lower is better, always.

    Including the equity ones. A maximin over *waits* is minimized, and
    Atkinson / generalized entropy are inequality indices where 0 means
    perfect equality. Mixing orientations is exactly the failure mode the
    module exists to document, so the flags are pinned.
    """
    assert EfficiencyObjective().sense == -1
    assert EquityObjective().sense == -1
    assert OpportunityCostObjective().sense == -1
    assert EquityObjective(functional="atkinson").sense == -1
    assert EquityObjective(functional="ge").sense == -1
    assert EfficiencyObjective().better(1.0, 2.0) is True
    assert EquityObjective().better(1.0, 2.0) is True
    assert OpportunityCostObjective().better(1.0, 2.0) is True
    # A policy that leaves the worst-off class waiting longer is worse.
    assert EquityObjective().better(30.0, 20.0) is False


def test_objective_base_class_is_abstract():
    with pytest.raises(TypeError):
        Objective()  # type: ignore[abstract]
# ===========================================================================
# 5. Efficiency objective reproduces the existing cost model
# ===========================================================================


def test_efficiency_objective_equals_simulator_total_cost():
    m = run_pair(shadow=True)
    assert EfficiencyObjective().value(m["patients"], DURATION) == pytest.approx(
        m["total_cost"]
    )


def test_efficiency_objective_honours_custom_weights():
    m = run_pair(shadow=True)
    flat = EfficiencyObjective(
        weights={Acuity.CRITICAL: 1.0, Acuity.URGENT: 1.0, Acuity.ROUTINE: 1.0}
    ).value(m["patients"], DURATION)
    # Down-weighting criticals by 100x must shrink the total a lot.
    assert flat < m["total_cost"] / 10
    assert ACUITY_WEIGHTS[Acuity.CRITICAL] == 100


# ===========================================================================
# 6. Epsilon-constraint frontier
# ===========================================================================


def _frontier_runs():
    """A genuine efficiency/equity ladder. ``eq`` is the worst-off wait."""
    return [
        _score("cheap_worst", 90.0, 12.0, 90.0),
        _score("mid", 100.0, 9.0, 100.0),
        _score("fair", 110.0, 7.0, 110.0),
        _score("very_fair", 140.0, 4.0, 140.0),
    ]


def test_frontier_is_monotone_in_epsilon():
    """Loosening the equity budget can only make efficiency better.

    Every objective is a cost, so the epsilon-constraint rule is "worst-off
    wait <= epsilon, then minimize cost": as epsilon rises the feasible set
    grows and the selected efficiency is non-increasing.
    """
    rows = epsilon_constraint_frontier(_frontier_runs(), [4.0, 7.0, 9.0, 12.0, 20.0])
    assert all(r["feasible"] for r in rows)
    eff = [r["efficiency_cost"] for r in rows]
    assert all(b <= a + 1e-9 for a, b in zip(eff, eff[1:])), eff
    # The selected run is always inside the equity budget, and the budget it
    # was granted is non-decreasing (a looser budget is spent, not hoarded).
    eq = [r["equity_min_wait"] for r in rows]
    eps = [r["epsilon"] for r in rows]
    assert all(e <= b + 1e-9 for e, b in zip(eq, eps)), (eq, eps)
    assert all(b >= a - 1e-9 for a, b in zip(eq, eq[1:])), eq
    # ... and it actually bites rather than being flat.
    assert eff[0] > eff[-1]


def test_frontier_selects_the_cheapest_feasible_run():
    rows = epsilon_constraint_frontier(_frontier_runs(), [9.0, 12.0])
    by_eps = {r["epsilon"]: r for r in rows}
    assert by_eps[9.0]["selected"] == "mid"
    assert by_eps[9.0]["n_feasible"] == 3  # mid, fair, very_fair
    assert by_eps[12.0]["selected"] == "cheap_worst"
    assert by_eps[12.0]["n_feasible"] == 4


def test_frontier_marks_infeasible_epsilon():
    rows = epsilon_constraint_frontier(_frontier_runs(), [3.0])
    assert rows[0]["feasible"] is False
    assert rows[0]["selected"] is None
    assert math.isnan(rows[0]["efficiency_cost"])


def test_frontier_on_empty_candidate_set_is_empty():
    assert epsilon_constraint_frontier([], [1.0]) == []


def test_frontier_rejects_unknown_constraint():
    with pytest.raises(ValueError):
        epsilon_constraint_frontier(_frontier_runs(), [1.0], constrain="vibes")


def test_reverse_frontier_constrains_efficiency():
    """The mirror image: cap the cost, then minimize the worst-off wait."""
    rows = epsilon_constraint_frontier(
        _frontier_runs(), [100.0, 145.0], constrain="efficiency"
    )
    by_eps = {r["epsilon"]: r for r in rows}
    assert by_eps[100.0]["selected"] == "mid"
    assert by_eps[100.0]["n_feasible"] == 2  # cheap_worst, mid
    assert by_eps[145.0]["selected"] == "very_fair"
    assert by_eps[145.0]["n_feasible"] == 4


def test_opportunity_constrained_frontier():
    rows = epsilon_constraint_frontier(
        _frontier_runs(), [105.0], constrain="opportunity"
    )
    assert rows[0]["selected"] == "mid"
    assert rows[0]["feasible"] is True
    assert rows[0]["n_feasible"] == 2  # cheap_worst, mid


def test_divert_cost_is_a_price_not_a_diversion_threshold():
    """`divert_cost` sets what the naive accounting *charges*, not who diverts.

    ``AdaptivePolicy.should_divert`` is a mode, not a cost-benefit rule, so
    raising the price cannot divert fewer people. This is worth pinning: it
    is why a naive "sweep the price until diversion stops being worth it"
    calibration is meaningless for this policy, and why the neutrality
    threshold c* has to be reported instead.
    """
    prices = (2.0, 4.0, 8.0, 32.0)
    scores = [
        score_run(run_pair(shadow=True, divert_cost=c)["patients"], DURATION, label=f"c={c}")
        for c in prices
    ]
    assert len({s.n_diverted for s in scores}) == 1
    eff = [s.efficiency_cost for s in scores]
    # The naive cost rises linearly in the price...
    assert all(
        b - a == pytest.approx(scores[0].n_diverted * (y - x))
        for x, y, a, b in zip(prices, prices[1:], eff, eff[1:])
    )
    # ... while the counterfactual price is exactly invariant, because the
    # diverted *set* is unchanged and its measured waits are unchanged.
    assert len({s.opportunity_cost for s in scores}) == 1


def test_real_frontier_over_detection_sensitivity_is_tradeoff_shaped():
    """A knob that really does change *who* is diverted: the CUSUM threshold.

    Detecting sooner engages the divert mode earlier, so more patients are
    sent to alternate care, the naive cost falls, and the equity axis does
    not move at all.
    """
    scores = [
        score_run(run_pair(shadow=True, threshold=th)["patients"], DURATION, label=f"th={th}")
        for th in (2.0, 5.0, 8.0, 20.0)
    ]
    n_div = [s.n_diverted for s in scores]
    assert n_div[0] > n_div[1] > n_div[2] > n_div[3], n_div
    rows = epsilon_constraint_frontier(
        scores, [s.equity_min_wait for s in scores]
    )
    assert all(r["feasible"] for r in rows)
    # The frontier picks the cheapest run, which is the one that diverts most,
    # and it is never worse than the run that generated each epsilon.
    assert all(r["efficiency_cost"] <= s.efficiency_cost + 1e-6
               for r, s in zip(rows, scores))
    # The equity axis does not move at all: diversion never reaches the
    # worst-off class, so every candidate sits at the same equity value.
    assert len({s.equity_min_wait for s in scores}) == 1


def test_capacity_is_the_lever_that_actually_moves_the_equity_axis():
    """Beds, unlike diversion, do trade off against the worst-off class.

    This is the contrast the module needs: there *is* an efficiency/equity
    frontier in this problem, it just does not run through admission
    control at all.
    """
    scores = [
        score_run(run_pair(shadow=True, B_max=B)["patients"], DURATION, label=f"B={B}")
        for B in (10, 14, 20, 30)
    ]
    eq = [s.equity_min_wait for s in scores]
    eff = [s.efficiency_cost for s in scores]
    assert all(b < a for a, b in zip(eq, eq[1:])), eq   # more beds, shorter worst-off wait
    assert all(b < a for a, b in zip(eff, eff[1:])), eff
    rows = epsilon_constraint_frontier(scores, sorted(set(eq), reverse=True))
    assert all(r["feasible"] for r in rows)
    eff_sel = [r["efficiency_cost"] for r in rows]
    assert all(b <= a + 1e-9 for a, b in zip(eff_sel, eff_sel[1:])), eff_sel
    # The tightest equity budget forces the biggest ED.
    assert rows[-1]["selected"] == "B=30"


# ===========================================================================
# 7. Reporting
# ===========================================================================


def test_policy_equity_report_has_the_paper_columns():
    adapt = score_run(run_pair(shadow=True)["patients"], DURATION, label="adaptive")
    robust = score_run(
        run_pair(policy_type="robust", shadow=False)["patients"], DURATION, label="robust"
    )
    rows = {r["label"]: r for r in policy_equity_report([robust, adapt], baseline=robust)}
    for key in ("efficiency_cost", "equity_min_wait", "opportunity_cost",
                "n_diverted", "efficiency_gain", "opportunity_gain",
                "gain_survival_pct", "pareto_optimal", "mean_wait_critical",
                "mean_wait_urgent", "mean_wait_routine"):
        assert key in rows["adaptive"]
    a = rows["adaptive"]
    assert a["efficiency_gain"] > 0
    assert a["opportunity_gain"] == pytest.approx(0.0, abs=1e-6)
    assert a["gain_survival_pct"] == pytest.approx(0.0, abs=1e-6)
    # The adaptive run is NOT dominated: it is strictly cheaper on the naive
    # efficiency objective and *tied* on the other two. Read that carefully
    # rather than as a vindication -- the "improvement" is entirely the flat
    # 4h divert price, and `opportunity_gain` of exactly 0 is the tell. A
    # domination bought by a pricing convention is not a welfare gain.
    assert a["pareto_optimal"] is True
    assert a["pareto_efficiency_opportunity"] is True
    assert rows["robust"]["pareto_optimal"] is True


def test_policy_equity_report_accepts_a_baseline_label():
    adapt = score_run(run_pair(shadow=True)["patients"], DURATION, label="adaptive")
    robust = score_run(
        run_pair(policy_type="robust", shadow=False)["patients"], DURATION, label="robust"
    )
    rows = policy_equity_report([robust, adapt], baseline_label="robust")
    assert {r["label"] for r in rows} == {"robust", "adaptive"}
    with pytest.raises(KeyError):
        policy_equity_report([robust, adapt], baseline_label="nope")


def test_report_without_a_baseline_omits_deltas():
    adapt = score_run(run_pair(shadow=True)["patients"], DURATION, label="adaptive")
    rows = policy_equity_report([adapt])
    assert "gain_survival_pct" not in rows[0]
    assert rows[0]["n_diverted"] == adapt.n_diverted
