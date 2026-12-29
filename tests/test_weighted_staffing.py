"""Tests for the weighted CUSUM wiring + staffing coupling.

Both features are OFF by default; these tests pin (a) default equivalence
with legacy behavior and (b) the claimed effects when enabled.
"""

import numpy as np
import pytest

from src.environment import EDEnvironment
from src.patient import Acuity, Patient
from src.policies import AdaptivePolicy, RobustPolicy

HEAVY = {Acuity.CRITICAL: 0.25, Acuity.URGENT: 0.45, Acuity.ROUTINE: 0.30}


def _flip_env(seed):
    env = EDEnvironment(
        B_max=20, lambda_base=10.0, seed=seed,
        surge_start=24, surge_mult=2.0, surge_duration=24,
    )
    env.configure_scenario("acuity_flip", {"t0": 24, "composition": HEAVY})
    return env


def test_staffing_defaults_to_legacy():
    env = EDEnvironment(B_max=20, lambda_base=10.0, seed=0)
    assert env.staff_beds is None
    for t in [0.0, 3.0, 12.0, 23.5, 36.0]:
        assert env.effective_capacity(t) == 20


def test_staffing_validation():
    with pytest.raises(ValueError):
        EDEnvironment(B_max=20, staff_beds=0)
    with pytest.raises(ValueError):
        EDEnvironment(B_max=20, staff_beds=10, staff_night_ratio=0.0)
    with pytest.raises(ValueError):
        EDEnvironment(B_max=20, staff_beds=10, staff_night_ratio=1.5)


def test_staffing_cap_and_night_derate():
    env = EDEnvironment(
        B_max=20, staff_beds=10, staff_night_ratio=0.5, seed=0)
    assert env.effective_capacity(12.0) == 10  # day
    assert env.effective_capacity(2.0) == 5  # night: floor(10*0.5)
    assert env.effective_capacity(23.5) == 5
    # Never exceeds physical beds.
    env2 = EDEnvironment(B_max=8, staff_beds=20, seed=0)
    assert env2.effective_capacity(12.0) == 8
    env3 = EDEnvironment(B_max=2, staff_beds=1, staff_night_ratio=0.5)
    assert env3.effective_capacity(2.0) == 0


def test_policies_honor_b_cap():
    rob = RobustPolicy(lambda_adv=10.0, B_max=20)
    full = rob.get_action(
        {"B_occ": 15, "q_crit": 0, "q_urg": 10, "q_rout": 10})
    capped = rob.get_action(
        {"B_occ": 15, "B_cap": 16, "q_crit": 0, "q_urg": 10, "q_rout": 10})
    assert full["admit_urgent"] == 4  # avail 5: reserved 1, shared 4
    assert capped["admit_urgent"] == 0  # avail 1: reserved 1, shared 0
    adp = AdaptivePolicy(lambda_adv=10.0, B_max=20)
    assert adp.get_action(
        {"B_occ": 19, "B_cap": 20, "q_crit": 1, "q_urg": 0, "q_rout": 0}
    )["admit_critical"] == 1


def test_staffing_cap_raises_cost():
    from src.patient import ACUITY_WEIGHTS

    costs = {}
    for sb in (None, 10):
        env = EDEnvironment(
            B_max=20, lambda_base=10.0, seed=42,
            surge_start=24, surge_mult=3.0, surge_duration=12,
            staff_beds=sb)
        pats = env.run(duration=48.0,
                       allocation_policy=RobustPolicy(10.0, B_max=20))
        total = 0.0
        for p in pats:
            w = ACUITY_WEIGHTS[p.acuity]
            total += w * p.wait_time if p.service_start is not None else w * 48.0
        costs[sb] = total
    assert costs[10] > costs[None]


def test_weighted_feed_reaches_policy():
    # Same seed, same stream: weighted history must differ from raw history
    # once the composition flips (weights inflate the observations).
    hists = {}
    for wtd in (False, True):
        env = _flip_env(1000)
        pol = AdaptivePolicy(lambda_adv=10.0, B_max=20, weighted_cusum=wtd)
        env.run(duration=48.0, allocation_policy=pol)
        hists[wtd] = list(pol.arrival_history)
    assert hists[True] != hists[False]
    # Pre-flip bins agree (null mix -> mean_w/w_bar ~= 1 only in
    # expectation; check the mechanism directly instead).
    p = AdaptivePolicy(lambda_adv=10.0, B_max=20, weighted_cusum=True,
                       weight_baseline=13.6)
    p.update([10.0], current_time=1.0, arrival_weights=[13.6])
    assert p.arrival_history[-1] == 10.0  # null mix: identity


def test_weighted_detects_flip_faster_no_baseline_alarms():
    raw_delays, wtd_delays = [], []
    for seed in (1000, 1001, 1002):
        for wtd, store in ((False, raw_delays), (True, wtd_delays)):
            env = _flip_env(seed)
            pol = AdaptivePolicy(lambda_adv=10.0, B_max=20, threshold=8.0,
                                 weighted_cusum=wtd)
            env.run(duration=48.0, allocation_policy=pol)
            assert pol.trigger_times, f"no detection seed={seed} wtd={wtd}"
            assert pol.trigger_times[0] >= 24.0
            store.append(pol.trigger_times[0] - 24.0)
    assert np.mean(wtd_delays) < np.mean(raw_delays)


def test_weighted_baseline_clean_at_h8():
    fa = 0
    for seed in (1000, 1001, 1002):
        env = EDEnvironment(B_max=20, lambda_base=10.0, seed=seed)
        pol = AdaptivePolicy(lambda_adv=10.0, B_max=20, threshold=8.0,
                             weighted_cusum=True)
        env.run(duration=48.0, allocation_policy=pol)
        fa += len(pol.trigger_times)
    assert fa == 0


def test_detector_sees_empty_bins_at_their_boundary():
    env = EDEnvironment(B_max=2, lambda_base=0, seed=0)
    observations = []

    class Recorder:
        def update(self, counts, current_time):
            observations.append((env.env.now, current_time, counts))

    assert env.run(3.5, Recorder()) == []
    assert observations == [(1, 1, [0.0]), (2, 2, [0.0]), (3, 3, [0.0])]


def test_staffing_increase_admits_waiting_patient_without_an_arrival():
    env = EDEnvironment(
        B_max=2, lambda_base=0, staff_beds=2, staff_night_ratio=0.5, seed=4
    )
    env._start_treatment(Patient(0, Acuity.ROUTINE, 0.0, 20.0))
    queued = Patient(1, Acuity.CRITICAL, 0.0, 20.0)
    env.queues[Acuity.CRITICAL].append(queued)

    assert env.run(7.5) == []
    assert queued.service_start == 7
