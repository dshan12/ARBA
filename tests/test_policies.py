from src.policies import AdaptivePolicy, RobustPolicy


def test_robust_policy_reserves_critical():
    policy = RobustPolicy(lambda_adv=10.0, B_max=20, gamma=0.2)
    state = {
        "B_occ": 5,
        "q_crit": 2,
        "q_urg": 3,
        "q_rout": 5,
    }
    action = policy.get_action(state)
    assert action["admit_critical"] == 2
    assert action["admit_urgent"] == 3
    assert action["admit_routine"] == 5
    assert sum(action.values()) == 10


def test_robust_policy_holds_reserve():
    policy = RobustPolicy(lambda_adv=10.0, B_max=20, gamma=0.5)
    state = {
        "B_occ": 0,
        "q_crit": 0,
        "q_urg": 15,
        "q_rout": 5,
    }
    action = policy.get_action(state)
    assert action["admit_urgent"] == 10
    assert action["admit_routine"] == 0
    assert sum(action.values()) == 10


def test_robust_policy_capacity():
    policy = RobustPolicy(lambda_adv=10.0, B_max=20)
    state = {
        "B_occ": 18,
        "q_crit": 5,
        "q_urg": 3,
        "q_rout": 2,
    }
    action = policy.get_action(state)
    assert sum(action.values()) <= 2


def test_adaptive_policy_initial_mode():
    policy = AdaptivePolicy(lambda_adv=10.0, B_max=20)
    assert not policy.adaptive_mode


def test_adaptive_policy_triggers():
    policy = AdaptivePolicy(lambda_adv=10.0, B_max=20, delta=0.5, threshold=3.0)
    policy.update([20.0] * 10)
    assert policy.adaptive_mode


def test_robust_critical_uses_full_pool():
    # available=10, gamma=0.2 -> reserved=2. Criticals may use all 10 beds;
    # the old (backwards) code capped them at non_reserved=8.
    policy = RobustPolicy(lambda_adv=10.0, B_max=20, gamma=0.2)
    state = {"B_occ": 10, "q_crit": 10, "q_urg": 0, "q_rout": 0}
    action = policy.get_action(state)
    assert action["admit_critical"] == 10


def test_robust_noncritical_capped_and_reserve_held():
    # available=10, reserved=2, non_reserved=8; one critical consumes the
    # reserved pool, urgent fills the shared pool, routine waits, 1 bed held.
    policy = RobustPolicy(lambda_adv=10.0, B_max=20, gamma=0.2)
    state = {"B_occ": 10, "q_crit": 1, "q_urg": 10, "q_rout": 10}
    action = policy.get_action(state)
    assert action["admit_critical"] == 1
    assert action["admit_urgent"] == 8
    assert action["admit_routine"] == 0
    assert sum(action.values()) == 9


def test_adaptive_matches_robust_pre_trigger():
    # Deconfounding: before any CUSUM trigger, Adaptive must act exactly
    # like Robust with the same gamma (both use gamma=0.2 reservation).
    robust = RobustPolicy(lambda_adv=10.0, B_max=20, gamma=0.2)
    adaptive = AdaptivePolicy(lambda_adv=10.0, B_max=20, gamma=0.2)
    assert not adaptive.adaptive_mode
    states = [
        {"B_occ": 5, "q_crit": 2, "q_urg": 3, "q_rout": 5},
        {"B_occ": 0, "q_crit": 0, "q_urg": 15, "q_rout": 5},
        {"B_occ": 18, "q_crit": 5, "q_urg": 3, "q_rout": 2},
        {"B_occ": 10, "q_crit": 10, "q_urg": 0, "q_rout": 0},
        {"B_occ": 10, "q_crit": 1, "q_urg": 10, "q_rout": 10},
        {"B_occ": 20, "q_crit": 3, "q_urg": 3, "q_rout": 3},
    ]
    for state in states:
        assert adaptive.get_action(state) == robust.get_action(state)


def test_adaptive_reset_keeps_valid_cusum():
    policy = AdaptivePolicy(lambda_adv=10.0, B_max=20, delta=0.5, threshold=3.0)
    policy.update([20.0] * 10)
    assert policy.adaptive_mode
    assert policy.cusum.lambda_1 > policy.cusum.lambda_0
    assert policy.cusum.k > 0


def test_should_divert_only_routine_when_adaptive():
    from src.patient import Acuity
    from src.policies import AdaptivePolicy, RobustPolicy

    assert RobustPolicy(lambda_adv=10.0, B_max=20).should_divert(Acuity.ROUTINE) is False
    pol = AdaptivePolicy(lambda_adv=10.0, B_max=20)
    assert pol.should_divert(Acuity.ROUTINE) is False  # pre-trigger
    assert pol.should_divert(Acuity.CRITICAL) is False
    pol.adaptive_mode = True
    assert pol.should_divert(Acuity.ROUTINE) is True
    assert pol.should_divert(Acuity.CRITICAL) is False
    assert pol.should_divert(Acuity.URGENT) is False


def test_env_diverts_routine_in_closed_loop_surge():
    from src.environment import EDEnvironment
    from src.policies import AdaptivePolicy

    env = EDEnvironment(B_max=20, lambda_base=10.0, seed=1000)
    env.configure_scenario(
        "flash_flood", {"surge_start": 24, "surge_mult": 3.0, "surge_duration": 12}
    )
    pol = AdaptivePolicy(lambda_adv=10.0, B_max=20, threshold=5.0)
    env.run(duration=48.0, allocation_policy=pol)
    assert pol.trigger_times, "CUSUM must fire in surge sim"
    diverted = [p for p in env.patients if p.diverted]
    assert len(diverted) > 0, "adaptive must divert routine arrivals post-trigger"
    from src.patient import Acuity
    assert all(p.acuity == Acuity.ROUTINE for p in diverted)
    assert all(p.divert_cost == 4.0 for p in diverted)
    # Diverted patients never queued and never got beds.
    assert all(p.service_start is None for p in diverted)
