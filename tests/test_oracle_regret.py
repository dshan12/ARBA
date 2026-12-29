
from src.oracle import HindsightOracle
from src.patient import Acuity, Patient
from src.regret import compute_cumulative_regret, compute_regret


def _make_patient(pid, acuity, arrival, service, start=None):
    p = Patient(
        id=pid,
        acuity=acuity,
        arrival_time=arrival,
        service_time=service,
    )
    p.service_start = start
    return p


def test_oracle_empty_patients():
    oracle = HindsightOracle(B_max=5)
    assert oracle.compute_optimal([], total_time=10.0) == 0.0


def test_oracle_zero_total_time():
    oracle = HindsightOracle(B_max=5)
    patients = [_make_patient(0, Acuity.ROUTINE, 0.0, 1.0)]
    assert oracle.compute_optimal(patients, total_time=0.0) == 0.0


def test_oracle_trivial_solves():
    oracle = HindsightOracle(B_max=1)
    patients = [
        _make_patient(0, Acuity.CRITICAL, 0.0, 1.0),
        _make_patient(1, Acuity.ROUTINE, 0.0, 1.0),
    ]
    V_star = oracle.compute_optimal(patients, total_time=5.0)
    assert V_star > 0.0


def test_oracle_better_than_naive_baseline():
    oracle = HindsightOracle(B_max=1)
    patients = [
        _make_patient(0, Acuity.CRITICAL, 0.0, 1.0),
        _make_patient(1, Acuity.ROUTINE, 0.5, 1.0),
    ]
    V_star = oracle.compute_optimal(patients, total_time=5.0)
    p0, p1 = patients
    p0.service_start = 0.0
    p0.service_end = 1.0
    p1.service_start = 1.0
    p1.service_end = 2.0
    wait0 = max(0.0, p0.service_start - p0.arrival_time)
    wait1 = max(0.0, p1.service_start - p1.arrival_time)
    naive_cost = 100 * wait0 + 1 * wait1
    assert V_star <= naive_cost + 1e-3


def test_oracle_infeasible_falls_back():
    oracle = HindsightOracle(B_max=1)
    patients = [_make_patient(0, Acuity.CRITICAL, 0.0, 100.0)]
    V_star = oracle.compute_optimal(patients, total_time=1.0)
    assert V_star >= 0.0


def test_greedy_charges_unserved_penalty_for_start_at_horizon():
    oracle = HindsightOracle(B_max=1)
    patients = [
        _make_patient(0, Acuity.CRITICAL, 0.0, 5.0),
        _make_patient(1, Acuity.ROUTINE, 4.0, 1.0),
    ]
    assert oracle._greedy_heuristic(patients, total_time=5.0) == 5.0


def test_regret_sign_convention():
    regret = compute_regret(V_star=50.0, realized_cost=100.0)
    assert regret == 50.0
    assert regret > 0


def test_regret_zero_when_optimal():
    assert compute_regret(V_star=100.0, realized_cost=100.0) == 0.0


def test_regret_negative_when_better():
    assert compute_regret(V_star=100.0, realized_cost=50.0) == -50.0


def test_cumulative_regret_monotonic():
    costs = [10.0, 12.0, 15.0]
    cum = compute_cumulative_regret(costs, V_star=10.0)
    assert cum == [0.0, 2.0, 5.0]


def test_cumulative_regret_empty():
    assert compute_cumulative_regret([], V_star=10.0) == []


def test_milp_produces_lower_bound():
    oracle = HindsightOracle(B_max=2)
    patients = [
        _make_patient(0, Acuity.CRITICAL, 0.0, 2.0),
        _make_patient(1, Acuity.URGENT, 0.0, 1.0),
        _make_patient(2, Acuity.CRITICAL, 1.0, 1.0),
    ]
    V_star = oracle.compute_optimal(patients, total_time=5.0)
    greedy_cost = oracle._greedy_heuristic(patients, 5.0)
    assert V_star <= greedy_cost + 1e-9, f"MILP {V_star} > greedy {greedy_cost}"


def test_milp_empty_patients():
    oracle = HindsightOracle(B_max=5)
    assert oracle.compute_optimal([], total_time=10.0) == 0.0


def test_milp_zero_time():
    oracle = HindsightOracle(B_max=5)
    patients = [_make_patient(0, Acuity.ROUTINE, 0.0, 1.0)]
    assert oracle.compute_optimal(patients, total_time=0.0) == 0.0


def test_milp_fallback_on_too_many_variables():
    oracle = HindsightOracle(B_max=10)
    patients = [
        _make_patient(i, Acuity.ROUTINE, 0.0, 0.1) for i in range(200)
    ]
    V_star = oracle.compute_optimal(patients, total_time=100.0)
    assert V_star >= 0.0


def test_milp_tighter_than_greedy():
    # Both beds free: optimal serves urgent@0/bed2 and crit@1/bed2 for cost
    # 0; the acuity-first greedy delays the urgent patient (cost 20).
    oracle = HindsightOracle(B_max=2)
    patients = [
        _make_patient(0, Acuity.CRITICAL, 0.0, 2.0),
        _make_patient(1, Acuity.URGENT, 0.0, 1.0),
        _make_patient(2, Acuity.CRITICAL, 1.0, 1.0),
    ]
    V_star = oracle.compute_optimal(patients, total_time=5.0)
    greedy_cost = oracle._greedy_heuristic(patients, 5.0)
    assert greedy_cost == 20.0
    assert V_star == 0.0
    assert V_star <= greedy_cost


def test_oracle_takes_min_with_greedy_for_fractional_arrival():
    # Lone critical arriving at t=0.5 is served immediately (greedy cost 0),
    # while the integer grid MILP rounds its start up to t=1 (cost w*0.5).
    oracle = HindsightOracle(B_max=1)
    patients = [_make_patient(0, Acuity.CRITICAL, 0.5, 1.0)]
    V_star = oracle.compute_optimal(patients, total_time=5.0)
    assert V_star == 0.0
    assert oracle._solve_milp(patients, 5.0) == 50.0


def test_regret_accounting_against_hindsight_benchmark_end_to_end():
    from src.simulation import SimulationRunner

    for seed in (42, 43, 1):
        for policy_type in ("robust", "adaptive"):
            runner = SimulationRunner(B_max=5, duration=48.0, seed=seed)
            m = runner.run_scenario(
                lambda_base=8.0,
                surge_start=20,
                surge_mult=2.0,
                surge_duration=8,
                policy_type=policy_type,
            )
            assert m["V_star"] >= 0.0
            assert m["regret"] == m["total_cost"] - m["V_star"]
