import highspy
import numpy as np

from src.patient import ACUITY_WEIGHTS, Patient

_MAX_MILP_VARS = 3000
_MAX_MILP_NODES = 100


class HindsightOracle:
    def __init__(self, B_max: int, time_resolution: float = 1.0):
        self.B_max = B_max
        self.time_resolution = time_resolution

    def compute_optimal(
        self,
        patients: list[Patient],
        total_time: float,
    ) -> float:
        """Return a feasible hindsight benchmark for weighted-wait cost.

        Both ingredients below are costs of *feasible* schedules, hence each
        is an upper bound on the true optimum; we return the tighter of the
        two:

        * ``_solve_milp`` -- best feasible schedule found over grid-aligned
          starts within the limits (optimal on the grid if the solve completes).
        * ``_greedy_heuristic`` -- continuous-time priority schedule
          (always tractable; also covers fractional arrivals that the grid
          rounds up, e.g. a lone critical arriving at t=0.5 has greedy cost
          0 but grid-MILP cost ``w * 0.5``).

        The benchmark can exceed the true optimum. The difference between
        a policy's cost and the benchmark need not be nonnegative.
        """
        if not patients:
            return 0.0
        if total_time <= 0:
            return 0.0

        greedy = self._greedy_heuristic(patients, total_time)
        try:
            milp = self._solve_milp(patients, total_time)
        except RuntimeError:
            return max(0.0, float(greedy))
        return max(0.0, float(min(milp, greedy)))

    def _greedy_heuristic(
        self,
        patients: list[Patient],
        total_time: float,
    ) -> float:
        # Intentional acuity-primary order (matches paper Sec. 5.3 "sort by
        # acuity weight descending, then arrival ascending"): np.lexsort keys
        # are (arrival, -weight) with the LAST key primary, hence weight
        # dominates and ties break by arrival. This is a Smith's-rule-style
        # heuristic for weighted parallel machines with release dates -- a
        # feasible schedule (hence an upper bound on V*), not a proven
        # optimum. compute_optimal returns min(MILP-grid, greedy), still an
        # upper bound; reported regret C - V* is therefore a lower bound.
        wait_weights = np.array(
            [ACUITY_WEIGHTS[p.acuity] for p in patients], dtype=float
        )
        order = np.lexsort(
            (
                [p.arrival_time for p in patients],
                [-ACUITY_WEIGHTS[p.acuity] for p in patients],
            )
        )
        beds_free_until = np.zeros(self.B_max, dtype=float)
        total_cost = 0.0
        for idx in order:
            p = patients[idx]
            w = wait_weights[idx]
            bed_idx = int(np.argmin(beds_free_until))
            start = max(p.arrival_time, beds_free_until[bed_idx])
            if start >= total_time:
                total_cost += w * total_time
            else:
                total_cost += w * (start - p.arrival_time)
                beds_free_until[bed_idx] = start + p.service_time
        return float(total_cost)

    def _solve_milp(
        self,
        patients: list[Patient],
        total_time: float,
    ) -> float:
        R = self.time_resolution
        n = len(patients)

        arrivals = np.array([p.arrival_time for p in patients])
        services = np.array([p.service_time for p in patients])
        weights = np.array([ACUITY_WEIGHTS[p.acuity] for p in patients])

        earliest_slot = np.ceil(arrivals / R).astype(int)
        service_slots = np.maximum(1, np.ceil(services / R).astype(int))

        T = int(np.ceil(total_time / R))

        estimated_vars = sum(max(0, T - earliest_slot[i]) for i in range(n))
        if estimated_vars + n > _MAX_MILP_VARS:
            raise RuntimeError(
                f"MILP too large (estimated {estimated_vars + n} > {_MAX_MILP_VARS})"
            )
        if estimated_vars == 0:
            raise RuntimeError("No MILP variables created")

        h = highspy.Highs()
        h.silent()
        # A node budget keeps repeated solves on the same arrivals
        # reproducible; a wall-clock cutoff can return different incumbents.
        h.setOptionValue("mip_max_nodes", _MAX_MILP_NODES)

        var_map: dict[tuple[int, int], highspy.highs_var] = {}
        for i in range(n):
            for t in range(earliest_slot[i], T):
                var = h.addVariable(
                    lb=0,
                    ub=1,
                    obj=weights[i] * (t * R - arrivals[i]),
                    type=highspy.HighsVarType.kInteger,
                )
                var_map[(i, t)] = var

        patient_vars: list[list[highspy.highs_var]] = [[] for _ in range(n)]
        for (i, t), var in var_map.items():
            patient_vars[i].append(var)
        for i, vars_i in enumerate(patient_vars):
            not_served = h.addVariable(
                lb=0, ub=1,
                obj=weights[i] * total_time,
                type=highspy.HighsVarType.kInteger,
            )
            if vars_i:
                h.addConstr(sum(vars_i) + not_served == 1)
            else:
                h.addConstr(not_served == 1)

        # Without new starts after the horizon, occupancy can only fall.
        for k in range(T):
            active: list[highspy.highs_var] = []
            for i in range(n):
                t_min = max(earliest_slot[i], k - service_slots[i] + 1)
                t_max = min(k, T - 1)
                for t in range(t_min, t_max + 1):
                    key = (i, t)
                    if key in var_map:
                        active.append(var_map[key])
            if active:
                h.addConstr(sum(active) <= self.B_max)

        h.run()
        if (
            h.getModelStatus() != highspy.HighsModelStatus.kOptimal
            and h.getInfo().primal_solution_status
            != highspy.SolutionStatus.kSolutionStatusFeasible
        ):
            raise RuntimeError(
                f"HiGHS did not find a feasible schedule: {h.getModelStatus()}"
            )

        return h.getObjectiveValue()


def compute_v_star_bucketed(
    patients: list[Patient],
    B_max: int,
    total_time: float,
    time_resolution: float = 1.0,
) -> float:
    if not patients:
        return 0.0

    n_hours = int(np.ceil(total_time / time_resolution))
    acuity_order = sorted(ACUITY_WEIGHTS.keys(), key=lambda a: ACUITY_WEIGHTS[a], reverse=True)

    arrivals = {
        a: np.zeros(n_hours, dtype=int) for a in acuity_order
    }
    service_times: dict = {a: [] for a in acuity_order}

    for p in patients:
        hour = min(int(p.arrival_time / time_resolution), n_hours - 1)
        arrivals[p.acuity][hour] += 1
        service_times[p.acuity].append(p.service_time)

    avg_service = {
        a: float(np.mean(service_times[a])) if service_times[a] else 1.0
        for a in acuity_order
    }

    return float(_solve_bucketed(arrivals, avg_service, B_max, n_hours, time_resolution))


def _solve_bucketed(
    arrivals: dict,
    avg_service: dict,
    B_max: int,
    n_hours: int,
    time_resolution: float,
) -> float:
    acuity_order = sorted(arrivals.keys(), key=lambda a: ACUITY_WEIGHTS[a], reverse=True)
    queue = {a: 0 for a in acuity_order}
    total_cost = 0.0
    beds_free = B_max

    for t in range(n_hours):
        for a in acuity_order:
            queue[a] += arrivals[a][t]

        for a in acuity_order:
            serve = min(queue[a], beds_free)
            if serve > 0:
                queue[a] -= serve
                beds_free -= serve
                total_cost += ACUITY_WEIGHTS[a] * serve * (time_resolution / 2.0)

        beds_free = B_max

        for a in acuity_order:
            total_cost += ACUITY_WEIGHTS[a] * queue[a] * time_resolution

    return total_cost
