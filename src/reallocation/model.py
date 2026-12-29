"""Exact discrete-event simulation of the flexible-capacity loss system.

Each unit is an ``M/M/c/c`` loss system sharing a fixed pool of ``B`` beds.
Arrivals are exogenous, so they are **pre-generated once per seed** and shared
across every policy in a replication (common random numbers, a paired design):
policy differences are then attributable to *allocation timing*, not to demand
noise.

The simulator is a plain event loop rather than a SimPy model. That is a
deliberate rigor choice: the state is tiny (per-unit occupancy, a completion
heap, the allocation vector), and hand-rolling it makes the semantics ---
lazy service completions, no-eviction feasibility, hourly control ticks ---
explicit and exactly reproducible.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field

import numpy as np

from src.reallocation.allocation import apply_feasible_allocation
from src.reallocation.metrics import RunMetrics, compute_metrics
from src.reallocation.scenarios import Regime


@dataclass(frozen=True)
class Unit:
    """A service line with a clinical weight and mean service time."""

    name: str
    weight: float
    mean_service: float  # E[S_k] in hours (exponential service)


@dataclass
class Stream:
    """Pre-generated exogenous demand: sorted ``(time, unit, service)``."""

    arrivals: list[tuple[float, int, float]] = field(default_factory=list)
    horizon: float = 0.0

    def __len__(self) -> int:
        return len(self.arrivals)


def generate_stream(
    regime: Regime,
    horizon: float,
    seed: int,
    units: list[Unit],
) -> Stream:
    """Draw an exact NHPP stream per unit by Lewis--Shedler thinning.

    For unit ``k`` we generate a homogeneous Poisson process at the upper
    bound ``lam_max_k`` and keep a candidate at time ``t`` with probability
    ``lambda_k(t) / lam_max_k``. The result is an exact NHPP over ``[0, T]``
    (no discretization bias), and service times are drawn from
    ``Exp(mean_service_k)``.
    """
    rng = np.random.default_rng(seed)
    lam_max = np.asarray(regime.max_rate, dtype=float)
    arrivals: list[tuple[float, int, float]] = []
    for k, unit in enumerate(units):
        rate_k = float(lam_max[k])
        if rate_k <= 0.0:
            continue
        t = 0.0
        while True:
            t += rng.exponential(1.0 / rate_k)
            if t >= horizon:
                break
            accept = float(regime.rate(t)[k]) / rate_k
            if rng.random() < accept:
                arrivals.append(
                    (t, k, float(rng.exponential(unit.mean_service)))
                )
    arrivals.sort(key=lambda a: a[0])
    return Stream(arrivals=arrivals, horizon=horizon)


class FlexibleCapacityEnv:
    """Simulate one policy on a fixed demand stream."""

    def __init__(
        self,
        units: list[Unit],
        B: int,
        horizon: float,
        switching_cost: float = 5.0,
        idle_price: float = 1.0,
        unmet_price: float = 1.0,
    ):
        if B <= 0:
            raise ValueError(f"B must be > 0, got {B}")
        if horizon <= 0:
            raise ValueError(f"horizon must be > 0, got {horizon}")
        if switching_cost < 0:
            raise ValueError("switching_cost must be >= 0")
        self.units = list(units)
        self.K = len(self.units)
        self.B = int(B)
        self.horizon = float(horizon)
        self.switching_cost = float(switching_cost)
        self.idle_price = float(idle_price)
        self.unmet_price = float(unmet_price)
        self.weights = np.array([u.weight for u in self.units], dtype=float)
        self.mean_service = np.array(
            [u.mean_service for u in self.units], dtype=float
        )

    def run(self, policy, stream: Stream, base_rate: np.ndarray) -> RunMetrics:
        """Run ``policy`` on ``stream``; return realized outcomes."""
        K, B, T = self.K, self.B, self.horizon
        # Common initialization: every policy starts from the baseline-optimal
        # split, so differences are purely about *when/how* it adjusts.
        base_loads = (
            np.asarray(base_rate, dtype=float) * self.mean_service
        )
        x = np.asarray(policy.initial_allocation(base_loads, B), dtype=int)
        bind_horizon = getattr(policy, "bind_horizon", None)
        if bind_horizon is not None:
            bind_horizon(T, self.switching_cost)
        pending = None

        occ = np.zeros(K, dtype=int)
        heap: list[tuple[float, int]] = []
        served = np.zeros(K, dtype=int)
        unmet = np.zeros(K, dtype=int)
        occupied_time = 0.0
        beds_moved = 0
        n_moves = 0
        hourly_counts = np.zeros(K, dtype=int)

        # At a boundary, close the previous hour before admitting arrivals
        # for the new hour. There are no allocation decisions at the horizon.
        events: list[tuple[float, int, int, float]] = [
            (t, 1, k, s) for (t, k, s) in stream.arrivals if 0 <= t < T
        ]
        events += [(float(h), 0, -1, 0.0) for h in range(1, int(np.ceil(T)))]
        events.sort(key=lambda e: (e[0], e[1]))

        for (t, kind, k, service) in events:
            # Advance service completions up to time t (lazy).
            while heap and heap[0][0] <= t:
                _ct, ku = heapq.heappop(heap)
                occ[ku] -= 1

            if kind == 0:
                target = policy.on_tick(t, hourly_counts.copy(), x, occ)
                hourly_counts[:] = 0
                if target is not None:
                    pending = np.asarray(target, dtype=int)
                if pending is not None:
                    # Keep useful existing assignments. Transfer only beds
                    # that are free in units currently above their target.
                    keep = np.maximum(occ, np.minimum(x, pending))
                    x_new = apply_feasible_allocation(
                        pending, keep, B
                    )
                    moved = int(np.maximum(x_new - x, 0).sum())
                    if moved > 0:
                        beds_moved += moved
                        n_moves += 1
                    x = x_new
                    if np.array_equal(x, pending):
                        pending = None
                continue

            hourly_counts[k] += 1
            if occ[k] < x[k]:
                occ[k] += 1
                served[k] += 1
                occupied_time += min(service, max(0.0, T - t))
                heapq.heappush(heap, (t + service, k))
            else:
                unmet[k] += 1

        total_arrivals = int(served.sum() + unmet.sum())
        return compute_metrics(
            served=served,
            unmet=unmet,
            occupied_time=occupied_time,
            beds_moved=beds_moved,
            n_moves=n_moves,
            total_arrivals=total_arrivals,
            B=B,
            horizon=T,
            weights=self.weights,
            switching_cost=self.switching_cost,
            idle_price=self.idle_price,
            unmet_price=self.unmet_price,
        )
