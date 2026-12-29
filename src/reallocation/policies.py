"""Allocation policies: fixed, periodic, change-triggered, and oracle.

All policies share the same starting split (the baseline-optimal allocation
from :func:`optimal_split`), so the experiment isolates a single question:
*given the same starting point, when should the split be revised?*

+---------------------------+------------------------------------------------+
| :class:`FixedAllocation`  | never revise.                                  |
| :class:`PeriodicAllocation`| revise every ``period`` hours from a window.  |
| :class:`ChangeTriggered...`| revise when a Poisson CUSUM fires.             |
| :class:`OracleAllocation` | clairvoyant; revises when the true future      |
|                           | benefit exceeds the switching cost.            |
+---------------------------+------------------------------------------------+

Each candidate revision re-solves the Erlang-optimal split for the *estimated*
offered loads (``lambda_hat_k * E[S_k]``); see
:func:`src.reallocation.allocation.optimal_split`.

Allocator hook
--------------
Every policy accepts an optional
``allocator(loads, B, alloc_weights, mean_service) -> x``. Its default is the
efficiency-only :func:`optimal_split`, so the published timing results are
unchanged. Pass :func:`src.reallocation.equity.make_allocator` for an
equity- or CVaR-aware target: the timing logic (when to revise) is untouched,
only the *target* split changes. ``initial_split`` can pin the starting split,
which the equity experiment uses to give every policy the same baseline.

Objective note
--------------
The reported outcome is blocked *patients*, so the objective is
``sum_k w_k * lambda_k * B_erlang(l_k, x_k)``. Since ``lambda_k = l_k / E[S_k]``,
``optimal_split`` is called with **per-load** weights ``w_k / E[S_k]``
(``self.alloc_weights``); with heterogeneous service times this is not the same
as minimising lost bed-hours, and getting it wrong would over-provision the
long-stay unit.
"""

from __future__ import annotations

from collections import deque

import numpy as np

from src.cusum import TwoSidedCUSUM
from src.reallocation.allocation import optimal_split, patient_alloc_weights
from src.reallocation.scenarios import Regime
from src.reallocation.theory import weighted_loss


class AllocationPolicy:
    """Base class. ``on_tick`` returns a new target or ``None`` to keep it."""

    name = "policy"

    def __init__(
        self,
        units,
        B: int,
        weights: np.ndarray,
        mean_service: np.ndarray,
        base_rate: np.ndarray,
        regime: Regime | None = None,
        allocator=None,
        initial_split=None,
    ):
        self.units = list(units)
        self.B = int(B)
        self.weights = np.asarray(weights, dtype=float)
        self.mean_service = np.asarray(mean_service, dtype=float)
        #: Per-load allocation weights: minimise w_k * lambda_k * B_k and
        #: lambda_k = l_k / E[S_k], so divide the patient weight by E[S_k].
        self.alloc_weights = patient_alloc_weights(self.weights,
                                                   self.mean_service)
        self.base_rate = np.asarray(base_rate, dtype=float)
        self.regime = regime
        #: Optional ``allocator(loads, B, alloc_weights, mean_service) -> x``.
        #: Defaults to the efficiency-only :func:`optimal_split`; pass
        #: :func:`src.reallocation.equity.make_allocator` for an equity- or
        #: CVaR-aware target. The timing logic is unchanged.
        self.allocator = allocator
        #: Optional pinned starting split. Experiments use it to make every
        #: policy start from the *same* baseline, so a difference in outcomes
        #: is attributable to the adaptation target, not the starting point.
        self._initial_split = (
            None if initial_split is None
            else np.asarray(initial_split, dtype=int).ravel()
        )
        self.detections: list[float] = []
        self.move_times: list[float] = []

    def _split(self, loads: np.ndarray, B: int | None = None) -> np.ndarray:
        """Target split for ``loads`` under this policy's allocator."""
        beds = self.B if B is None else int(B)
        if self.allocator is None:
            return optimal_split(loads, beds, self.alloc_weights)
        return np.asarray(
            self.allocator(loads, beds, self.alloc_weights,
                           self.mean_service),
            dtype=int,
        )

    def initial_allocation(self, base_loads: np.ndarray, B: int) -> np.ndarray:
        if self._initial_split is None:
            return self._split(base_loads, B)
        x = self._initial_split.copy()
        if x.size != np.asarray(base_loads).size:
            raise ValueError("initial_split size does not match the units")
        if np.any(x < 0):
            raise ValueError("initial_split must be non-negative")
        if int(x.sum()) != int(B):
            raise ValueError(
                f"initial_split sums to {int(x.sum())}, expected B={int(B)}"
            )
        return x

    def on_tick(self, t, counts, x, occ):  # pragma: no cover - interface
        raise NotImplementedError

    def _loads_from_counts(self, window: np.ndarray) -> np.ndarray:
        """Estimate offered loads from a window of hourly count vectors."""
        if window.size == 0:
            return np.zeros_like(self.mean_service)
        lam_hat = window.mean(axis=0)
        return lam_hat * self.mean_service


class FixedAllocation(AllocationPolicy):
    """Never revise the split (the 'do nothing' benchmark)."""

    name = "fixed"

    def on_tick(self, t, counts, x, occ):
        return None


class PeriodicAllocation(AllocationPolicy):
    """Revise the split every ``period`` hours from the trailing window."""

    name = "periodic"

    def __init__(self, *args, period: float = 12.0, min_hours: int = 6, **kwargs):
        super().__init__(*args, **kwargs)
        if not np.isfinite(period) or period < 1 or period != int(period):
            raise ValueError("period must be a positive whole number of hours")
        if min_hours < 1:
            raise ValueError("min_hours must be positive")
        self.period = int(period)
        self.min_hours = min(int(min_hours), self.period)
        self.hist: deque[np.ndarray] = deque(maxlen=self.period)

    def on_tick(self, t, counts, x, occ):
        self.hist.append(np.asarray(counts, dtype=float))
        if t % self.period != 0:
            return None
        if len(self.hist) < self.min_hours:
            return None
        window = np.vstack(self.hist)
        loads = self._loads_from_counts(window)
        target = self._split(loads)
        self.move_times.append(float(t))
        return target


class ChangeTriggeredAllocation(AllocationPolicy):
    """Revise only when a *per-unit* two-sided CUSUM fires.

    A single detector on the *total* arrival count is blind to a composition
    shift (one unit up, another down, total flat) --- exactly the reallocation
    problem. So each unit runs its own bidirectional Page CUSUM
    (:class:`src.cusum.TwoSidedCUSUM`) tuned to a proportional shift of
    ``rel_shift`` (``lambda_0 -> lambda_0*(1+rel_shift)`` up and
    ``lambda_0/(1+rel_shift)`` down). Any unit firing triggers a re-estimation
    of all unit loads from the trailing ``est_window`` hours, after which every
    detector is re-anchored at the new operating point so further shifts stay
    detectable.
    """

    name = "change_triggered"

    def __init__(
        self,
        *args,
        threshold: float = 5.0,
        rel_shift: float = 1.0,
        est_window: int = 6,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        if rel_shift <= 0:
            raise ValueError("rel_shift must be > 0")
        if est_window < 1:
            raise ValueError("est_window must be at least one hour")
        self.threshold = float(threshold)
        self.rel_shift = float(rel_shift)
        self.est_window = int(est_window)
        self.detectors = self._make_detectors(self.base_rate)
        self.hist: deque[np.ndarray] = deque(maxlen=self.est_window)
        self.directions: list[str] = []

    def _make_detectors(self, anchor: np.ndarray) -> list:
        dets = []
        for k in range(len(anchor)):
            lam0 = max(float(anchor[k]), 1e-3)
            dets.append(
                TwoSidedCUSUM(
                    lambda_0=lam0,
                    lambda_up=lam0 * (1.0 + self.rel_shift),
                    lambda_dec=lam0 / (1.0 + self.rel_shift),
                    threshold=self.threshold,
                )
            )
        return dets

    def on_tick(self, t, counts, x, occ):
        counts = np.asarray(counts, dtype=float)
        self.hist.append(counts)
        directions = []
        for k, det in enumerate(self.detectors):
            det.update(float(counts[k]))
            d = det.direction()
            if d is not None:
                directions.append(d)
        if directions:
            self.detections.append(float(t))
            self.directions.append("|".join(directions))
            window = np.vstack(self.hist)
            loads = self._loads_from_counts(window)
            target = self._split(loads)
            self.move_times.append(float(t))
            # Re-anchor every detector at the newly estimated per-unit rate.
            lam_hat = window.mean(axis=0)
            self.detectors = self._make_detectors(lam_hat)
            self.hist.clear()
            return target
        return None


class OracleAllocation(AllocationPolicy):
    """Clairvoyant benchmark that knows the true demand trajectory.

    At each tick it takes the split that is optimal for the *current* true
    load and moves to it only if the **integrated true-future** net benefit of
    that move exceeds the switching cost::

        B(t) = sum_{s >= t} [ L(x; l_true(s)) - L(x*; l_true(s)) ] * ds
        move iff  B(t) > c_switch * beds_moved.

    Including the post-spike trajectory can make a brief move uneconomic.
    This is a heuristic benchmark: it scores holding the new split for the
    remaining horizon and does not optimize over sequences of future moves.
    """

    name = "oracle"

    def __init__(self, *args, regime: Regime, grid_step: float = 3.0, **kwargs):
        super().__init__(*args, regime=regime, **kwargs)
        self.grid_step = float(grid_step)
        if not np.isfinite(self.grid_step) or self.grid_step <= 0:
            raise ValueError("grid_step must be positive and finite")
        self._horizon: float | None = None
        self._switch_cost = 0.0
        self._target: np.ndarray | None = None

    def initial_allocation(self, base_loads: np.ndarray, B: int) -> np.ndarray:
        # The oracle is an efficiency-only benchmark; a custom allocator would
        # make its move rule (which integrates the efficiency loss) internally
        # inconsistent. An explicit ``initial_split`` still pins the start.
        if self._initial_split is not None:
            return super().initial_allocation(base_loads, B)
        return optimal_split(base_loads, B, self.alloc_weights)

    def _integrated_future_benefit(self, t: float, x, star) -> float:
        if self._horizon is None or self._horizon <= t:
            return 0.0
        total = 0.0
        for s in np.arange(t, self._horizon, self.grid_step):
            loads = self.regime.rate(float(s)) * self.mean_service
            keep = weighted_loss(loads, x, self.alloc_weights)
            move = weighted_loss(loads, star, self.alloc_weights)
            total += (keep - move) * min(self.grid_step, self._horizon - s)
        return float(total)

    def on_tick(self, t, counts, x, occ):
        if self._horizon is None:
            return None
        cur_load = self.regime.rate(t) * self.mean_service
        star = optimal_split(cur_load, self.B, self.alloc_weights)
        # The environment finishes a committed move as beds become free.
        if self._target is not None and np.array_equal(star, self._target):
            return None
        previous_target = self._target
        beds = int(np.maximum(star - x, 0).sum())
        if beds and self._integrated_future_benefit(t, x, star) > self._switch_cost * beds:
            self._target = star
            return star
        self._target = None
        return x if previous_target is not None else None

    def bind_horizon(self, horizon: float, switch_cost: float) -> None:
        self._horizon = float(horizon)
        self._switch_cost = float(switch_cost)
        self._target = None
