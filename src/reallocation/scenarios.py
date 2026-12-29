"""Demand regimes for the reallocation study.

A :class:`Regime` returns the *true* per-unit arrival rate vector
``lambda(t) -> np.ndarray``. The general form applies a per-unit multiplier
``mult`` to the baseline rates, so a regime can model either

* a **volume shift** (all multipliers >= 1: total demand rises), or
* a **composition shift** (some multipliers > 1, some < 1: total roughly
  constant, demand moves between units).

Reallocation moves free beds. In a composition shift a shrinking unit can
release capacity to a growing unit; in a volume surge, high occupancy can
slow transfers even when a different split would reduce blocking.

Canonical regimes:

* :class:`StableDemand`     --- no change (specificity / false-alarm control).
* :class:`SuddenStep`       --- abrupt sustained shift.
* :class:`GradualDrift`     --- slow monotone ramp (no single extreme hour).
* :class:`TemporarySpike`   --- short bump that reverts (over-reaction trap).
"""

from __future__ import annotations

import numpy as np

#: Baseline per-unit rates: a small high-acuity unit and a large general unit.
DEFAULT_BASE_RATE = np.array([2.0, 8.0])
#: A composition shift: high-acuity doubles, general halves (total 10 to 8).
COMPOSITION_MULT = np.array([2.0, 0.5])
#: A pure volume surge: both units rise (total up ~80%).
VOLUME_MULT = np.array([2.0, 1.8])


class Regime:
    """A time-varying per-unit arrival rate ``lambda(t)``.

    Parameters
    ----------
    base_rate : baseline per-unit arrival rates (arrivals/hour).
    mult : per-unit multiplier applied to ``base_rate`` during the deviation.
    name : label used in result tables.
    """

    def __init__(self, base_rate=DEFAULT_BASE_RATE, mult=None, name="regime"):
        self.base_rate = np.asarray(base_rate, dtype=float).copy()
        self.mult = (
            np.ones_like(self.base_rate) if mult is None
            else np.asarray(mult, dtype=float).copy()
        )
        if self.mult.shape != self.base_rate.shape:
            raise ValueError("mult and base_rate must have the same shape")
        self.name = name

    def rate(self, t: float) -> np.ndarray:
        return self.base_rate.copy()

    @property
    def max_rate(self) -> np.ndarray:
        """Per-unit rate upper bound, used by thinning-based sampling."""
        return np.maximum(self.base_rate, self.base_rate * self.mult)

    @property
    def surge_window(self) -> tuple[float, float] | None:
        """(start, end) of the decision-relevant deviation, for metrics."""
        return None


class StableDemand(Regime):
    """No change: the specificity and false-alarm control."""

    def __init__(self, base_rate=DEFAULT_BASE_RATE, name="stable"):
        super().__init__(base_rate, np.ones_like(np.asarray(base_rate, float)),
                         name)


class SuddenStep(Regime):
    """Rates multiply by ``mult`` at ``t0`` and stay there."""

    def __init__(self, base_rate=DEFAULT_BASE_RATE, mult=COMPOSITION_MULT,
                 t0=24.0, name="sudden"):
        super().__init__(base_rate, mult, name)
        self.t0 = float(t0)

    def rate(self, t: float) -> np.ndarray:
        m = self.mult if t >= self.t0 else np.ones_like(self.mult)
        return self.base_rate * m

    @property
    def surge_window(self):
        return (self.t0, np.inf)


class GradualDrift(Regime):
    """Rates ramp linearly from base to ``base*mult`` over ``dur`` hours."""

    def __init__(self, base_rate=DEFAULT_BASE_RATE, mult=COMPOSITION_MULT,
                 t0=12.0, dur=36.0, name="gradual"):
        super().__init__(base_rate, mult, name)
        self.t0 = float(t0)
        self.dur = float(dur)

    def rate(self, t: float) -> np.ndarray:
        if t <= self.t0:
            return self.base_rate.copy()
        frac = min(1.0, (t - self.t0) / self.dur)
        return self.base_rate * (1.0 + (self.mult - 1.0) * frac)

    @property
    def surge_window(self):
        return (self.t0, self.t0 + self.dur)


class TemporarySpike(Regime):
    """Rates multiply by ``mult`` on ``[t0, t0+dur)`` then revert.

    The over-reaction trap: a policy that reallocates into the spike must pay
    switching cost *twice* (in and out) for a deviation that does not persist.
    """

    def __init__(self, base_rate=DEFAULT_BASE_RATE, mult=COMPOSITION_MULT,
                 t0=24.0, dur=6.0, name="spike"):
        super().__init__(base_rate, mult, name)
        self.t0 = float(t0)
        self.dur = float(dur)

    def rate(self, t: float) -> np.ndarray:
        if self.t0 <= t < self.t0 + self.dur:
            return self.base_rate * self.mult
        return self.base_rate.copy()

    @property
    def surge_window(self):
        return (self.t0, self.t0 + self.dur)


def loads_at(regime: Regime, t: float, mean_service: np.ndarray) -> np.ndarray:
    """Offered load ``l_k(t) = lambda_k(t) * E[S_k]`` (Erlangs)."""
    return regime.rate(t) * np.asarray(mean_service, dtype=float)
