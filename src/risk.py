"""Tail-risk summaries for paired policy comparisons.

A mean improvement can hide a policy that occasionally does much worse. These
helpers report the average of the worst share of outcomes, so a comparison can
be read on its tail as well as its average (the CVaR lens of Sun et al., 2023).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

__all__ = ["empirical_cvar", "lower_tail_cvar"]


def empirical_cvar(values: Sequence[float], level: float = 0.8) -> float:
    """Mean of the worst ``1 - level`` share of ``values`` (upper tail).

    The estimate is the standard empirical CVaR: the average of the top
    ``(1 - level) * n`` observations, with the boundary observation weighted
    fractionally. It reduces to the sample maximum when the tail holds less
    than one observation.

    >>> empirical_cvar([1, 2, 3, 4], level=0.5)
    3.5
    """
    if not 0.0 < level < 1.0:
        raise ValueError(f"level must be in (0, 1), got {level}")
    if not values:
        raise ValueError("values must be non-empty")

    ordered = sorted((float(v) for v in values), reverse=True)
    if any(math.isnan(v) for v in ordered):
        raise ValueError("values must not contain NaN")

    tail = (1.0 - level) * len(ordered)
    whole = int(math.floor(tail))
    remainder = tail - whole

    total = math.fsum(ordered[:whole])
    if remainder > 0.0:
        total += remainder * ordered[whole]
    return total / tail


def lower_tail_cvar(values: Sequence[float], level: float = 0.8) -> float:
    """Mean of the worst ``1 - level`` share of ``values`` (lower tail).

    Use this when small values are bad, e.g. the per-replication saving of an
    adaptive policy: the answer is how much it still saves in its worst runs.
    """
    tail = -empirical_cvar([-float(v) for v in values], level=level)
    return tail + 0.0  # normalise -0.0 to 0.0 for a constant-zero sample
