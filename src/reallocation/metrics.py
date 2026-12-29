"""Outcome metrics for the reallocation study.

The three quantities the study is about --- and the reason they are reported
separately as well as in one composite --- are:

* **unmet demand**  : arrivals that found no free bed in their unit. Weighted
  by clinical severity ``w_k`` it is ``sum_k w_k * unmet_k`` (service failure).
* **unused capacity**: empty beds, ``B*T - occupied_bed_hours`` (resource
  waste). Reported in bed-hours and as a fraction of capacity.
* **adjustment cost**: ``c_switch * beds_moved`` --- the price of reallocating.

A stale split can raise *both* unmet demand *and* unused capacity at once
(the starved unit blocks while the over-provisioned unit sits idle). That
co-movement is the signal that allocation timing matters.

The scalar composite ``total_cost`` charges each outcome at an explicit price
(``unmet_price``, ``idle_price``, and ``switching_cost``). The prices are a
policy choice by construction: the study's point is that the *ranking* of
policies can flip with the prices, so every headline number is shown both
disaggregated and at the default prices.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass
class RunMetrics:
    """Realized outcomes of one policy run."""

    # --- unmet demand ---
    unmet_count: int
    unmet_weighted: float
    unmet_rate: float  # unmet_count / total_arrivals
    n_arrivals: int
    served_count: int
    # --- unused capacity ---
    idle_bed_hours: float
    idle_fraction: float  # idle_bed_hours / (B * T)
    # --- adjustment cost ---
    beds_moved: int
    n_moves: int
    switching_cost: float
    # --- composite ---
    total_cost: float
    # --- provenance ---
    unmet_by_unit: list[int]

    def to_dict(self) -> dict:
        return asdict(self)


def compute_metrics(
    *,
    served: np.ndarray,
    unmet: np.ndarray,
    occupied_time: float,
    beds_moved: int,
    n_moves: int,
    total_arrivals: int,
    B: int,
    horizon: float,
    weights: np.ndarray,
    switching_cost: float,
    idle_price: float = 1.0,
    unmet_price: float = 1.0,
) -> RunMetrics:
    """Assemble :class:`RunMetrics` from raw simulator counters.

    ``occupied_time`` is the integrated busy-bed-hours actually used (service
    truncated at the horizon), so idle bed-hours is the complement
    ``B*T - occupied_time`` --- empty beds, whether idle by slack or by a
    misallocation that left one unit starved.
    """
    served = np.asarray(served, dtype=int)
    unmet = np.asarray(unmet, dtype=int)
    weights = np.asarray(weights, dtype=float)

    unmet_weighted = float(np.dot(weights, unmet))
    idle_bed_hours = max(0.0, float(B) * float(horizon) - float(occupied_time))
    cap_hours = float(B) * float(horizon)
    switch_total = float(switching_cost) * float(beds_moved)
    total_cost = (
        unmet_price * unmet_weighted
        + idle_price * idle_bed_hours
        + switch_total
    )
    return RunMetrics(
        unmet_count=int(unmet.sum()),
        unmet_weighted=unmet_weighted,
        unmet_rate=(float(unmet.sum()) / total_arrivals)
        if total_arrivals > 0
        else 0.0,
        n_arrivals=int(total_arrivals),
        served_count=int(served.sum()),
        idle_bed_hours=idle_bed_hours,
        idle_fraction=(idle_bed_hours / cap_hours) if cap_hours > 0 else 0.0,
        beds_moved=int(beds_moved),
        n_moves=int(n_moves),
        switching_cost=switch_total,
        total_cost=total_cost,
        unmet_by_unit=[int(u) for u in unmet],
    )
