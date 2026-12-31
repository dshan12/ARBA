"""Steady-state comparisons for the bed reallocation study.

This module makes the study's central question precise. Write

    L(x; l) = sum_k w_k * l_k * B_erlang(l_k, x_k)                (per-hour loss)

for the weighted expected unmet-demand rate when the offered-load vector is
``l`` and the split is ``x`` (units: cost/hour). Then:

The break-even identity uses one feasible move to the optimum during a
constant-load episode. The clock-versus-alarm comparison adds assumptions on
lag and move frequency. Neither describes the simulator's pathwise costs.
"""

from __future__ import annotations

import numpy as np

from src.reallocation.allocation import expected_lost, optimal_split
from src.theory import poisson_cusum_delay_bound

# ---------------------------------------------------------------------------
# Per-hour loss and the misallocation penalty
# ---------------------------------------------------------------------------

def weighted_loss(loads: np.ndarray, x: np.ndarray, weights: np.ndarray) -> float:
    """``L(x; l) = sum_k w_k * expected_lost(l_k, x_k)`` (cost/hour).

    ``weights`` are **per-load** costs (``w_k`` in ``optimal_split``). To score
    blocked *patients* with heterogeneous service times, pass
    ``patient_alloc_weights(w, E[S])`` from :mod:`src.reallocation.allocation`.
    """
    loads = np.asarray(loads, dtype=float)
    x = np.asarray(x, dtype=int)
    weights = np.asarray(weights, dtype=float)
    return float(
        np.sum(weights * np.array(
            [expected_lost(loads[k], int(x[k])) for k in range(loads.size)]
        ))
    )


def misallocation_penalty(
    loads: np.ndarray, x_stale: np.ndarray, weights: np.ndarray
) -> float:
    """Extra weighted loss per hour from holding the stale split ``x_stale``.

    ``Delta = L(x_stale; l) - L(x*; l) >= 0`` where ``x*`` is the optimal
    split for ``loads``. Zero iff the stale split is already optimal.
    """
    x_star = optimal_split(loads, int(np.sum(x_stale)), weights)
    return max(0.0, weighted_loss(loads, x_stale, weights)
               - weighted_loss(loads, x_star, weights))


# ---------------------------------------------------------------------------
# Proposition 1-2: optimal static split (marginal allocation)
# ---------------------------------------------------------------------------

def proposition_optimal_split(loads, B, weights):
    """Readable restatement of Proposition 2 (greedy is exactly optimal).

    ``f_k(x) = w_k * l_k * B_erlang(l_k, x)`` is convex and non-increasing in
    ``x``, so marginal loss reductions are non-increasing; the greedy
    marginal-allocation rule yields a global minimizer of the separable
    convex program. This helper just documents the map used in the code.
    """
    return optimal_split(loads, B, weights)


# ---------------------------------------------------------------------------
# Proposition 3: adaptation gain vs a stale split
# ---------------------------------------------------------------------------

def fixed_vs_change_triggered(
    *,
    penalty_per_hour: float,
    shift_end: float,
    tau_star: float,
    delay: float,
    switch_cost: float,
    beds_moved: int,
) -> dict:
    """Compare Fixed against ChangeTriggered on one shift episode.

    Fixed accumulates ``penalty_per_hour`` for every hour of the deviation it
    fails to correct: ``(shift_end - tau_star) * penalty``.

    If the optimal split is reached within the episode, the triggered
    rule gathers the same penalty for ``delay`` hours (time to completed
    transfer) and pays a one-off switching cost::

        payoff = penalty * (shift_end - tau_star - delay)
                 - switch_cost * beds_moved.

    If the delay reaches the episode end, there is no transfer or saving.
    This steady-state calculation omits idle charges, partial moves, an
    estimated target that differs from the optimum, and any return move.
    """
    duration = max(0.0, shift_end - tau_star)
    lag = max(0.0, delay)
    fixed_loss = penalty_per_hour * duration
    ct_residual = penalty_per_hour * min(lag, duration)
    ct_switch = switch_cost * beds_moved if lag < duration else 0.0
    ct_loss = ct_residual + ct_switch
    gain = fixed_loss - ct_loss
    horizon_needed = (
        lag + (switch_cost * beds_moved / penalty_per_hour)
        if penalty_per_hour > 0 else np.inf
    )
    return {
        "fixed_loss": float(fixed_loss),
        "change_triggered_loss": float(ct_loss),
        "gain": float(gain),
        "break_even_deviation_hours": float(horizon_needed),
        "pays": bool(gain > 0),
    }


# ---------------------------------------------------------------------------
# Proposition 4: the price of a false alarm
# ---------------------------------------------------------------------------

def false_alarm_cost(
    *,
    switch_cost: float,
    beds_moved: int,
    arl0: float,
    horizon: float,
    misallocation_after_react: float = 0.0,
) -> dict:
    """Approximate false-alarm switching cost using a long-run alarm rate.

    ``horizon / arl0`` approximates the count under a renewal model; it is
    not an exact finite-horizon expectation. Each alarm is assumed to move
    the same number of beds. The legacy ``misallocation_after_react`` argument
    does not contribute to this switching-cost calculation.
    """
    n_false = horizon / arl0 if arl0 > 0 else np.inf
    per = switch_cost * beds_moved
    return {
        "expected_false_alarms": float(n_false),
        "expected_false_alarm_cost": float(n_false * per),
        "per_alarm_switching_cost": float(per),
    }


# ---------------------------------------------------------------------------
# The crossover: change-triggered vs periodic
# ---------------------------------------------------------------------------

def ct_vs_periodic(
    *,
    period: float,
    arl0: float,
    penalty_per_hour: float,
    detection_delay: float,
    switch_cost: float,
    beds_moved: int,
    horizon: float,
) -> dict:
    """Compare idealized delay and switching costs with periodic review.

    This approximation assumes a common, fixed transfer size per review or
    alarm, uniform shift phase, and a long-run alarm rate of ``1/arl0``.
    The simulator can revisit a split without moving beds and can incur
    occupancy-dependent delays, so the result is not a policy guarantee.

    Two competing costs:

    * Periodic pays a revision every ``period`` hours regardless of need:
      ``periodic_switch = (horizon / period) * switch_cost * beds_moved``.
    * Change-triggered pays revisions only on real or false triggers, but
      lags by ``detection_delay`` on a genuine shift:
      ``ct_switch = (horizon / ARL0) * switch_cost * beds_moved`` plus
      ``detection_delay * penalty_per_hour``.

    Change-triggered wins iff

        (horizon/ARL0)*c < (horizon/period)*c + (delay_star - delay)*penalty

    on a shift episode, and always wins on flat demand when ``ARL0 > period``.
    The function returns both legs and the verdict for the *shift* case.
    """
    per = switch_cost * beds_moved
    periodic_switch = (horizon / period) * per
    ct_switch = (horizon / arl0) * per
    # On a genuine shift, periodic also detects it at its own granularity:
    # its expected lag is period/2 (uniform phase).
    periodic_delay = period / 2.0
    ct_loss = ct_switch + detection_delay * penalty_per_hour
    periodic_loss = periodic_switch + periodic_delay * penalty_per_hour
    return {
        "periodic_loss": float(periodic_loss),
        "change_triggered_loss": float(ct_loss),
        "change_triggered_wins": bool(ct_loss < periodic_loss),
        "switch_saving_ct_vs_periodic": float(periodic_switch - ct_switch),
        "delay_penalty_ct_vs_periodic": float(
            (detection_delay - periodic_delay) * penalty_per_hour
        ),
    }


# ---------------------------------------------------------------------------
# Matched Poisson detection-delay bound
# ---------------------------------------------------------------------------

def detection_delay_bound(h: float, lambda_0: float, lambda_1: float) -> float:
    """Matched one-sided Poisson upshift bound; not a transfer-delay bound."""
    return poisson_cusum_delay_bound(h, lambda_0, lambda_1)


def when_adaptation_pays(
    *,
    loads_stale: np.ndarray,
    loads_new: np.ndarray,
    B: int,
    weights: np.ndarray,
    shift_duration: float,
    detection_delay: float,
    switch_cost: float,
) -> dict:
    """End-to-end verdict on one shift episode, from the load vectors.

    Bundles Propositions 3--4: computes the per-hour misallocation penalty at
    the new loads under the stale split, then applies
    :func:`fixed_vs_change_triggered`. ``pays`` is the honest answer to
    "does detecting the change before reallocating help here?" for the given
    episode geometry.
    """
    x_stale = optimal_split(loads_stale, B, weights)
    x_star = optimal_split(loads_new, B, weights)
    penalty = misallocation_penalty(loads_new, x_stale, weights)
    beds_moved = int(np.maximum(x_star - x_stale, 0).sum())
    verdict = fixed_vs_change_triggered(
        penalty_per_hour=penalty,
        shift_end=shift_duration,
        tau_star=0.0,
        delay=detection_delay,
        switch_cost=switch_cost,
        beds_moved=beds_moved,
    )
    verdict.update({
        "penalty_per_hour": float(penalty),
        "beds_moved": beds_moved,
        "x_stale": x_stale.tolist(),
        "x_star": x_star.tolist(),
    })
    return verdict
