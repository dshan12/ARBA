"""Allocation primitives: Erlang loss, optimal split, feasibility.

Everything here is pure (no simulation state) and unit-tested in
``tests/test_reallocation.py``.

Notation
--------
K            number of units (service lines)
B            total beds in the pool (fixed; ``sum_k x_k <= B``)
x            integer allocation vector, ``x_k >= 0``
l_k          offered load of unit k, ``l_k = lambda_k * E[S_k]`` (Erlangs)
w_k          weight on unmet demand at unit k (clinical cost of a block)
B_erlang     Erlang-B blocking probability of an ``M/M/c/c`` unit
"""

from __future__ import annotations

import numpy as np


def erlang_b(load: float, servers: int) -> float:
    """Erlang-B blocking probability ``B_erlang(load, servers)``.

    Probability that an ``M/M/servers/servers`` loss system with offered load
    ``load`` finds all servers busy. Computed by the numerically stable
    backward recursion

        B(0) = 1,   B(n) = load * B(n-1) / (n + load * B(n-1)),

    which avoids the factorial overflow of the textbook ratio form.

    Edge cases: ``servers <= 0`` -> 1.0 (no server blocks everything);
    ``load <= 0`` -> 0.0 (no demand is never blocked).
    """
    if servers <= 0:
        return 1.0
    if load <= 0.0:
        return 0.0
    b = 1.0
    for n in range(1, servers + 1):
        b = (load * b) / (n + load * b)
    return float(b)


def expected_lost(load: float, servers: int) -> float:
    """Expected lost (unmet) demand rate: ``load * B_erlang(load, servers)``.

    This is lost offered load (bed-hours per hour). Divide by mean service
    time to obtain blocked patients per hour.
    """
    return float(load) * erlang_b(float(load), int(servers))


def patient_alloc_weights(
    weights: np.ndarray, mean_service: np.ndarray
) -> np.ndarray:
    """Convert patient weights ``w_k`` to per-load weights ``w_k / E[S_k]``.

    ``optimal_split`` minimizes ``sum w_k * l_k * B_erlang``; with
    ``l_k = lambda_k * E[S_k]`` this equals the blocked-patient-rate objective
    ``sum w_k * lambda_k * B_erlang`` only when the weights are divided by the
    mean service times. Use this whenever service times are heterogeneous and
    the quantity of interest is blocked patients (not lost bed-hours).
    """
    return np.asarray(weights, dtype=float) / np.maximum(
        np.asarray(mean_service, dtype=float), 1e-12
    )


def optimal_split(
    loads: np.ndarray,
    B: int,
    weights: np.ndarray | None = None,
) -> np.ndarray:
    """Optimal integer bed split minimizing total weighted expected loss.

    Solves

        min_{x >= 0, sum x = B}  sum_k w_k * l_k * B_erlang(l_k, x_k).

    ``w_k`` is a **cost per unit of offered load**. To minimize expected
    blocked *patients* when service times differ across units, pass
    ``w_k / E[S_k]`` (see :func:`patient_alloc_weights`), because the blocked
    patient rate is ``lambda_k * B_erlang = (l_k / E[S_k]) * B_erlang``.

    ``f_k(x) = w_k * expected_lost(l_k, x)`` is convex and non-increasing in
    ``x`` (Erlang-B is convex decreasing in servers), so the objective is a
    separable convex integer program. Greedy marginal allocation --- give each
    successive bed to the unit with the largest marginal loss reduction
    ``f_k(x_k) - f_k(x_k + 1)`` --- is therefore **exactly optimal** (this is
    the standard Fox--Glynn / marginal-allocation argument; see Proposition 2
    in ``theory.py``). Marginal gains are non-increasing, so the greedy choice
    is a matroid-free separable-convex optimum.

    Parameters
    ----------
    loads : (K,) offered loads l_k >= 0.
    B : total beds (> 0).
    weights : (K,) unmet weights w_k > 0; default all ones.

    Returns
    -------
    (K,) integer allocation summing exactly to ``B``.
    """
    loads = np.asarray(loads, dtype=float).ravel()
    K = loads.size
    if B < 0:
        raise ValueError(f"B must be >= 0, got {B}")
    if np.any(loads < 0):
        raise ValueError("loads must be non-negative")
    if weights is None:
        weights = np.ones(K, dtype=float)
    weights = np.asarray(weights, dtype=float).ravel()
    if weights.size != K:
        raise ValueError(f"weights size {weights.size} != loads size {K}")
    if np.any(weights <= 0):
        raise ValueError("weights must be positive")

    x = np.zeros(K, dtype=int)
    if B == 0:
        return x

    # Cache the current and next marginal loss so each of the B iterations is
    # O(K) without recomputing Erlang-B for every unit at every step.
    cur = weights * loads * np.array([erlang_b(loads[k], 0) for k in range(K)])
    nxt = np.array(
        [weights[k] * expected_lost(loads[k], 1) for k in range(K)]
    )
    for _ in range(B):
        gain = cur - nxt  # marginal loss reduction from one more bed
        k = int(np.argmax(gain))  # ties -> lowest index (deterministic)
        x[k] += 1
        cur[k] = nxt[k]
        nxt[k] = weights[k] * expected_lost(loads[k], x[k] + 1)
    return x


def _largest_remainder(weights: np.ndarray, total: int) -> np.ndarray:
    """Apportion ``total`` integer units across ``weights`` (largest remainder).

    Deterministic; sums exactly to ``total`` when ``total <= weights.sum()``.
    """
    w = np.asarray(weights, dtype=float)
    if total <= 0 or w.sum() <= 0:
        return np.zeros(w.size, dtype=int)
    total = int(min(total, int(np.floor(w.sum()))))
    raw = w / w.sum() * total
    base = np.floor(raw).astype(int)
    rem = total - int(base.sum())
    if rem > 0:
        order = np.argsort(-(raw - base), kind="stable")
        for i in order[:rem]:
            base[i] += 1
    return base


def apply_feasible_allocation(
    target: np.ndarray,
    occ: np.ndarray,
    B: int,
) -> np.ndarray:
    """Make ``target`` physically feasible given current occupancy.

    Two hard constraints:

    1. **No eviction.** A unit cannot drop below its occupied beds:
       ``x_k >= occ_k``. You cannot reclaim a bed someone is lying in.
    2. **Capacity.** ``sum_k x_k <= B`` (idle beds are allowed and are the
       "unused capacity" outcome).

    Beds are re-assigned with a largest-remainder rule on the unmet gaps
    ``max(target_k - occ_k, 0)``, so when the target wants more than the free
    pool allows, the shortfall is shared in proportion to desired growth.

    Returns the realized allocation vector ``x``.
    """
    target = np.asarray(target, dtype=int).ravel()
    occ = np.asarray(occ, dtype=int).ravel()
    if target.size != occ.size:
        raise ValueError("target and occ must have the same size")
    if np.any(occ < 0) or np.any(target < 0):
        raise ValueError("allocations and occupancies must be non-negative")

    x = occ.copy()  # keep occupied beds where they are
    free = int(B) - int(occ.sum())
    if free <= 0:
        return x
    gap = np.maximum(target - occ, 0)
    if gap.sum() == 0:
        return x
    extra = _largest_remainder(gap, free)
    return x + extra
