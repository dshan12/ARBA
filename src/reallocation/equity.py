"""Equity- and uncertainty-aware allocation for the reallocation study.

Motivation: Sun et al. (2023, *Production and Operations Management* 32(11))
show, for anesthesiologist scheduling, that equity should be **inside the
optimisation** rather than scored afterwards, that a sum-of-absolute-deviations
(SAD) equity functional gives the best runtime/quality trade-off, and that
demand uncertainty is best handled with CVaR constraints inside an
:math:`\\varepsilon`-constraint frontier. This module applies those three ideas
to the shared-bed allocation problem:

* the baseline split minimises weighted blocked patients
  (:func:`src.reallocation.allocation.optimal_split`);
* :func:`best_split` solves the same problem with an **equity cap**
  ``equity(x) <= epsilon`` and, optionally, a **CVaR objective** over a set of
  load scenarios (minimising the tail loss is the allocation analogue of the
  paper's CVaR-constrained shift design);
* :func:`efficiency_equity_frontier` and :func:`pareto_frontier` trace the
  resulting efficiency/equity frontier.

Equity is measured on the *per-unit blocked-patient rate*
``u_k = lambda_k * B_erlang(l_k, x_k)`` (patients/hour), or on the scale-free
blocking probabilities ``b_k = B_erlang(l_k, x_k)``. Three functionals are
provided, mirroring the three forms compared by Sun et al.:

``"sad"``
    ``sum_k |z_k - mean(z)|`` -- the paper's recommended form, where ``z`` is
    ``b`` (default, ``normalize=True``) or ``u`` (``normalize=False``).
``"range"``
    ``max_k z_k - min_k z_k`` -- the disparity between the best- and
    worst-off unit.
``"max"``
    ``max_k z_k`` -- a Rawlsian ``min-max`` objective.

The solver is exact for the small number of units in this study (it enumerates
the integer compositions of ``B``). The enumeration is guarded so a large
instance fails loudly instead of hanging; when the candidate count exceeds the
cap, use the efficiency-only :func:`optimal_split` (an exact separable-convex
solver).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from src.reallocation.allocation import erlang_b, expected_lost, optimal_split

#: Numerical tolerance for the equity cap (probabilities/rates are O(1)).
_TOL = 1e-9
#: Refuse to enumerate more candidate splits than this.
_MAX_ENUMERATIONS = 200_000


# ---------------------------------------------------------------------------
# Outcome primitives
# ---------------------------------------------------------------------------

def unit_blocking(
    loads: np.ndarray,
    x: np.ndarray,
    mean_service: np.ndarray,
) -> np.ndarray:
    """Per-unit blocked-patient rate ``lambda_k * B_erlang(l_k, x_k)``.

    This is the *unweighted* service failure at each unit, in patients/hour.
    It is the natural workload/equity analogue of the provider workloads in
    Sun et al. (2023): a unit that turns away more patients carries more of
    the unmet burden.
    """
    loads = np.asarray(loads, dtype=float).ravel()
    x = np.asarray(x, dtype=int).ravel()
    ms = np.asarray(mean_service, dtype=float).ravel()
    if loads.size != x.size or loads.size != ms.size:
        raise ValueError("loads, x, and mean_service must have the same size")
    lam = loads / np.maximum(ms, 1e-12)
    b = np.array(
        [erlang_b(loads[k], int(x[k])) for k in range(loads.size)], dtype=float
    )
    return lam * b


def unit_blocking_prob(loads: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Per-unit blocking probability ``B_erlang(l_k, x_k)``."""
    loads = np.asarray(loads, dtype=float).ravel()
    x = np.asarray(x, dtype=int).ravel()
    if loads.size != x.size:
        raise ValueError("loads and x must have the same size")
    return np.array(
        [erlang_b(loads[k], int(x[k])) for k in range(loads.size)], dtype=float
    )


def total_blocking(
    loads: np.ndarray,
    x: np.ndarray,
    alloc_weights: np.ndarray,
) -> float:
    """Weighted blocked-patient rate ``sum_k a_k * l_k * B_erlang(l_k, x_k)``.

    ``alloc_weights`` are **per-load** weights, i.e. ``patient_weight /
    E[S_k]`` (see :func:`src.reallocation.allocation.patient_alloc_weights`),
    so the value is blocked *patients*/hour, matching the study objective.
    """
    loads = np.asarray(loads, dtype=float).ravel()
    x = np.asarray(x, dtype=int).ravel()
    w = np.asarray(alloc_weights, dtype=float).ravel()
    if not (loads.size == x.size == w.size):
        raise ValueError("loads, x, and alloc_weights must have the same size")
    return float(
        np.sum(
            [w[k] * expected_lost(loads[k], int(x[k]))
             for k in range(loads.size)]
        )
    )


def equity_metric(
    loads: np.ndarray,
    x: np.ndarray,
    mean_service: np.ndarray,
    *,
    kind: str = "sad",
    normalize: bool = True,
) -> float:
    """Dispersion of the per-unit unmet burden.

    Parameters
    ----------
    kind : ``"sad"`` (sum of absolute deviations), ``"range"``
        (max minus min), or ``"max"`` (worst-off unit).
    normalize : if True (default), measure the *blocking probability* at each
        unit, which is scale-free; if False, measure the blocked-patient rate
        ``lambda_k B_erlang`` (patients/hour), which treats a small and a large
        unit as carrying absolute burdens. Sun et al.'s workload objective is
        the absolute form; the probability form is the fairer comparison when
        unit sizes differ, which is the case here (2 vs 8 arrivals/hour).
    """
    if normalize:
        u = unit_blocking_prob(loads, x)
    else:
        u = unit_blocking(loads, x, mean_service)
    if u.size == 0:
        return 0.0
    if kind == "sad":
        return float(np.abs(u - u.mean()).sum())
    if kind == "range":
        return float(u.max() - u.min())
    if kind == "max":
        return float(u.max())
    raise ValueError(f"unknown equity kind {kind!r}; use 'sad', 'range', or 'max'")


# ---------------------------------------------------------------------------
# Empirical CVaR
# ---------------------------------------------------------------------------

def empirical_cvar(values: np.ndarray, alpha: float = 0.9) -> float:
    """Empirical CVaR at level ``alpha`` (mean of the worst ``1-alpha`` tail).

    For a finite sample of ``n`` scenarios this is the average of the
    ``ceil((1-alpha) * n)`` largest values. It is the sample analogue of
    ``CVaR_alpha(L) = E[L | L >= VaR_alpha(L)]`` and is coherent and convex in
    the allocation when each scenario loss is convex.
    """
    v = np.sort(np.asarray(values, dtype=float).ravel())
    if v.size == 0:
        raise ValueError("values must be non-empty")
    if not (0.0 <= alpha < 1.0):
        raise ValueError(f"alpha must be in [0, 1), got {alpha}")
    tail = max(1, int(math.ceil((1.0 - alpha) * v.size - 1e-12)))
    return float(v[-tail:].mean())


# ---------------------------------------------------------------------------
# Exact enumeration of integer splits
# ---------------------------------------------------------------------------

def _compositions(total: int, parts: int):
    """Yield every non-negative integer vector of length ``parts`` summing to
    ``total`` (lexicographic order)."""
    if parts == 1:
        yield (total,)
        return
    for i in range(total + 1):
        for rest in _compositions(total - i, parts - 1):
            yield (i,) + rest


def _n_compositions(total: int, parts: int) -> int:
    return math.comb(total + parts - 1, parts - 1)


@dataclass(frozen=True)
class SplitResult:
    """One candidate split and its efficiency/equity/robustness scores."""

    x: np.ndarray
    objective: float  # expected or CVaR weighted blocking (what we minimise)
    efficiency: float  # weighted blocking at the reference loads
    equity: float  # equity metric at the reference loads
    feasible: bool  # equity <= epsilon
    epsilon: float

    def to_dict(self) -> dict:
        return {
            "split": [int(v) for v in self.x],
            "objective": round(float(self.objective), 6),
            "efficiency": round(float(self.efficiency), 6),
            "equity": round(float(self.equity), 6),
            "feasible": bool(self.feasible),
            "epsilon": float(self.epsilon),
        }


def best_split(
    loads: np.ndarray,
    B: int,
    alloc_weights: np.ndarray,
    mean_service: np.ndarray,
    *,
    epsilon: float = np.inf,
    kind: str = "sad",
    normalize: bool = True,
    scenarios: np.ndarray | None = None,
    alpha: float = 0.9,
) -> SplitResult:
    """Solve the equity-constrained (and optionally CVaR-robust) split.

    Minimise

    * expected weighted blocked patients at ``loads`` when ``scenarios`` is
      ``None``, or
    * ``CVaR_alpha`` of the scenario losses when ``scenarios`` (shape
      ``(S, K)``) is supplied,

    subject to ``equity_metric(loads, x) <= epsilon`` and ``sum_k x_k = B``.

    If the cap is infeasible, returns the most equitable split found and marks
    it ``feasible=False`` -- never a silent violation.

    Notes
    -----
    Enumeration is exact and is used for the small ``K`` of this study. The
    number of compositions is ``C(B+K-1, K-1)``; instances above
    :data:`_MAX_ENUMERATIONS` raise ``ValueError`` rather than silently falling
    back to an unverified heuristic.
    """
    loads = np.asarray(loads, dtype=float).ravel()
    K = loads.size
    B = int(B)
    alloc_weights = np.asarray(alloc_weights, dtype=float).ravel()
    mean_service = np.asarray(mean_service, dtype=float).ravel()
    if K == 0:
        raise ValueError("loads must be non-empty")
    if alloc_weights.size != K or mean_service.size != K:
        raise ValueError("alloc_weights and mean_service must match loads")
    if B < 0:
        raise ValueError(f"B must be >= 0, got {B}")
    if np.any(loads < 0):
        raise ValueError("loads must be non-negative")
    if epsilon < 0:
        raise ValueError("epsilon must be >= 0")
    if scenarios is not None:
        scenarios = np.asarray(scenarios, dtype=float)
        if scenarios.ndim != 2 or scenarios.shape[1] != K:
            raise ValueError(
                f"scenarios must have shape (S, {K}), got {scenarios.shape}"
            )
        if np.any(scenarios < 0):
            raise ValueError("scenario loads must be non-negative")

    n_candidates = _n_compositions(B, K)
    if n_candidates > _MAX_ENUMERATIONS:
        raise ValueError(
            f"{n_candidates} candidate splits exceeds the enumeration cap "
            f"({_MAX_ENUMERATIONS}); use optimal_split for this instance"
        )

    best_feasible: tuple[tuple[float, float, tuple], SplitResult] | None = None
    best_any: tuple[tuple[float, float, tuple], SplitResult] | None = None

    for comp in _compositions(B, K):
        x = np.asarray(comp, dtype=int)
        eff = total_blocking(loads, x, alloc_weights)
        eq = equity_metric(loads, x, mean_service, kind=kind,
                           normalize=normalize)
        if scenarios is None:
            obj = eff
        else:
            losses = np.array(
                [total_blocking(ls, x, alloc_weights) for ls in scenarios],
                dtype=float,
            )
            obj = empirical_cvar(losses, alpha)
        feasible = bool(eq <= epsilon + _TOL)
        res = SplitResult(
            x=x, objective=float(obj), efficiency=float(eff),
            equity=float(eq), feasible=feasible, epsilon=float(epsilon),
        )
        # Deterministic tie-break: objective, then efficiency, then split.
        key = (float(obj), float(eff), comp)
        if best_any is None or key < best_any[0]:
            best_any = (key, res)
        if feasible:
            if best_feasible is None or key < best_feasible[0]:
                best_feasible = (key, res)

    if best_feasible is not None:
        return best_feasible[1]

    # No split satisfies the cap: return the most equitable one, flagged.
    assert best_any is not None
    most_equitable = min(
        (
            (equity_metric(loads, np.asarray(c, int), mean_service,
                          kind=kind, normalize=normalize), c)
            for c in _compositions(B, K)
        ),
        key=lambda t: (t[0], t[1]),
    )
    x = np.asarray(most_equitable[1], dtype=int)
    return SplitResult(
        x=x,
        objective=total_blocking(loads, x, alloc_weights),
        efficiency=total_blocking(loads, x, alloc_weights),
        equity=float(most_equitable[0]),
        feasible=False,
        epsilon=float(epsilon),
    )


# ---------------------------------------------------------------------------
# Convenience wrappers
# ---------------------------------------------------------------------------

def equity_constrained_split(
    loads: np.ndarray,
    B: int,
    alloc_weights: np.ndarray,
    mean_service: np.ndarray,
    epsilon: float,
    *,
    kind: str = "sad",
    normalize: bool = True,
) -> np.ndarray:
    """Efficiency-optimal split subject to ``equity <= epsilon``."""
    return best_split(
        loads, B, alloc_weights, mean_service,
        epsilon=epsilon, kind=kind, normalize=normalize,
    ).x


def cvar_robust_split(
    load_scenarios: np.ndarray,
    B: int,
    alloc_weights: np.ndarray,
    mean_service: np.ndarray,
    *,
    alpha: float = 0.9,
    reference: np.ndarray | None = None,
) -> np.ndarray:
    """Split minimising ``CVaR_alpha`` of the weighted loss over scenarios.

    ``reference`` is the load vector used for the (unconstrained) equity
    report; it defaults to the scenario mean. The optimisation itself only
    uses the scenario tail.
    """
    scen = np.asarray(load_scenarios, dtype=float)
    if scen.ndim != 2:
        raise ValueError("load_scenarios must be 2-D (S, K)")
    ref = scen.mean(axis=0) if reference is None else np.asarray(
        reference, dtype=float
    )
    return best_split(
        ref, B, alloc_weights, mean_service,
        scenarios=scen, alpha=alpha,
    ).x


def equity_cvar_split(
    load_scenarios: np.ndarray,
    B: int,
    alloc_weights: np.ndarray,
    mean_service: np.ndarray,
    *,
    alpha: float = 0.9,
    epsilon: float = np.inf,
    kind: str = "sad",
    normalize: bool = True,
    reference: np.ndarray | None = None,
) -> np.ndarray:
    """CVaR-robust split that also satisfies ``equity <= epsilon``."""
    scen = np.asarray(load_scenarios, dtype=float)
    if scen.ndim != 2:
        raise ValueError("load_scenarios must be 2-D (S, K)")
    ref = scen.mean(axis=0) if reference is None else np.asarray(
        reference, dtype=float
    )
    return best_split(
        ref, B, alloc_weights, mean_service,
        epsilon=epsilon, kind=kind, normalize=normalize,
        scenarios=scen, alpha=alpha,
    ).x


def efficiency_equity_frontier(
    loads: np.ndarray,
    B: int,
    alloc_weights: np.ndarray,
    mean_service: np.ndarray,
    epsilons: np.ndarray | list[float],
    *,
    kind: str = "sad",
    normalize: bool = True,
) -> list[dict]:
    """Trace the efficiency/equity frontier over a grid of caps.

    Returns one dict per ``epsilon`` with the split, weighted blocked rate,
    equity metric, and whether the cap was binding/feasible. The efficiency
    scale is blocked patients/hour (the study's objective); the equity scale
    is the chosen functional.
    """
    rows: list[dict] = []
    for eps in epsilons:
        res = best_split(
            loads, B, alloc_weights, mean_service,
            epsilon=float(eps), kind=kind, normalize=normalize,
        )
        row = res.to_dict()
        row["epsilon"] = float(eps)
        rows.append(row)
    return rows


def pareto_frontier(
    loads: np.ndarray,
    B: int,
    alloc_weights: np.ndarray,
    mean_service: np.ndarray,
    *,
    kind: str = "sad",
    normalize: bool = True,
) -> list[dict]:
    """Exact nondominated ``(equity, efficiency)`` frontier.

    Enumerates every integer split and keeps the lower envelope: a split is
    kept iff no other split has both weakly lower equity and weakly lower
    weighted blocking (with at least one strict improvement). Rows are sorted
    from most equitable to most efficient. This is the exact frontier that an
    :math:`\\varepsilon`-constraint sweep approximates, and it makes the
    price of equity directly readable.
    """
    loads = np.asarray(loads, dtype=float).ravel()
    K = loads.size
    B = int(B)
    alloc_weights = np.asarray(alloc_weights, dtype=float).ravel()
    mean_service = np.asarray(mean_service, dtype=float).ravel()
    if K == 0:
        raise ValueError("loads must be non-empty")
    if alloc_weights.size != K or mean_service.size != K:
        raise ValueError("alloc_weights and mean_service must match loads")
    if B < 0:
        raise ValueError(f"B must be >= 0, got {B}")
    if np.any(loads < 0):
        raise ValueError("loads must be non-negative")
    n_candidates = _n_compositions(B, K)
    if n_candidates > _MAX_ENUMERATIONS:
        raise ValueError(
            f"{n_candidates} candidate splits exceeds the enumeration cap "
            f"({_MAX_ENUMERATIONS}); use optimal_split for this instance"
        )

    points: list[tuple[float, float, tuple]] = []
    for comp in _compositions(B, K):
        x = np.asarray(comp, dtype=int)
        points.append((
            equity_metric(loads, x, mean_service, kind=kind,
                          normalize=normalize),
            total_blocking(loads, x, alloc_weights),
            comp,
        ))
    points.sort(key=lambda p: (p[0], p[1], p[2]))

    frontier: list[dict] = []
    best_eff = np.inf
    for eq, eff, comp in points:
        if eff < best_eff - _TOL:
            best_eff = eff
            frontier.append({
                "split": [int(v) for v in comp],
                "equity": round(float(eq), 8),
                "efficiency": round(float(eff), 8),
                "x": np.asarray(comp, dtype=int),
            })
    return frontier


def make_allocator(
    *,
    epsilon: float = np.inf,
    epsilon_fraction: float | None = None,
    kind: str = "sad",
    normalize: bool = True,
    scenarios: np.ndarray | None = None,
    alpha: float = 0.9,
):
    """Return an ``allocator(loads, B, alloc_weights, mean_service) -> x``.

    The signature matches the optional ``allocator`` hook on
    :class:`src.reallocation.policies.AllocationPolicy`, so an equity- or
    CVaR-aware split can be dropped into any reallocation policy without
    changing its timing logic.

    ``epsilon_fraction`` makes the cap scale-free: at each call the allocator
    first computes the efficiency-only split, reads its equity value ``e0``,
    and imposes ``equity <= epsilon_fraction * e0``. ``1.0`` therefore
    reproduces the efficiency split and ``0.5`` asks for half the disparity of
    the efficiency benchmark, whatever the load level. If both ``epsilon`` and
    ``epsilon_fraction`` are given, the tighter cap wins.
    """
    def allocator(loads, B, alloc_weights, mean_service) -> np.ndarray:
        cap = float(epsilon)
        if epsilon_fraction is not None:
            x_eff = optimal_split(loads, B, alloc_weights)
            e0 = equity_metric(loads, x_eff, mean_service,
                               kind=kind, normalize=normalize)
            cap = min(cap, float(epsilon_fraction) * e0)
        scen = None
        if scenarios is not None:
            # Re-anchor the scenario set on the current load estimate: keep
            # the scenario *shape* but scale it so its mean equals ``loads``.
            scen = np.asarray(scenarios, dtype=float)
            mean = scen.mean(axis=0)
            scale = np.divide(
                np.asarray(loads, dtype=float), mean,
                out=np.ones_like(mean), where=mean > 0,
            )
            scen = scen * scale
        return best_split(
            loads, B, alloc_weights, mean_service,
            epsilon=cap, kind=kind, normalize=normalize,
            scenarios=scen, alpha=alpha,
        ).x

    return allocator
