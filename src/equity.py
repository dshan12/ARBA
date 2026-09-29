"""Multiobjective evaluation of ED policies: efficiency, equity, and the
counterfactual pricing of admission control.

Why this module exists
----------------------
The headline objective scalarizes everything into one number::

    C = sum_i w_i * wait_i,     w = {critical: 100, urgent: 10, routine: 1}

That single scalar is doing two incompatible jobs. It is an *efficiency*
measure (total weighted patient-hours of delay), and it is simultaneously
an *equity* rule (it declares a routine hour 100x cheaper than a critical
hour). The 100/10/1 vector is a political choice about who to count, not a
derived quantity, and a single scalar hides the fact that the adaptive
policy's entire measured gain comes from routine patients: the acuity
audit shows critical and urgent waits are *identical* between the static
robust and the adaptive policy in every scenario, because diversion only
ever touches routine arrivals.

The sharpest way to expose the dependence is an adversarial re-scoring.
Take the realized run and charge every diverted patient the wait they
*would have faced* had they been allowed to queue::

    C_opp = sum_{served} w_i * wait_i  +  sum_{diverted} w_i * cf_wait_i

Replacing the flat divert price ``c_divert`` by the counterfactual ED wait
``cf_wait_i`` removes the fast-track assumption that makes diversion look
free. If diversion is a genuine welfare gain, ``C_opp`` should still fall;
if it is largely a transfer of burden from the ED to the diverted
patient's alternative pathway, ``C_opp`` should barely move or get worse.
This module measures that, rather than asserting it.

The counterfactual is not directly observable: a diverted patient never
queues, so ``Patient.service_start`` is ``None`` and ``wait_time`` raises.
We therefore use the environment's **shadow diversion** mode
(``EDEnvironment(shadow_diversion=True)``), which replays each diverted
arrival into the ED queue as a zero-footprint ghost. The ghost consumes no
bed and never enters the policy's queue-length state, so the run's cost,
waits and diversion decisions are bit-identical to a non-shadow run (see
``tests/test_equity.py::test_shadow_mode_preserves_every_other_metric``);
only the ghost's own wait is new information. Ghosts are served only when
the ED is idle (free bed *and* no real patient queued), which makes the
measured wait a *lower bound* on the true counterfactual wait — the real
patient would also have queued behind everyone already waiting. Under the
saturation that triggers diversion, that bound is typically the horizon
itself, which is the honest answer: those patients would still be waiting.

Objective-dependence and the epsilon-constraint frontier
--------------------------------------------------------
The point of the module is to show the policy's ranking is *not*
objective-independent. We expose:

* :class:`EfficiencyObjective`  — minimize the existing 1/10/100 weighted
  wait. Reproduces ``SimulationRunner._compute_metrics`` exactly.
* :class:`EquityObjective`     — a maximin (Rawlsian) functional over the
  per-acuity mean waits, with Atkinson and generalized-entropy variants
  available. Minimized.
* :class:`OpportunityCostObjective` — the adversarial counterfactual
  pricing above. Minimized.

Sign convention
---------------
**Every objective in this module is a cost, so every one of them is
minimized** (``sense == -1``), including the equity objectives. That is
deliberate and it is the only self-consistent choice:

* the Rawlsian functional is the *minimax mean wait* — the wait of the
  worst-off acuity class. Less waiting is unambiguously better, so a
  maximin over waits is minimized. Reporting "equity" as a maximized wait
  would say that making the worst-off patients wait longer improves
  fairness, which is a sentence no one wants in a paper.
* Atkinson and the generalized-entropy/Thiel index are *inequality*
  indices: 0 means perfect equality, 1 (or the value for an unbounded
  distribution) means maximum inequality. Larger is worse for all of them.
  A "higher is more equitable" reading of an inequality index is a category
  error, and it would be the exact mirror image of the 1/10/1 weights'
  problem — silently inverting the sign of the very quantity the paper
  claims to be auditing.

Keeping one orientation across all three objectives is what lets the
Pareto bookkeeping and the epsilon-constraint frontier below be written
without a single sign flip.

:class:`MultiobjectiveScore` reports all three at once and flags whether
a run Pareto-dominates a supplied baseline.
:func:`epsilon_constraint_frontier` traces the efficiency/equity tradeoff
without a weight vector, which is the standard defensible way to present
a two-objective problem when no honest scalarization exists.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from src.patient import ACUITY_WEIGHTS, Acuity, Patient

__all__ = [
    "Objective",
    "EfficiencyObjective",
    "EquityObjective",
    "OpportunityCostObjective",
    "MultiobjectiveScore",
    "MissingCounterfactualError",
    "served_wait",
    "counterfactual_waits",
    "acuity_mean_waits",
    "maxmin_equity",
    "atkinson_equity",
    "generalized_entropy_equity",
    "score_run",
    "pareto_front",
    "epsilon_constraint_frontier",
    "policy_equity_report",
    "neutral_divert_cost",
]

#: Acuity order used everywhere in this module (most to least urgent).
ACUITY_ORDER: tuple[Acuity, ...] = (Acuity.CRITICAL, Acuity.URGENT, Acuity.ROUTINE)


class MissingCounterfactualError(RuntimeError):
    """Raised when an adversarial price is requested without shadow data."""


# ---------------------------------------------------------------------------
# Per-patient wait extraction
# ---------------------------------------------------------------------------


def served_wait(patient: Patient, duration: float) -> float:
    """Realized wait of a non-diverted patient, right-censored at ``duration``."""
    if patient.service_start is not None:
        return max(0.0, patient.wait_time)
    return float(duration)


def counterfactual_waits(patients: Sequence[Patient], duration: float) -> dict[int, float]:
    """Map ``patient.id -> counterfactual ED wait`` for diverted patients.

    Only populated when the run used ``shadow_diversion=True``. A diverted
    patient resolves its ghost as soon as the ED next has unclaimed
    capacity, so the value is a *lower bound* on the ED wait it would have
    faced (it excludes queueing behind patients already waiting). Ghosts
    still queued at the horizon are censored at ``duration`` — the honest
    reading being "would still be waiting when the study ended".
    """
    out: dict[int, float] = {}
    for p in patients:
        if not getattr(p, "diverted", False):
            continue
        out[p.id] = (
            max(0.0, p.wait_time) if p.service_start is not None else float(duration)
        )
    return out


def acuity_mean_waits(
    patients: Sequence[Patient],
    duration: float,
    *,
    include_diverted: bool,
) -> dict[Acuity, float]:
    """Mean realized wait per acuity class.

    ``include_diverted=False`` reproduces the diagnostic in
    ``experiments/run_stress_tests.py::compute_acuity_waits``: diverted
    patients are dropped, so the routine class is measured only over
    patients who actually reached a bed. That convention flatters any
    diverting policy, which is exactly why it is not the default here.

    ``include_diverted=True`` counts every arrival. A diverted patient
    contributes its shadow counterfactual wait, or ``duration`` if the
    replay was censored at the horizon.
    """
    buckets: dict[Acuity, list[float]] = {a: [] for a in ACUITY_ORDER}
    for p in patients:
        if getattr(p, "diverted", False) and not include_diverted:
            continue
        buckets[p.acuity].append(served_wait(p, duration))
    return {
        a: (float(np.mean(v)) if v else float("nan")) for a, v in buckets.items()
    }


# ---------------------------------------------------------------------------
# Equity functionals
# ---------------------------------------------------------------------------


def maxmin_equity(waits: Sequence[float]) -> float:
    """Rawlsian maximin over the per-acuity mean waits (the default).

    Returns the *wait of the worst-off acuity class* — a cost, so lower is
    better (see the module docstring's sign convention). Equivalently: the
    value that a maximin-over-wait objective minimizes.

    Rationale for choosing maximin as the default equity functional: it
    is parameter-free, needs no reference point or interpersonal weight
    beyond the acuity partition itself, and it is the unique leximin
    solution of the "who is worst off" question that triage policy is
    actually asking. It is *immune to the failure mode of every concave
    index here*: a policy that leaves the worst-off class untouched and
    makes the better-off class dramatically better cannot improve it. That
    is precisely the behavior we need to expose, because the adaptive
    policy's entire gain is on the routine class while critical waits are
    identical between policies. Atkinson and generalized entropy, offered
    below as alternatives, are both strictly decreasing in the better-off
    class when the worst-off class is held fixed, so they would let a
    routine-only improvement buy back "equity" credit — the exact
    conflation the 1/10/1 weights already perform.
    """
    finite = [w for w in waits if w is not None and not math.isnan(float(w))]
    if not finite:
        return float("nan")
    return float(min(float(w) for w in finite))


def atkinson_equity(waits: Sequence[float], epsilon: float = 0.5) -> float:
    """Atkinson index ``1 - (geometric_mean/mean)^epsilon``.

    Equals ``1 - Y_ED/Y`` where ``Y_ED`` is the equally-distributed
    equivalent of the mean at the given inequality aversion. Epsilon 0
    recovers the mean (index 0, no inequality aversion), epsilon 1 the
    reciprocal harmonic mean; 0.5 is the conventional reference level. The
    index lies in [0, 1] for finite positive inputs. Requires strictly
    positive waits.

    Being an inequality index it is a cost: **0 is perfect equality and
    larger is worse**. Note this makes the index *monotonically increasing*
    in ``epsilon`` — more inequality aversion buys more index, and the
    index reports how much of the mean it costs to buy equality. (The
    corresponding *equivalent income* ``Y_ED`` moves the other way.) So for
    a fixed spread, ``atkinson(eps=0.9) > atkinson(eps=0.1)``, and
    flattening the distribution moves the index down towards 0.
    """
    y = np.array([float(w) for w in waits if w is not None and not math.isnan(float(w))])
    y = y[y > 0]
    if y.size == 0:
        return float("nan")
    gm = float(np.exp(np.mean(np.log(y))))
    mean = float(np.mean(y))
    if gm <= 0 or mean <= 0:
        return float("nan")
    return float(1.0 - (gm / mean) ** float(epsilon))


def generalized_entropy_equity(waits: Sequence[float], alpha: float = 2.0) -> float:
    """Theil-T index ``(1/alpha)(mean(y) - mean(y^(1-alpha))^(1/(1-alpha)))``.

    alpha = 0 is the log-mean, alpha = 1 the mean, alpha = 2 (default) the
    Theil T. Uses the mean of the per-acuity waits, i.e. equal weight per
    acuity class, not per patient — the classes are the units of concern.
    Non-negative; 0 means perfect equality, so again it is a cost.
    """
    y = np.array([float(w) for w in waits if w is not None and not math.isnan(float(w))])
    y = y[y > 0]
    if y.size == 0:
        return float("nan")
    a = float(alpha)
    mean = float(np.mean(y))
    if abs(a - 1.0) < 1e-9:
        # The GE family is degenerate at alpha = 1 (GE(1) == 0 for every
        # distribution); return the limit exactly rather than a 0/0.
        return 0.0
    if a == 0.0:
        return float(np.mean(np.log(y / mean)))
    mean_pow = float(np.mean(y ** (1.0 - a)))
    return float((mean - mean_pow ** (1.0 / (1.0 - a))) / a)


# ---------------------------------------------------------------------------
# Objectives
# ---------------------------------------------------------------------------


class Objective(ABC):
    """A scalarization of a run. ``sense`` is +1 maximize, -1 minimize."""

    name: str = "objective"
    sense: int = -1

    @abstractmethod
    def value(self, patients: Sequence[Patient], duration: float) -> float:
        """Scalar objective value. Higher is better iff ``sense == +1``."""

    def better(self, a: float, b: float) -> bool:
        """True if ``a`` is strictly better than ``b`` under this objective."""
        return (a > b) if self.sense > 0 else (a < b)


class EfficiencyObjective(Objective):
    """Minimize total weighted waiting cost — the existing 1/10/100 model.

    Served patients pay ``w_i * wait_i``; never-served patients pay
    ``w_i * duration`` (right-censored at the horizon); diverted patients
    pay the flat ``divert_cost``. This is bit-for-bit the accounting in
    ``SimulationRunner._compute_metrics``, so ``value()`` reproduces
    ``total_cost`` from the same patient list.
    """

    name = "efficiency"
    sense = -1

    def __init__(self, weights: dict[Acuity, float] | None = None) -> None:
        self.weights = dict(weights) if weights else dict(ACUITY_WEIGHTS)

    def value(self, patients: Sequence[Patient], duration: float) -> float:
        total = 0.0
        for p in patients:
            if getattr(p, "diverted", False):
                total += float(getattr(p, "divert_cost", 4.0))
            else:
                total += self.weights[p.acuity] * served_wait(p, duration)
        return float(total)


class EquityObjective(Objective):
    """Minimize an inequity functional over per-acuity mean waits.

    ``functional`` is one of ``"maxmin"`` (default, see
    :func:`maxmin_equity`), ``"atkinson"``, or ``"ge"``. All three are
    costs — see the module docstring — so ``sense == -1`` and *lower is
    better*: a policy that helps the worst-off acuity class outranks one
    that only helps the best-off class. ``atkinson``/``ge`` are inequality
    indices, where 0 is perfect equality, which puts them on the same
    sign convention as the maximin rather than against it.
    """

    name = "equity"
    sense = -1

    def __init__(
        self,
        functional: str = "maxmin",
        *,
        include_diverted: bool = True,
        epsilon: float = 0.5,
        alpha: float = 2.0,
    ) -> None:
        if functional not in {"maxmin", "atkinson", "ge"}:
            raise ValueError(
                f"functional must be 'maxmin', 'atkinson' or 'ge', got {functional!r}"
            )
        self.functional = functional
        # Default True: every arrival is counted, with diverted patients
        # priced at their counterfactual ED wait. Setting it False
        # reproduces the run_stress_tests diagnostic that drops diverted
        # patients, which flatters any diverting policy.
        self.include_diverted = include_diverted
        self.epsilon = float(epsilon)
        self.alpha = float(alpha)

    def waits(self, patients: Sequence[Patient], duration: float) -> dict[Acuity, float]:
        return acuity_mean_waits(
            patients, duration, include_diverted=self.include_diverted
        )

    def value(self, patients: Sequence[Patient], duration: float) -> float:
        w = self.waits(patients, duration)
        vec = [w[a] for a in ACUITY_ORDER]
        if self.functional == "maxmin":
            return maxmin_equity(vec)
        if self.functional == "atkinson":
            return atkinson_equity(vec, epsilon=self.epsilon)
        return generalized_entropy_equity(vec, alpha=self.alpha)


class OpportunityCostObjective(Objective):
    """Minimize cost with diverted patients charged their counterfactual wait.

    ``C_opp = sum_{served} w_i * wait_i + sum_{diverted} w_i * cf_wait_i``.

    This is the adversarial re-scoring of admission control. It differs
    from :class:`EfficiencyObjective` only in the price of the diverted
    patients: the flat ``divert_cost`` is replaced by the wait they would
    have faced in the ED. Requires shadow data (the counterfactual is not
    observable otherwise); pass ``require_shadow=False`` to fall back to
    horizon-censored pricing, which is the conservative reading but
    assumes shadow mode was not run.
    """

    name = "opportunity"
    sense = -1

    def __init__(
        self,
        weights: dict[Acuity, float] | None = None,
        *,
        require_shadow: bool = True,
    ) -> None:
        self.weights = dict(weights) if weights else dict(ACUITY_WEIGHTS)
        self.require_shadow = require_shadow

    def value(self, patients: Sequence[Patient], duration: float) -> float:
        diverted = [p for p in patients if getattr(p, "diverted", False)]
        # A run that diverts nobody has nothing to price, so it scores
        # identically to the efficiency objective by construction.
        has_shadow = any(getattr(p, "shadow_queue", False) for p in diverted)
        if diverted and not has_shadow and self.require_shadow:
            raise MissingCounterfactualError(
                "OpportunityCostObjective needs counterfactual waits; run the "
                "simulation with shadow_diversion=True so diverted patients "
                "are replayed into the ED queue."
            )
        cf = counterfactual_waits(patients, duration)
        total = 0.0
        for p in patients:
            if getattr(p, "diverted", False):
                # Censored at the horizon when no shadow replay resolved.
                total += self.weights[p.acuity] * cf.get(p.id, float(duration))
            else:
                total += self.weights[p.acuity] * served_wait(p, duration)
        return float(total)


# ---------------------------------------------------------------------------
# Score container
# ---------------------------------------------------------------------------


@dataclass
class MultiobjectiveScore:
    """All objective values for one run, plus Pareto bookkeeping.

    All three objectives are **costs** (lower is better); see the module
    docstring. In particular ``equity_min_wait`` is the wait of the
    worst-off acuity class, so *lower* is more equitable, and a policy that
    leaves it alone cannot buy equity credit elsewhere.

    Fields
    ------
    efficiency_cost
        Minimize. Total 1/10/100 weighted wait, identical to
        ``SimulationRunner._compute_metrics``'s ``total_cost``.
    equity_min_wait
        Minimize. Minimax mean wait across acuity classes (Rawlsian).
    opportunity_cost
        Minimize. Diverted patients charged their counterfactual ED wait.
    naive_cost
        Same accounting as ``opportunity_cost`` but with the flat
        ``divert_cost`` for diverted patients, i.e. ``efficiency_cost``.
        Kept so the price uplift from counterfactual pricing is auditable;
        ``opportunity_cost >= naive_cost`` always.
    pareto_optimal
        Set by :func:`score_run` when a ``baseline`` is supplied: True iff
        this run is not dominated by that baseline on
        (efficiency, equity, opportunity).
    """

    label: str
    duration: float
    n_patients: int
    n_diverted: int
    efficiency_cost: float
    equity_min_wait: float
    opportunity_cost: float
    naive_cost: float
    mean_wait_critical: float
    mean_wait_urgent: float
    mean_wait_routine: float
    mean_wait_routine_served: float
    counterfactual_available: bool
    n_counterfactual_censored: int
    pareto_optimal: bool = False
    pareto_efficiency_opportunity: bool = False
    dominates: tuple[str, ...] = ()

    def objectives(self) -> dict[str, float]:
        return {
            "efficiency": self.efficiency_cost,
            "equity": self.equity_min_wait,
            "opportunity": self.opportunity_cost,
        }

    def better_on(self, other: "MultiobjectiveScore", objective: str) -> bool:
        """Strictly better than ``other`` on the named objective (all costs)."""
        if objective == "equity":
            return self.equity_min_wait < other.equity_min_wait
        if objective == "efficiency":
            return self.efficiency_cost < other.efficiency_cost
        if objective == "opportunity":
            return self.opportunity_cost < other.opportunity_cost
        raise ValueError(f"unknown objective {objective!r}")

    def _no_worse_and_strictly_better(self, other: "MultiobjectiveScore") -> bool:
        no_worse = (
            other.efficiency_cost <= self.efficiency_cost
            and other.equity_min_wait <= self.equity_min_wait
            and other.opportunity_cost <= self.opportunity_cost
        )
        strictly_better = (
            other.efficiency_cost < self.efficiency_cost
            or other.equity_min_wait < self.equity_min_wait
            or other.opportunity_cost < self.opportunity_cost
        )
        return bool(no_worse and strictly_better)

    def is_dominated_by(self, other: "MultiobjectiveScore") -> bool:
        """True iff ``other`` is at least as good on all three and better on one.

        Equality never counts as domination, so two runs that are identical
        on every objective are both Pareto-optimal.
        """
        return self._no_worse_and_strictly_better(other)

    def is_dominated_by_on_opportunity(
        self, other: "MultiobjectiveScore"
    ) -> bool:
        """Domination on the (efficiency, opportunity) pair only.

        This is the two-objective view an equity-averse decision maker
        actually takes: *is diversion worth doing at all?* Equity over
        acuity classes is deliberately excluded, because the run-level
        equity numbers of the two policies are identical by construction
        (diversion only touches routine arrivals), so including it would
        mask the efficiency-vs-opportunity conflict this pair exposes.
        """
        no_worse = (
            other.efficiency_cost <= self.efficiency_cost
            and other.opportunity_cost <= self.opportunity_cost
        )
        strictly_better = (
            other.efficiency_cost < self.efficiency_cost
            or other.opportunity_cost < self.opportunity_cost
        )
        return bool(no_worse and strictly_better)

    def dominates_other(self, other: "MultiobjectiveScore") -> bool:
        return other.is_dominated_by(self)

    def to_row(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "n_patients": self.n_patients,
            "n_diverted": self.n_diverted,
            "efficiency_cost": self.efficiency_cost,
            "equity_min_wait": self.equity_min_wait,
            "opportunity_cost": self.opportunity_cost,
            "naive_cost": self.naive_cost,
            "cf_uplift": self.opportunity_cost - self.naive_cost,
            "mean_wait_critical": self.mean_wait_critical,
            "mean_wait_urgent": self.mean_wait_urgent,
            "mean_wait_routine": self.mean_wait_routine,
            "mean_wait_routine_served": self.mean_wait_routine_served,
            "counterfactual_available": self.counterfactual_available,
            "n_counterfactual_censored": self.n_counterfactual_censored,
            "pareto_optimal": self.pareto_optimal,
            "pareto_efficiency_opportunity": self.pareto_efficiency_opportunity,
        }


def score_run(
    patients: Sequence[Patient],
    duration: float,
    *,
    label: str = "run",
    baseline: "MultiobjectiveScore | None" = None,
    efficiency: EfficiencyObjective | None = None,
    equity: EquityObjective | None = None,
    opportunity: OpportunityCostObjective | None = None,
) -> MultiobjectiveScore:
    """Score one run under all three objectives.

    ``baseline`` is only used to set the ``pareto_optimal`` flag and the
    ``dominates`` tuple; it is never required.
    """
    efficiency = efficiency or EfficiencyObjective()
    equity = equity or EquityObjective()
    opportunity = opportunity or OpportunityCostObjective()

    diverted = [p for p in patients if getattr(p, "diverted", False)]
    has_shadow = any(getattr(p, "shadow_queue", False) for p in diverted)
    censored = sum(
        1
        for p in diverted
        if getattr(p, "shadow_queue", False) and p.service_start is None
    )

    waits_all = acuity_mean_waits(patients, duration, include_diverted=True)
    waits_served = acuity_mean_waits(patients, duration, include_diverted=False)

    score = MultiobjectiveScore(
        label=label,
        duration=float(duration),
        n_patients=len(patients),
        n_diverted=len(diverted),
        efficiency_cost=efficiency.value(patients, duration),
        equity_min_wait=equity.value(patients, duration),
        opportunity_cost=opportunity.value(patients, duration),
        naive_cost=float(
            EfficiencyObjective(efficiency.weights).value(patients, duration)
        ),
        mean_wait_critical=waits_all[Acuity.CRITICAL],
        mean_wait_urgent=waits_all[Acuity.URGENT],
        mean_wait_routine=waits_all[Acuity.ROUTINE],
        mean_wait_routine_served=waits_served[Acuity.ROUTINE],
        counterfactual_available=bool(has_shadow),
        n_counterfactual_censored=int(censored),
    )
    if baseline is not None:
        score.pareto_optimal = not score.is_dominated_by(baseline)
        score.pareto_efficiency_opportunity = not score.is_dominated_by_on_opportunity(
            baseline
        )
    return score


def pareto_front(scores: Sequence[MultiobjectiveScore]) -> list[MultiobjectiveScore]:
    """Non-dominated subset under (efficiency, equity, opportunity)."""
    front = []
    for s in scores:
        if not any(o is not s and o.dominates_other(s) for o in scores):
            front.append(s)
    return front


# ---------------------------------------------------------------------------
# Epsilon-constraint frontier
# ---------------------------------------------------------------------------


def epsilon_constraint_frontier(
    runs: Sequence[MultiobjectiveScore],
    epsilon_values: Sequence[float],
    *,
    constrain: str = "equity",
) -> list[dict[str, Any]]:
    """Trace the tradeoff by constraining one objective and optimizing the other.

    Every objective is a cost (lower is better), so the epsilon-constraint
    rule is uniformly "**hold the constrained cost at or below epsilon, then
    minimize the free one**". With ``constrain="equity"`` (default) that is
    the textbook epsilon-constraint method: require
    ``equity_min_wait <= epsilon`` (the worst-off acuity class may not wait
    longer than epsilon) and among the feasible runs pick the one minimizing
    ``efficiency_cost``. As ``epsilon`` rises the feasible set grows, so the
    selected efficiency is non-increasing — demanding *more* equity (a
    smaller epsilon) can only make efficiency worse. Ties break toward lower
    equity, then lower opportunity cost, then label, so the output is
    deterministic.

    ``constrain="efficiency"`` and ``constrain="opportunity"`` run the
    mirror image: cap ``efficiency_cost`` (respectively
    ``opportunity_cost``) at ``epsilon`` and minimize the worst-off wait.
    """
    if constrain not in {"equity", "efficiency", "opportunity"}:
        raise ValueError(f"constrain must be equity/efficiency/opportunity, got {constrain!r}")
    if not runs:
        return []

    rows: list[dict[str, Any]] = []
    for eps in epsilon_values:
        eps = float(eps)
        if constrain == "equity":
            ok = [s for s in runs if s.equity_min_wait <= eps]
            best = (
                min(
                    ok,
                    key=lambda s: (
                        s.efficiency_cost,
                        s.equity_min_wait,
                        s.opportunity_cost,
                        s.label,
                    ),
                )
                if ok
                else None
            )
        elif constrain == "efficiency":
            ok = [s for s in runs if s.efficiency_cost <= eps]
            best = (
                min(
                    ok,
                    key=lambda s: (
                        s.equity_min_wait,
                        s.efficiency_cost,
                        s.opportunity_cost,
                        s.label,
                    ),
                )
                if ok
                else None
            )
        else:
            ok = [s for s in runs if s.opportunity_cost <= eps]
            best = (
                min(
                    ok,
                    key=lambda s: (
                        s.equity_min_wait,
                        s.opportunity_cost,
                        s.efficiency_cost,
                        s.label,
                    ),
                )
                if ok
                else None
            )

        row: dict[str, Any] = {
            "constrain": constrain,
            "epsilon": eps,
            "feasible": best is not None,
            "n_feasible": len(ok),
            "selected": None if best is None else best.label,
        }
        if best is not None:
            row.update(
                {
                    "efficiency_cost": best.efficiency_cost,
                    "equity_min_wait": best.equity_min_wait,
                    "opportunity_cost": best.opportunity_cost,
                    "n_diverted": best.n_diverted,
                }
            )
        else:
            row.update(
                {
                    "efficiency_cost": float("nan"),
                    "equity_min_wait": float("nan"),
                    "opportunity_cost": float("nan"),
                    "n_diverted": 0,
                }
            )
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def policy_equity_report(
    scores: Sequence[MultiobjectiveScore],
    *,
    baseline: "MultiobjectiveScore | None" = None,
    baseline_label: str | None = None,
) -> list[dict[str, Any]]:
    """Tidy one-row-per-policy summary suitable for a paper table.

    Each row carries the three objective values, the raw acuity-stratified
    waits behind the equity number, and (when ``baseline`` is given) the
    change relative to it, so that a table can be read without recomputing
    anything. ``pareto_optimal`` is recomputed here against the baseline
    when one is supplied.

    ``equity_delta`` is positive when the run leaves the worst-off acuity
    class waiting *longer* than the baseline — i.e. a regression.
    """
    base = baseline
    if base is None and baseline_label is not None:
        for s in scores:
            if s.label == baseline_label:
                base = s
                break
        if base is None:
            raise KeyError(f"no score labelled {baseline_label!r}")

    rows: list[dict[str, Any]] = []
    for s in scores:
        row = s.to_row()
        if base is not None:
            row["pareto_optimal"] = not s.is_dominated_by(base)
            row["pareto_efficiency_opportunity"] = not s.is_dominated_by_on_opportunity(base)
        row["dominates"] = ",".join(s.dominates)
        if base is not None:
            eff_gain = base.efficiency_cost - s.efficiency_cost
            opp_gain = base.opportunity_cost - s.opportunity_cost
            row["baseline_label"] = base.label
            row["efficiency_gain"] = eff_gain
            row["efficiency_gain_pct"] = (
                100.0 * eff_gain / base.efficiency_cost if base.efficiency_cost else float("nan")
            )
            row["opportunity_gain"] = opp_gain
            row["opportunity_gain_pct"] = (
                100.0 * opp_gain / base.opportunity_cost if base.opportunity_cost else float("nan")
            )
            # The headline honesty check: what fraction of the efficiency
            # gain survives when diverted patients pay their counterfactual
            # wait? Near zero (often negative) means the gain is a transfer
            # of burden, not a welfare improvement.
            row["gain_survival_pct"] = (
                100.0 * opp_gain / eff_gain if abs(eff_gain) > 1e-9 else float("nan")
            )
            row["equity_delta"] = s.equity_min_wait - base.equity_min_wait
        rows.append(row)
    return rows


def neutral_divert_cost(
    patients: Sequence[Patient], duration: float
) -> float:
    """``c*`` at which diversion is opportunity-cost neutral.

    Neutrality is ``divert_cost * n_diverted == sum of counterfactual
    waits``, i.e. the flat price equals the mean counterfactual ED wait of
    the diverted patients. Requires shadow data. A ``c*`` far above the
    configured ``divert_cost`` means the fast-track wait assumption is
    optimistic by that factor.
    """
    diverted = [p for p in patients if getattr(p, "diverted", False)]
    if not diverted:
        return 0.0
    if not any(getattr(p, "shadow_queue", False) for p in diverted):
        raise MissingCounterfactualError(
            "neutral_divert_cost needs counterfactual waits; run with shadow_diversion=True"
        )
    cf = counterfactual_waits(patients, duration)
    return float(np.mean([cf[p.id] for p in diverted]))
