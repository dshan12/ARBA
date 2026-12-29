"""Reallocation study: flexible-capacity bed allocation under non-stationary demand.

A hospital unit pool of ``B`` beds is split across ``K`` service lines (units).
Demand arrives as a non-homogeneous Poisson process; a patient who finds no
free bed *in its own unit* is **unmet** (blocked / offloaded to alternate
care). Because beds assigned to unit ``j`` cannot serve unit ``k``, a stale
split leaves one unit idle while another blocks demand --- which is exactly
the mechanism that makes *when* you reallocate matter.

The block is deliberately minimal and mathematically standard: each unit is an
``M/M/c/c`` loss system, so the expected unmet (lost) rate at unit ``k`` with
``x_k`` beds and offered load ``l_k = lambda_k * E[S_k]`` is the Erlang loss
``l_k * B_erlang(l_k, x_k)``. The optimal static split minimizes total weighted
lost demand by a separable-convex greedy argument (Propositions 1--2 in
``theory.py``). All published numbers are reproducible from the seed.
"""

from src.reallocation.allocation import (
    apply_feasible_allocation,
    erlang_b,
    expected_lost,
    optimal_split,
    patient_alloc_weights,
)
from src.reallocation.metrics import RunMetrics, compute_metrics
from src.reallocation.model import FlexibleCapacityEnv, Unit, generate_stream
from src.reallocation.policies import (
    AllocationPolicy,
    ChangeTriggeredAllocation,
    FixedAllocation,
    OracleAllocation,
    PeriodicAllocation,
)
from src.reallocation.scenarios import (
    COMPOSITION_MULT,
    VOLUME_MULT,
    GradualDrift,
    Regime,
    StableDemand,
    SuddenStep,
    TemporarySpike,
    loads_at,
)
from src.reallocation.theory import (
    ct_vs_periodic,
    false_alarm_cost,
    fixed_vs_change_triggered,
    misallocation_penalty,
    weighted_loss,
    when_adaptation_pays,
)

__all__ = [
    "erlang_b",
    "expected_lost",
    "optimal_split",
    "apply_feasible_allocation",
    "patient_alloc_weights",
    "Unit",
    "FlexibleCapacityEnv",
    "generate_stream",
    "RunMetrics",
    "compute_metrics",
    "AllocationPolicy",
    "FixedAllocation",
    "PeriodicAllocation",
    "ChangeTriggeredAllocation",
    "OracleAllocation",
    "Regime",
    "StableDemand",
    "SuddenStep",
    "GradualDrift",
    "TemporarySpike",
    "COMPOSITION_MULT",
    "VOLUME_MULT",
    "loads_at",
    "weighted_loss",
    "misallocation_penalty",
    "fixed_vs_change_triggered",
    "false_alarm_cost",
    "ct_vs_periodic",
    "when_adaptation_pays",
]
