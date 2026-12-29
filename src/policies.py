from abc import ABC, abstractmethod
from typing import Any

import numpy as np

from src.cusum import CUSUMModule


class AllocationPolicy(ABC):
    @abstractmethod
    def get_action(self, state: dict[str, Any]) -> dict[str, Any]: ...

    def update(self, actual_arrivals: list[float]):
        pass

    def should_divert(self, acuity) -> bool:
        """Admission-control hook: True diverts this arrival to alternate care.

        Default never diverts. Called once per arrival, before queueing.
        """
        return False


class RobustPolicy(AllocationPolicy):
    def __init__(self, lambda_adv: float, B_max: int, gamma: float = 0.2):
        if gamma < 0.0 or gamma >= 1.0:
            raise ValueError(f"gamma must be in [0, 1), got {gamma}")
        if B_max <= 0:
            raise ValueError(f"B_max must be > 0, got {B_max}")
        if lambda_adv < 0:
            raise ValueError(f"lambda_adv must be >= 0, got {lambda_adv}")
        self.lambda_adv = lambda_adv
        self.B_max = B_max
        self.gamma = gamma

    def get_action(self, state: dict[str, Any]) -> dict[str, Any]:
        B_occ = state["B_occ"]
        q_crit = state.get("q_crit", 0)
        q_urg = state.get("q_urg", 0)
        q_rout = state.get("q_rout", 0)
        available = max(0, min(self.B_max, state.get("B_cap", self.B_max)) - B_occ)

        admit_crit, admit_urg, admit_rout = _reserve_admit(
            available, self.gamma, q_crit, q_urg, q_rout
        )

        return {
            "admit_critical": int(admit_crit),
            "admit_urgent": int(admit_urg),
            "admit_routine": int(admit_rout),
        }


def _reserve_admit(
    available: int,
    gamma: float,
    q_crit: int,
    q_urg: int,
    q_rout: int,
) -> tuple[int, int, int]:
    """Admit patients under a Bertsimas-Sim-style bed reservation.

    ``reserved = ceil(gamma * available)`` beds are held for critical
    patients; urgent/routine patients may only use the shared
    ``non_reserved = available - reserved`` pool, while critical patients
    may use the full ``available`` pool (reserved + shared). Criticals are
    served first (strict priority); whatever shared-pool capacity they leave
    behind is split urgent-then-routine. Beds held in reserve stay empty if
    no critical patient needs them.

    Worked example: ``available=10, gamma=0.2`` gives ``reserved=2``,
    ``non_reserved=8``.
      * Queues ``q_crit=1, q_urg=10, q_rout=10``: admit critical 1 (uses the
        reserved pool, 0 shared beds consumed); urgent gets
        ``min(10, 8)=8``; routine gets 0. Total 9 -- 1 bed stays empty in
        reserve for future critical arrivals.
      * Queues ``q_crit=10, q_urg=0, q_rout=0``: admit critical
        ``min(10, 10)=10`` -- criticals are never blocked by the reserve;
        the reserve only blocks *non-critical* admissions.
    """
    available = max(0, int(available))
    reserved = int(np.ceil(gamma * available))
    non_reserved = available - reserved

    # Criticals first: full pool (reserved + shared).
    admit_crit = min(int(q_crit), available)
    # Shared-pool beds consumed by criticals beyond their reserved share.
    shared_used_by_crit = max(0, admit_crit - reserved)
    # Leftover shared budget for urgent/routine.
    noncrit_budget = non_reserved - shared_used_by_crit

    admit_urg = min(int(q_urg), max(0, noncrit_budget))
    admit_rout = min(int(q_rout), max(0, noncrit_budget - admit_urg))
    return admit_crit, admit_urg, admit_rout


class AdaptivePolicy(AllocationPolicy):
    def __init__(
        self,
        lambda_adv: float,
        B_max: int,
        delta: float = 0.5,
        threshold: float = 5.0,
        fast_window: int = 6,
        expansion_factor: float = 1.5,
        expansion_duration: int = 4,
        gamma: float = 0.2,
        deseasonalize: bool = False,
        diurnal_amplitude: float = 0.3,
        diurnal_phase: float = np.pi / 2,
        weighted_cusum: bool = False,
        weight_baseline: float = 13.6,
        # Admission control (the adaptive lever that binds under saturation):
        # while adaptive_mode is active, routine arrivals are diverted to
        # alternate care at fixed cost divert_cost instead of queueing for
        # hours behind a saturated ED. Shedding 60%-of-arrivals routine load
        # is what frees beds for critical/urgent patients; the reservation
        # fraction alone cannot do this (critical queues always cover freed
        # beds in overload, so reservation never binds).
        divert_routine: bool = True,
        divert_urgent: bool = False,
        divert_cost: float = 4.0,
    ):
        self.lambda_base = lambda_adv
        self.lambda_current = lambda_adv
        self.B_max = B_max
        self.gamma = gamma
        self.delta = delta
        self.fast_window = fast_window
        # expansion_factor / expansion_duration: LEGACY, no effect on costs.
        # Retained for API compatibility; the binding post-detection lever is
        # routine diversion (should_divert), not reservation expansion --
        # Sec. 8.3 shows reservation-only expansion gives 0% gain under
        # saturation. Do not tune expansion_factor expecting effect.
        self.expansion_factor = expansion_factor
        self.expansion_duration = expansion_duration
        self.expansion_remaining = 0
        # Optional CUSUM pre-processing flags (default OFF: behavior unchanged).
        # deseasonalize: divide observed counts by the diurnal seasonal factor
        #   1 + A*sin(2*pi*t/24 + phase) before the CUSUM update, so the
        #   detector sees seasonally normalized observations.
        # weighted_cusum: scale hourly counts by mean_acuity_weight/w_bar so
        #   composition shifts (e.g. Acuity Flip) move the CUSUM even when
        #   raw counts don't. EDEnvironment feeds the per-bin mean acuity
        #   weight via update(..., arrival_weights=[mean_w]); the effective
        #   observation is count * mean_w/w_bar, whose null expectation is
        #   still lambda (E[w] = w_bar under the base mix), but these
        #   observations are not Poisson. Risk-adjusted CUSUM analogue:
        #   Roy et al. (2020). OFF by default (behavior unchanged).
        # weight_baseline (w_bar) defaults to E[w] under the base acuity mix
        #   0.1*100 + 0.3*10 + 0.6*1 = 13.6, keeping E[weighted count] = lambda
        #   under the null mix.
        self.deseasonalize = deseasonalize
        self.diurnal_amplitude = diurnal_amplitude
        self.diurnal_phase = diurnal_phase
        self.weighted_cusum = weighted_cusum
        self.weight_baseline = weight_baseline
        self.divert_routine = divert_routine
        self.divert_urgent = divert_urgent
        self.divert_cost = divert_cost
        self.n_diverted = 0

        # CUSUM reference: lambda_1 = lambda_0 + 2*delta sets the LLR drift
        # E_1[Y] = D_KL(lambda_0+2d || lambda_0) > 0, i.e. a minimum
        # detectable shift of 2*delta with KL separation ~2*delta^2/lambda_0
        # (Lemma 1 quadratic approx). Theory states delta_min; code passes
        # delta and doubles so the detector is tuned strictly inside the
        # promised separation (conservative: faster detection, bounded ARL0
        # cost). Post-trigger reset re-anchors lambda_0 at the MLE and keeps
        # the same 2*delta separation (CUSUMModule.reset).
        self.cusum = CUSUMModule(
            lambda_0=lambda_adv,
            lambda_1=lambda_adv + 2.0 * delta,
            threshold=threshold,
        )
        self.arrival_history: list[float] = []
        self.cusum_trace: list[tuple[float, float]] = []
        self.adaptive_mode = False
        self.trigger_times: list[float] = []
        self.surge_start_time: float | None = None

    @property
    def detection_delay(self) -> float | None:
        if not self.trigger_times or self.surge_start_time is None:
            return None
        delay = self.trigger_times[0] - self.surge_start_time
        return delay if delay >= 0 else None

    @property
    def false_alarm(self) -> bool:
        if not self.trigger_times or self.surge_start_time is None:
            return False
        return self.trigger_times[0] < self.surge_start_time

    def get_action(self, state: dict[str, Any]) -> dict[str, Any]:
        B_occ = state["B_occ"]
        q_crit = state.get("q_crit", 0)
        q_urg = state.get("q_urg", 0)
        q_rout = state.get("q_rout", 0)
        available = max(0, min(self.B_max, state.get("B_cap", self.B_max)) - B_occ)

        if self.adaptive_mode and self.lambda_current > self.lambda_base:
            surge_ratio = self.lambda_current / max(self.lambda_base, 1e-6)
            gamma_eff = min(0.5, self.gamma * surge_ratio)
        else:
            # Pre-detection default matches RobustPolicy: the adaptive gain
            # must come from post-detection expansion, not from being less
            # conservative at baseline.
            gamma_eff = self.gamma

        admit_crit, admit_urg, admit_rout = _reserve_admit(
            available, gamma_eff, q_crit, q_urg, q_rout
        )

        return {
            "admit_critical": int(admit_crit),
            "admit_urgent": int(admit_urg),
            "admit_routine": int(admit_rout),
        }

    def should_divert(self, acuity) -> bool:
        # Imported lazily to avoid a hard dependency at module import.
        from src.patient import Acuity

        if not self.adaptive_mode:
            return False
        if acuity == Acuity.ROUTINE and self.divert_routine:
            return True
        return bool(acuity == Acuity.URGENT and self.divert_urgent)

    def seasonal_factor(self, t: float) -> float:
        return max(
            0.1, 1.0 + self.diurnal_amplitude * np.sin(2 * np.pi * t / 24 + self.diurnal_phase)
        )

    def update(
        self,
        actual_arrivals: list[float],
        current_time: float = 0.0,
        arrival_weights: list[float] | None = None,
    ):
        effective = list(actual_arrivals)
        if self.deseasonalize:
            factor = self.seasonal_factor(current_time)
            effective = [x / factor for x in effective]
        if self.weighted_cusum and arrival_weights is not None:
            w_bar = max(self.weight_baseline, 1e-6)
            effective = [
                x * (w / w_bar)
                for x, w in zip(effective, arrival_weights)
            ]
        self.arrival_history.extend(effective)
        self.arrival_history = self.arrival_history[-200:]

        for x in effective:
            score = self.cusum.update(x)
            self.cusum_trace.append((current_time, score))

        if self.cusum.is_triggered() and not self.adaptive_mode:
            self.adaptive_mode = True
            self.trigger_times.append(current_time)
            self.expansion_remaining = self.expansion_duration
            window = self.arrival_history[-self.fast_window:]
            self.lambda_current = max(0.1, float(np.mean(window)))
            self.cusum.reset(lambda_0=self.lambda_current, delta=self.delta)

        if self.adaptive_mode:
            if self.expansion_remaining > 0:
                self.expansion_remaining -= 1
            else:
                recent = self.arrival_history[-self.fast_window:]
                if len(recent) > 0:
                    new_est = float(np.mean(recent))
                    # Reversion: |est - base| < 0.5/hr absolute (5% at
                    # lambda_base=10; rescale if base differs by >2x).
                    # EWMA 0.7/0.3 is smoothing only -- no proof role; the
                    # theorems bound one-shot detection + MLE, reversion
                    # affects only post-surge cost attribution.
                    if abs(new_est - self.lambda_base) < 0.5:
                        self.adaptive_mode = False
                        self.lambda_current = self.lambda_base
                        self.cusum.reset(lambda_0=self.lambda_base, delta=self.delta)
                    else:
                        self.lambda_current = 0.7 * self.lambda_current + 0.3 * new_est
