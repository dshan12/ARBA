from dataclasses import dataclass
from enum import Enum
from typing import Optional


class Acuity(Enum):
    CRITICAL = "critical"
    URGENT = "urgent"
    ROUTINE = "routine"


ACUITY_WEIGHTS = {Acuity.CRITICAL: 100, Acuity.URGENT: 10, Acuity.ROUTINE: 1}

SERVICE_TIME_PARAMS = {
    Acuity.CRITICAL: {"mu": 3.0, "sigma": 1.0},
    Acuity.URGENT: {"mu": 2.0, "sigma": 0.75},
    Acuity.ROUTINE: {"mu": 1.0, "sigma": 0.5},
}


@dataclass
class Patient:
    id: int
    acuity: Acuity
    arrival_time: float
    service_time: float
    service_start: Optional[float] = None
    service_end: Optional[float] = None
    # Admission-control fields: a diverted patient is sent to an alternate
    # care pathway (e.g. fast-track clinic) at arrival and never queues for
    # an ED bed. divert_cost is charged in full cost units (weight x hours);
    # the default 4.0 equals a routine patient waiting 4h (w_rout=1).
    diverted: bool = False
    divert_cost: float = 0.0
    # Shadow-mode counterfactual: True when the run was executed with
    # EDEnvironment(shadow_diversion=True) and this diverted patient was
    # replayed into the ED queue to have its counterfactual wait measured.
    # A shadow patient is served with zero resource consumption
    # (service_start == service_end, B_occ untouched), so the policy's
    # dynamics are bit-identical to a non-shadow run. Its `wait_time` is
    # then the time until the ED next had unclaimed capacity — a documented
    # lower bound on the counterfactual ED wait, since the true patient
    # would additionally queue behind every real patient already waiting.
    # Patients still in the shadow queue at the horizon have a censored
    # counterfactual wait equal to the horizon.
    shadow_queue: bool = False

    @property
    def wait_time(self) -> float:
        if self.service_start is None:
            raise ValueError("wait_time is not defined for patients that never received a bed")
        return max(0.0, self.service_start - self.arrival_time)

    @property
    def is_complete(self) -> bool:
        return self.service_end is not None
