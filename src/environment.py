from enum import Enum
from inspect import Parameter, signature

import numpy as np
import simpy

from src.patient import ACUITY_WEIGHTS, SERVICE_TIME_PARAMS, Acuity, Patient


class Scenario(str, Enum):
    FLASH_FLOOD = "flash_flood"
    CREEPING_CRISIS = "creeping_crisis"
    ACUITY_FLIP = "acuity_flip"


class EDEnvironment:
    def __init__(
        self,
        B_max: int,
        lambda_base: float = 10.0,
        surge_start: int | None = None,
        surge_mult: float = 3.0,
        surge_duration: int = 20,
        acuity_composition: dict[Acuity, float] | None = None,
        seed: int = 42,
        amplitude: float = 0.3,
        phase: float = np.pi / 2,
        shadow_diversion: bool = False,
        # Staffing coupling ( nurse-constrained capacity ).
        # OFF by default (staff_beds=None -> effective capacity = B_max):
        # every published result is bit-identical with defaults. When set,
        # staff_beds caps the beds that can be simultaneously occupied
        # (1:1 nurse:bed mapping within a shift, handoffs instantaneous,
        # no absenteeism -- rostering dynamics are out of scope). The night
        # shift (night_hours, default 23:00-07:00) staffs
        # floor(staff_beds * staff_night_ratio) beds.
        staff_beds: int | None = None,
        staff_night_ratio: float = 1.0,
        night_hours: tuple[int, int] = (23, 7),
    ):
        self.env = simpy.Environment()
        self.B_max = B_max
        self.lambda_base = lambda_base
        # Shadow diversion (counterfactual pricing of admission control).
        # OFF by default: behaviour is bit-identical to earlier runs, so
        # every published result remains valid. When ON, a patient that the
        # policy diverts is *also* replayed into the ED queue as a
        # non-consuming ghost (Patient.shadow_queue = True) so that the
        # wait it would have faced in the ED can be priced. The ghost is
        # admitted only into genuinely idle capacity (free bed AND no real
        # patient queued), with a zero-length service that never touches
        # B_occ or the policy queues — so the policy's observed state
        # (B_occ, q_crit, q_urg, q_rout) is identical to a non-shadow run.
        # See _drain_shadow.
        self.shadow_diversion = bool(shadow_diversion)
        self.shadow_queue: list[Patient] = []
        self.n_shadow_served: int = 0
        # Staffing state (see __init__ docs). Validated below.
        if staff_beds is not None and staff_beds <= 0:
            raise ValueError(f"staff_beds must be > 0, got {staff_beds}")
        if not 0.0 < staff_night_ratio <= 1.0:
            raise ValueError(
                f"staff_night_ratio must be in (0, 1], got {staff_night_ratio}"
            )
        self.staff_beds = staff_beds
        self.staff_night_ratio = float(staff_night_ratio)
        self.night_hours = night_hours
        self.capacity_log: list[tuple[float, int]] = []
        # Diurnal shape: set from calibration (e.g. MIMIC) or left at the
        # NHAMCS default. Previously hardcoded in lambda_t(), which silently
        # ignored calibrated values.
        self.amplitude = amplitude
        self.phase = phase
        self.surge_start = surge_start
        self.surge_mult = surge_mult
        self.surge_duration = surge_duration
        self.surge_remaining = 0
        self.rng = np.random.default_rng(seed)

        self.acuity_composition = acuity_composition or {
            Acuity.CRITICAL: 0.1,
            Acuity.URGENT: 0.3,
            Acuity.ROUTINE: 0.6,
        }
        self.acuity_list = list(self.acuity_composition.keys())
        self.acuity_probs = list(self.acuity_composition.values())

        self.patients: list[Patient] = []
        self.patient_counter = 0
        self.arrival_log: list[tuple[float, float]] = []

        self.B_occ = 0
        self.queues: dict[Acuity, list[Patient]] = {
            Acuity.CRITICAL: [],
            Acuity.URGENT: [],
            Acuity.ROUTINE: [],
        }

        self.acuity_composition_post: dict[Acuity, float] | None = None
        self.acuity_list_post: list[Acuity] = []
        self.acuity_probs_post: list[float] = []
        self.t0_acuity_flip: float | None = None
        self.drift_start: float = 100

    def configure_scenario(self, scenario_name: str, params: dict | None = None):
        if params is None:
            params = {}
        if scenario_name == Scenario.FLASH_FLOOD.value:
            self.surge_start = params.get("surge_start", 50)
            self.surge_mult = params.get("surge_mult", 3.0)
            self.surge_duration = params.get("surge_duration", 20)
        elif scenario_name == Scenario.CREEPING_CRISIS.value:
            self.drift_rate = params.get("drift_rate", 0.01)
            self.drift_start = params.get("drift_start", 100)
        elif scenario_name == Scenario.ACUITY_FLIP.value:
            self.t0_acuity_flip = params.get("t0", 100)
            self.acuity_composition_post = params.get(
                "composition",
                {Acuity.CRITICAL: 0.4, Acuity.URGENT: 0.3, Acuity.ROUTINE: 0.3},
            )
            self.acuity_list_post = list(self.acuity_composition_post.keys())
            self.acuity_probs_post = list(self.acuity_composition_post.values())

    def lambda_t(self, t: float) -> float:
        base = self.lambda_base
        if hasattr(self, "drift_rate"):
            drift_hours = max(0, t - self.drift_start)
            base *= (1 + self.drift_rate) ** drift_hours
        rate = base * (1 + self.amplitude * np.sin(2 * np.pi * t / 24 + self.phase))
        if (
            self.surge_start is not None
            and self.surge_start <= t < self.surge_start + self.surge_duration
        ):
            return rate * self.surge_mult
        return rate

    def sample_acuity(self, t: float | None = None) -> Acuity:
        if t is None:
            t = self.env.now if hasattr(self, "env") else 0.0
        if (
            self.t0_acuity_flip is not None
            and t >= self.t0_acuity_flip
            and self.acuity_list_post
        ):
            return self.rng.choice(
                np.array(self.acuity_list_post, dtype=object), p=self.acuity_probs_post
            )  # type: ignore[arg-type]
        return self.rng.choice(
            np.array(self.acuity_list, dtype=object), p=self.acuity_probs
        )  # type: ignore[arg-type]

    def _start_treatment(self, patient: Patient):
        patient.service_start = self.env.now
        self.B_occ += 1
        self.env.process(self._treatment_process(patient))

    def _dequeue_next(self) -> Patient | None:
        for acuity in (Acuity.CRITICAL, Acuity.URGENT, Acuity.ROUTINE):
            if self.queues[acuity]:
                return self.queues[acuity].pop(0)
        return None

    def effective_capacity(self, t: float) -> int:
        """Staffed bed cap at hour t (<= B_max).

        Default (staff_beds=None): B_max at all hours -- legacy behavior.
        Otherwise min(B_max, staffed(t)) with the night-shift derate
        floor(staff_beds * staff_night_ratio) during night_hours.
        """
        if self.staff_beds is None:
            return self.B_max
        hod = float(t) % 24.0
        start, end = self.night_hours
        is_night = (hod >= start or hod < end) if start > end else (start <= hod < end)
        staffed = self.staff_beds
        if is_night:
            staffed = int(np.floor(self.staff_beds * self.staff_night_ratio))
        return min(self.B_max, staffed)

    def _drain_shadow(self):
        """Serve queued shadow patients into genuinely idle capacity.

        A *shadow patient* is a diverted arrival that the run replays into
        the ED queue so that its counterfactual wait can be priced (see
        :attr:`shadow_diversion`). Two invariants make this non-invasive:

        1. **No capacity is consumed.** ``service_start == service_end`` and
           ``B_occ`` is never incremented, so no real patient can ever be
           displaced by a shadow patient.
        2. **Only surplus capacity is used.** A shadow patient is served
           only when a bed is free *and* every real acuity queue is empty,
           i.e. when the ED would otherwise have let the bed idle. Its
           ``wait_time`` is therefore the first instant at which the ED had
           unclaimed capacity after the patient arrived.

        That instant is a documented *lower bound* on the counterfactual ED
        wait: the real diverted patient would additionally have queued
        behind every real patient already waiting (strict priority,
        CRITICAL > URGENT > ROUTINE, FIFO within acuity), and under the
        saturation that triggers diversion it would typically still be
        waiting at the horizon. Shadow patients left in the queue at the
        horizon are censored there (see ``src.equity``).
        """
        if not self.shadow_diversion or not self.shadow_queue:
            return
        cap = self.effective_capacity(self.env.now)
        while self.shadow_queue and self.B_occ < cap:
            if any(
                self.queues[ac]
                for ac in (Acuity.CRITICAL, Acuity.URGENT, Acuity.ROUTINE)
            ):
                return
            p = self.shadow_queue.pop(0)
            p.service_start = self.env.now
            p.service_end = self.env.now
            self.n_shadow_served += 1

    def _try_admit_from_queues(self):
        cap = self.effective_capacity(self.env.now)
        while self.B_occ < cap:
            if self.allocation_policy is not None:
                state = {
                    "B_occ": self.B_occ,
                    "B_cap": self.effective_capacity(self.env.now),
                    "q_crit": len(self.queues[Acuity.CRITICAL]),
                    "q_urg": len(self.queues[Acuity.URGENT]),
                    "q_rout": len(self.queues[Acuity.ROUTINE]),
                }
                action = self.allocation_policy.get_action(state)
                admitted_any = False
                for acuity, key in [
                    (Acuity.CRITICAL, "admit_critical"),
                    (Acuity.URGENT, "admit_urgent"),
                    (Acuity.ROUTINE, "admit_routine"),
                ]:
                    for _ in range(action.get(key, 0)):
                        if self.B_occ < cap and self.queues[acuity]:
                            p = self.queues[acuity].pop(0)
                            self._start_treatment(p)
                            admitted_any = True
                if not admitted_any:
                    break
            else:
                patient = self._dequeue_next()
                if patient is None:
                    break
                self._start_treatment(patient)

        # Shadow patients compete for nothing, so this cannot change any
        # real admission made above or below it.
        self._drain_shadow()

    def _treatment_process(self, patient: Patient):
        service = patient.service_time
        yield self.env.timeout(service)
        patient.service_end = self.env.now
        self.B_occ -= 1
        self._try_admit_from_queues()

    def run(self, duration: float, allocation_policy=None):
        self.allocation_policy = allocation_policy
        bin_count = 0
        bin_weight_sum = 0.0
        last_flushed = int(self.env.now)
        updater = getattr(allocation_policy, "update", None)
        parameters = signature(updater).parameters if updater is not None else {}
        accepts_kwargs = any(p.kind == Parameter.VAR_KEYWORD for p in parameters.values())

        def flush_hour():
            nonlocal bin_count, bin_weight_sum, last_flushed
            hour = int(self.env.now)
            if last_flushed == hour:
                return
            if updater is not None:
                kwargs = {}
                if accepts_kwargs or "current_time" in parameters:
                    kwargs["current_time"] = float(self.env.now)
                if accepts_kwargs or "arrival_weights" in parameters:
                    kwargs["arrival_weights"] = (
                        [bin_weight_sum / bin_count] if bin_count else None
                    )
                updater([float(bin_count)], **kwargs)
            bin_count = 0
            bin_weight_sum = 0.0
            last_flushed = hour

        def hourly_loop():
            # Observe completed bins at their boundary, even without arrivals.
            # A capacity increase can also admit patients already waiting.
            previous_cap = self.effective_capacity(self.env.now)
            while self.env.now + 1 < duration:
                yield self.env.timeout(1)
                flush_hour()
                cap = self.effective_capacity(self.env.now)
                if cap > previous_cap:
                    self._try_admit_from_queues()
                previous_cap = cap

        def admission_loop():
            nonlocal bin_count, bin_weight_sum
            while self.env.now < duration:
                lam = self.lambda_t(self.env.now)
                interarrival = self.rng.exponential(1.0 / max(lam, 0.1))
                yield self.env.timeout(interarrival)

                if self.env.now > duration:
                    break

                if self.env.now == int(self.env.now):
                    # An arrival scheduled earlier than the clock event can
                    # tie the boundary; it belongs to the next hour.
                    flush_hour()

                # Idle capacity check (shadow mode only, no-op otherwise):
                # if the ED is unoccupied and nobody real is waiting, the
                # counterfactual replay of any earlier diverted arrival is
                # resolved before the new arrival competes for the bed.
                self._drain_shadow()

                bin_count += 1

                acuity = self.sample_acuity(t=self.env.now)
                bin_weight_sum += float(ACUITY_WEIGHTS[acuity])
                params = SERVICE_TIME_PARAMS[acuity]
                service_time = self.rng.lognormal(
                    mean=params["mu"], sigma=params["sigma"]
                )
                patient = Patient(
                    id=self.patient_counter,
                    acuity=acuity,
                    arrival_time=self.env.now,
                    service_time=service_time,
                )
                self.patient_counter += 1
                self.patients.append(patient)
                self.arrival_log.append((self.env.now, lam))

                # Admission control: a diverted arrival never queues (but it
                # already counted toward the CUSUM bin above as demand).
                diverter = getattr(allocation_policy, "should_divert", None)
                if diverter is not None and diverter(patient.acuity):
                    patient.diverted = True
                    patient.divert_cost = float(
                        getattr(allocation_policy, "divert_cost", 4.0)
                    )
                    if hasattr(allocation_policy, "n_diverted"):
                        allocation_policy.n_diverted += 1
                    if self.shadow_diversion:
                        # Counterfactual replay. The patient rejoins the ED
                        # queue as a zero-footprint ghost so its wait can be
                        # priced; the policy above already counted it as
                        # demand for the CUSUM bin and will not act on it.
                        patient.shadow_queue = True
                        self.shadow_queue.append(patient)
                    continue

                if allocation_policy is not None:
                    self.queues[patient.acuity].append(patient)
                    state = {
                        "B_occ": self.B_occ,
                        "B_cap": self.effective_capacity(self.env.now),
                        "q_crit": len(self.queues[Acuity.CRITICAL]),
                        "q_urg": len(self.queues[Acuity.URGENT]),
                        "q_rout": len(self.queues[Acuity.ROUTINE]),
                    }
                    action = allocation_policy.get_action(state)
                    cap_now = self.effective_capacity(self.env.now)
                    for acuity, key in [
                        (Acuity.CRITICAL, "admit_critical"),
                        (Acuity.URGENT, "admit_urgent"),
                        (Acuity.ROUTINE, "admit_routine"),
                    ]:
                        for _ in range(action.get(key, 0)):
                            if self.B_occ < cap_now and self.queues[acuity]:
                                p = self.queues[acuity].pop(0)
                                self._start_treatment(p)
                else:
                    if self.B_occ < self.effective_capacity(self.env.now):
                        self._start_treatment(patient)
                    else:
                        self.queues[patient.acuity].append(patient)

        self.env.process(hourly_loop())
        self.env.process(admission_loop())
        self.env.run(until=duration)
        # SimPy stops before processing events at the horizon. Record the
        # final complete bin, without starting treatment at the endpoint.
        if duration == int(duration):
            flush_hour()
        return self.patients
