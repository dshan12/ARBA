import numpy as np


class CUSUMModule:
    def __init__(self, lambda_0: float, lambda_1: float, threshold: float = 5.0):
        if lambda_0 <= 0 or lambda_1 <= 0:
            raise ValueError(f"lambda_0 and lambda_1 must be > 0, got {lambda_0}, {lambda_1}")
        if lambda_1 == lambda_0:
            raise ValueError("lambda_1 must differ from lambda_0 for CUSUM to detect shifts")
        if threshold < 0:
            raise ValueError(f"threshold must be >= 0, got {threshold}")
        self.lambda_0 = lambda_0
        self.lambda_1 = lambda_1
        self.threshold = threshold
        # Reference value k = (l1-l0)/log(l1/l0): the LLR zero-crossing
        # (Y(x)=0 at x=k). Stored for diagnostics and for the classical
        # CUSUM form S_t = max(0, S_{t-1} + X_t - k) equivalence; update()
        # below implements the exact Poisson LLR increment directly, which
        # equals (X_t - k)*log(l1/l0) up to the positive scale log(l1/l0).
        self.k = (self.lambda_1 - self.lambda_0) / np.log(
            self.lambda_1 / self.lambda_0
        )
        self.S_t = 0.0

    def update(self, x_t: float) -> float:
        self.S_t = max(
            0.0,
            self.S_t
            + x_t * np.log(self.lambda_1 / self.lambda_0)
            - (self.lambda_1 - self.lambda_0),
        )
        return self.S_t

    def is_triggered(self) -> bool:
        return self.S_t >= self.threshold

    def reset(
        self,
        lambda_0: float | None = None,
        lambda_1: float | None = None,
        delta: float | None = None,
    ):
        """Reset the CUSUM statistic and optionally re-anchor the hypotheses.

        If only ``lambda_0`` is given, ``lambda_1`` is re-derived so the
        detector keeps looking for an *upward* shift of the same size:
        ``lambda_1 = lambda_0 + 2 * delta`` when ``delta`` is supplied,
        otherwise the pre-reset gap ``lambda_1 - lambda_0`` is preserved.
        This prevents a stale ``lambda_1 <= lambda_0``, which would silently
        flip the detector to (or break it for) downward shifts and corrupt
        the reference value ``k``.
        """
        new_lambda_0 = self.lambda_0 if lambda_0 is None else lambda_0
        if lambda_1 is not None:
            new_lambda_1 = lambda_1
        elif lambda_0 is not None:
            if delta is not None:
                if delta <= 0:
                    raise ValueError(f"delta must be > 0, got {delta}")
                new_lambda_1 = new_lambda_0 + 2.0 * delta
            else:
                new_lambda_1 = new_lambda_0 + (self.lambda_1 - self.lambda_0)
        else:
            new_lambda_1 = self.lambda_1
        if new_lambda_0 <= 0 or new_lambda_1 <= 0:
            raise ValueError(
                f"lambda_0 and lambda_1 must be > 0, got {new_lambda_0}, {new_lambda_1}"
            )
        if new_lambda_1 == new_lambda_0:
            raise ValueError(
                "lambda_1 must differ from lambda_0 for CUSUM to detect shifts"
            )
        self.lambda_0 = new_lambda_0
        self.lambda_1 = new_lambda_1
        self.k = (self.lambda_1 - self.lambda_0) / np.log(
            self.lambda_1 / self.lambda_0
        )
        self.S_t = 0.0

    def calibrate_threshold(
        self,
        arl_target: float,
        n_sim: int = 2000,
        seed: int = 42,
    ) -> float:
        """Calibrate h to hit target ARL0 via Monte Carlo.

        We simulate N=500-step Poisson streams under lambda_0, record the
        hitting time tau = min{t: S_t >= h} capped at N, and estimate
        ARL0 = E[tau] by sample mean (truncation bias <= N*P(tau>N), negligible
        when target ARL0 << N; for ARL0 ~168 and N=500, P(tau>500)~0.05).
        Earlier drafts used false-alarm rate far=P(tau<=200) with threshold
        far<=1/ARL0, which is biased for N~ARL0; this version uses the mean.

        Binary search tolerance 0.25 nats (factor 1.28 in ARL) is enough for the
        paper's h=5.0 which gives empirical ARL0~800h for small shift and
        ~16h for large shift; the reported h is the compromise for the mixture.
        """
        rng = np.random.default_rng(seed)
        lo, hi = 1.0, 50.0
        found_h: float | None = None
        horizon = 500

        while hi - lo > 0.25:
            mid = (lo + hi) / 2.0
            taus: list[float] = []
            for _ in range(n_sim):
                self.S_t = 0.0
                tau = horizon
                for t in range(1, horizon + 1):
                    x = rng.poisson(self.lambda_0)
                    self.update(x)
                    if self.S_t >= mid:
                        tau = t
                        break
                taus.append(float(tau))
            arl_est = float(np.mean(taus))
            # Want arl_est close to arl_target; if estimate is too low, h is
            # too small (too many false alarms), so raise lo.
            if arl_est >= arl_target:
                hi = mid
                found_h = mid
            else:
                lo = mid

        self.threshold = found_h if found_h is not None else hi
        return self.threshold


class CUSUMMinus:
    """One-sided CUSUM for detecting a rate DECREASE (return-to-baseline).

    Watches X_t ~ Poisson for a downward shift from baseline ``lambda_0``
    to ``lambda_dec < lambda_0`` using Page's rule on the downward LLR::

        Y_t^- = X_t * log(lambda_0 / lambda_dec) ... (sign convention below)
        D_t = max(0, D_{t-1} + Y_t^-),  alarm when D_t >= threshold.

    Internally this reuses :class:`CUSUMModule` with (lambda_0, lambda_dec):
    because lambda_dec < lambda_0, the parent's LLR
    ``X*log(lambda_dec/lambda_0) - (lambda_dec - lambda_0)`` has positive
    drift exactly when the true rate has dropped to lambda_dec, i.e. the
    parent already implements the correct downward detector.  This class
    only enforces the direction (lambda_dec < lambda_0) and renames the
    interface so call sites read clearly.

    NOT wired into any policy (per Task 2 scope); integration with the
    adaptive policy's return-to-baseline logic is left to the policy owner.
    """

    def __init__(self, lambda_0: float, lambda_dec: float,
                 threshold: float = 5.0):
        if lambda_dec >= lambda_0:
            raise ValueError(
                "Downward CUSUM needs lambda_dec < lambda_0, got "
                f"lambda_0={lambda_0}, lambda_dec={lambda_dec}")
        self._inner = CUSUMModule(lambda_0=lambda_0, lambda_1=lambda_dec,
                                  threshold=threshold)

    @property
    def lambda_0(self) -> float:
        return self._inner.lambda_0

    @property
    def lambda_dec(self) -> float:
        return self._inner.lambda_1

    @property
    def threshold(self) -> float:
        return self._inner.threshold

    @threshold.setter
    def threshold(self, value: float) -> None:
        self._inner.threshold = value

    @property
    def D_t(self) -> float:
        return self._inner.S_t

    def update(self, x_t: float) -> float:
        return self._inner.update(x_t)

    def is_triggered(self) -> bool:
        return self._inner.is_triggered()

    def reset(self, lambda_0: float | None = None,
              lambda_dec: float | None = None) -> None:
        self._inner.reset(lambda_0=lambda_0, lambda_1=lambda_dec)


class TwoSidedCUSUM:
    """Bidirectional CUSUM: one upward plus one downward detector.

    Runs a :class:`CUSUMModule` tuned for ``lambda_0 -> lambda_up`` and a
    :class:`CUSUMMinus` tuned for ``lambda_0 -> lambda_dec`` in parallel on
    the same observations.  ``update`` feeds both; ``direction`` reports
    "up", "down", "both" (near-simultaneous crossing), or None.

    Again: detection only, NOT wired into any policy.
    """

    def __init__(self, lambda_0: float, lambda_up: float, lambda_dec: float,
                 threshold: float = 5.0):
        if not lambda_dec < lambda_0 < lambda_up:
            raise ValueError(
                "Need lambda_dec < lambda_0 < lambda_up, got "
                f"{lambda_dec}, {lambda_0}, {lambda_up}")
        self.up = CUSUMModule(lambda_0=lambda_0, lambda_1=lambda_up,
                              threshold=threshold)
        self.down = CUSUMMinus(lambda_0=lambda_0, lambda_dec=lambda_dec,
                               threshold=threshold)

    def update(self, x_t: float) -> tuple[float, float]:
        return self.up.update(x_t), self.down.update(x_t)

    def direction(self) -> str | None:
        up, down = self.up.is_triggered(), self.down.is_triggered()
        if up and down:
            return "both"
        if up:
            return "up"
        if down:
            return "down"
        return None

    def reset(self) -> None:
        self.up.reset()
        self.down.reset()
