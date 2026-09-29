"""Real-data loader and calibrator for the UIHC hourly ED arrival series.

Source
------
University of Iowa Hospital (UIHC) emergency-department arrivals, one count per
hour, **41,640 hourly observations spanning 2013-07-01 00:00 to 2018-03-31
23:00** (1,735 consecutive days -- the series is gap-free: every one of the
41,640 timestamps is exactly one hour after the previous one).  275,971
arrivals in total, mean 6.63/hour, single-hour maximum 24.

The series is shipped as the R object ``uihc_ed_arrivals`` inside the CRAN
package ``fastTS`` (version 1.0.3), which is a public, anonymous, no-
credentialing download:

    https://cran.r-project.org/src/contrib/fastTS_1.0.3.tar.gz

``fastTS`` is GPL-3 licensed; the underlying counts were collected by the
University of Iowa Hospitals & Clinics.  No data-use agreement, no PhysioNet
credentialing, no registration.  This is therefore *real* emergency-department
demand data, not synthetic.

What this module produces
-------------------------
``calibrate_from_uihc()`` returns a dict with the same core shape as
``src.mimic_calibrator.get_mimic_calibrated_params()`` (``lambda_base``,
``amplitude``, ``phase``, ``acuity_mix``, ``source``) so the two calibrations are
drop-in comparable, plus UIHC-only diagnostics.

HONEST CAVEATS (these matter for how the numbers should be read)
----------------------------------------------------------------
1. **Amplitude is ~2x what ARBA previously assumed.**  The least-squares
   sinusoid gives a *relative* amplitude of A = 0.586, i.e. the fitted rate
   swings +/-58.6% of the mean.  Measured peak-to-trough on the empirical
   hour-of-day profile is larger still: 9.94/hr at 17:00 versus 2.18/hr at
   05:00, a ratio of 4.6x (or 1.17 expressed as the peak-to-trough *relative*
   swing (9.94 - 2.18) / 6.63).  ``EDEnvironment`` defaulted to ``amplitude=0.3``;
   the real UIHC data is about twice that.

2. **The peak is late afternoon, not midnight.**  The fitted sinusoid peaks at
   hour 15.5 and the empirical profile peaks at hour 17 (9.94/hr).  The default
   ``phase = pi/2`` peaks at hour 6.  UIHC also has a small secondary evening
   shoulder after 21:00 that a single sinusoid cannot represent.

3. **The sinusoid is a poor functional form for this signal.**  Against the
   41,640 raw hourly counts it explains R^2 = 0.496, while 24 free hour-of-day
   dummies explain only R^2 = 0.526.  Against the 1,735-sample hour-of-day
   *means* the sinusoid reaches R^2 = 0.944 -- but that number is optimistic:
   it is computed on 24 denoised points and cannot be read as "the sinusoid
   explains 94% of the arrivals".  The honest statement is that a one-harmonic
   diurnal model captures roughly half the hour-to-hour variance of the real
   arrival process; the remaining half is Poisson counting noise plus
   day-to-day variation the sinusoid does not see.

4. **Acuity is not observable here.**  ``uihc_ed_arrivals`` has no triage
   field, so ``acuity_mix`` is *not* estimated from UIHC -- it falls back to the
   NHAMCS-style default the simulator already uses, and is tagged as such.

5. **Real sustained surges are mild.**  ``extract_surge_windows()`` replaces the
   invented 3x/12h flash flood with events extracted from the real series.  The
   largest sustained excursion of the 24-hour mean above its trailing 14-day
   baseline in five years is a ratio of 1.36 (post-Christmas 2016), lasting
   26 hours above 1.15.  The 99th percentile over all 41,304 evaluable hours
   is 1.22.  The synthetic 3.0x multiplier used in ``experiments/
   run_stress_tests.py`` is therefore roughly **2.2x more severe than the worst
   sustained surge ever observed at this hospital**, and must be described as a
   hypothetical stress level, not an empirically grounded one.
"""

from __future__ import annotations

import json
import tarfile
import warnings
from pathlib import Path
from typing import Any, Optional
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

# --- provenance -------------------------------------------------------------
FASTTS_VERSION = "1.0.3"
FASTTS_URL = (
    f"https://cran.r-project.org/src/contrib/fastTS_{FASTTS_VERSION}.tar.gz"
)
R_MEMBER = "fastTS/data/uihc_ed_arrivals.RData"
R_OBJECT = "uihc_ed_arrivals"
SOURCE_LABEL = (
    "UIHC ED arrivals (University of Iowa Hospitals & Clinics), "
    f"2013-07-01..2018-03-31, hourly, via CRAN fastTS {FASTTS_VERSION}"
)
LICENCE = "GPL-3 (fastTS CRAN package); counts collected by UIHC"

DEFAULT_CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / "uihc"
CACHE_CSV = "uihc_hourly.csv"
CACHE_PROVENANCE = "uihc_provenance.json"

# Scratch copies of the tarball that may already exist on this machine; reusing
# them avoids re-downloading ~400 kB when re-running experiments.
TARBALL_SEARCH_PATHS = (
    Path("/tmp/opencode/fastTS.tar.gz"),
    DEFAULT_CACHE_DIR / f"fastTS_{FASTTS_VERSION}.tar.gz",
)

# Holiday / event indicator columns carried through from the R object.
FLAG_COLS = ("xmas", "xmas2", "nye", "nyd", "thx", "thx1", "ind", "game_day")

# Acuity is NOT present in this source. The simulator's own default
# (src/environment.py EDEnvironment) is used and labelled as an assumption.
NHAMCS_DEFAULT_ACUITY_MIX = {"critical": 0.10, "urgent": 0.30, "routine": 0.60}

WEEKDAY_ORDER = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")


# --- download / extract / cache ---------------------------------------------
def _rdata_to_frame(rdata_path: Path) -> pd.DataFrame:
    """Parse a .RData file holding ``uihc_ed_arrivals`` into a DataFrame."""
    try:
        import rdata  # noqa: PLC0415  (optional dependency, imported lazily)
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise ImportError(
            "Parsing the UIHC .RData file needs the `rdata` package "
            "(pip install rdata). Re-runs that hit the CSV cache do not."
        ) from exc

    with warnings.catch_warnings():
        # rdata has no constructor for R's "Date" class and warns once per
        # column; the Date field is redundant with Year/Month/Day anyway.
        warnings.simplefilter("ignore")
        parsed = rdata.parser.parse_file(str(rdata_path))
        converted = rdata.conversion.convert(parsed)

    if R_OBJECT not in converted:
        raise KeyError(
            f"{R_OBJECT!r} not found in {rdata_path}; keys={sorted(converted)}"
        )
    return converted[R_OBJECT]


def _normalise(df: pd.DataFrame) -> pd.DataFrame:
    """Convert the raw R frame into a clean, time-ordered hourly DataFrame."""
    out = pd.DataFrame(index=df.index)
    for col in ("Year", "Month", "Day", "Hour"):
        out[col.lower()] = pd.to_numeric(df[col]).astype(int)

    out["weekday"] = df["Weekday"].astype(str)
    out["arrivals"] = pd.to_numeric(df["Arrivals"]).astype(int)
    if "temp" in df.columns:
        out["temp"] = pd.to_numeric(df["temp"]).astype(float)
    for col in FLAG_COLS:
        out[col] = (
            pd.to_numeric(df[col]).astype(int) if col in df.columns else 0
        )

    out["timestamp"] = pd.to_datetime(
        dict(
            year=out["year"],
            month=out["month"],
            day=out["day"],
            hour=out["hour"],
        )
    )
    out = out.sort_values("timestamp").reset_index(drop=True)

    dupes = int(out["timestamp"].duplicated().sum())
    if dupes:
        raise ValueError(f"UIHC series has {dupes} duplicate timestamps")
    return out


def _find_or_fetch_tarball(cache_dir: Path, allow_download: bool = True) -> Path:
    """Locate the fastTS tarball, downloading it from CRAN if necessary."""
    for candidate in TARBALL_SEARCH_PATHS:
        if candidate.exists() and candidate.stat().st_size > 0:
            return candidate
    dest = cache_dir / f"fastTS_{FASTTS_VERSION}.tar.gz"
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    if not allow_download:
        raise FileNotFoundError(
            "fastTS tarball not found and downloads are disabled. Place "
            f"{dest} manually (from {FASTTS_URL})."
        )
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = Request(FASTTS_URL, headers={"User-Agent": "arba-uihc-loader/0.3"})
    with urlopen(req, timeout=120) as resp, open(dest, "wb") as fh:  # noqa: S310
        fh.write(resp.read())
    if dest.stat().st_size == 0:
        dest.unlink(missing_ok=True)
        raise RuntimeError(f"Downloaded an empty archive from {FASTTS_URL}")
    return dest


def _extract_member(tarball: Path, dest_dir: Path) -> Path:
    """Extract only the UIHC .RData member out of the fastTS tarball."""
    target = dest_dir / Path(R_MEMBER).name
    if target.exists() and target.stat().st_size > 0:
        return target
    dest_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tarball, "r:gz") as tf:
        member = next(
            (m for m in tf.getmembers() if m.name == R_MEMBER), None
        )
        if member is None:
            names = [m.name for m in tf.getmembers()][:20]
            raise KeyError(
                f"{R_MEMBER} not in {tarball.name}; first members={names}"
            )
        src = tf.extractfile(member)
        if src is None:  # pragma: no cover - corrupt archive
            raise RuntimeError(f"Could not read {R_MEMBER} from {tarball}")
        with src, open(target, "wb") as fh:
            fh.write(src.read())
    return target


def check_uihc_available(cache_dir: str | Path = DEFAULT_CACHE_DIR) -> bool:
    """True if the parsed hourly CSV cache is present (no network needed)."""
    return (Path(cache_dir) / CACHE_CSV).exists()


def load_uihc_arrivals(
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    force_download: bool = False,
    allow_download: bool = True,
) -> pd.DataFrame:
    """Load the UIHC hourly arrival counts, downloading + caching on first use.

    Resolution order:
      1. the parsed CSV cache under ``cache_dir`` (so re-runs never re-download);
      2. an already-extracted ``uihc_ed_arrivals.RData`` under ``cache_dir``;
      3. an existing ``fastTS`` tarball in ``cache_dir`` or the scratch dir;
      4. a fresh download of ``fastTS_{FASTTS_VERSION}.tar.gz`` from CRAN.

    Args:
        cache_dir: Directory for the CSV cache, the extracted .RData and the
            provenance sidecar.  Created if absent.
        force_download: Re-parse from the tarball, ignoring the CSV cache.
        allow_download: Set False to forbid network access entirely.

    Returns:
        DataFrame of 41,640 rows sorted by ``timestamp``, one row per hour,
        with columns year, month, day, hour, weekday, arrivals, temp, the
        holiday/event indicator columns, and timestamp.

    Raises:
        FileNotFoundError: Data unavailable and ``allow_download`` is False.
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    csv_path = cache_dir / CACHE_CSV
    rdata_path = cache_dir / Path(R_MEMBER).name

    if csv_path.exists() and not force_download:
        df = pd.read_csv(csv_path, parse_dates=["timestamp"])
        df["weekday"] = df["weekday"].astype(str)
        return df

    if not rdata_path.exists() or force_download:
        rdata_path.unlink(missing_ok=True)
        tarball = _find_or_fetch_tarball(cache_dir, allow_download=allow_download)
        _extract_member(tarball, cache_dir)

    df = _normalise(_rdata_to_frame(rdata_path))
    df.to_csv(csv_path, index=False)

    provenance = {
        "source": SOURCE_LABEL,
        "url": FASTTS_URL,
        "package": f"fastTS {FASTTS_VERSION}",
        "r_object": R_OBJECT,
        "licence": LICENCE,
        "n_hours": int(len(df)),
        "date_min": str(df["timestamp"].min()),
        "date_max": str(df["timestamp"].max()),
        "total_arrivals": int(df["arrivals"].sum()),
        "mean_hourly": round(float(df["arrivals"].mean()), 4),
        "max_hourly": int(df["arrivals"].max()),
        "cache_csv": csv_path.name,
    }
    with open(cache_dir / CACHE_PROVENANCE, "w") as fh:
        json.dump(provenance, fh, indent=2)
    return df


# --- diurnal fit ------------------------------------------------------------
def fit_diurnal_sinusoid(df: pd.DataFrame) -> dict[str, Any]:
    """Least-squares sinusoid fit to the UIHC hour-of-day arrival profile.

    Fits ``lambda(h) = base * (1 + A * sin(2*pi*h/24 + phase))`` by ordinary
    least squares to the 24 hour-of-day means, matching the parameterisation of
    ``EDEnvironment.lambda_t``.

    R^2 is reported three ways because they say very different things:
      * ``r2_hour_of_day``  -- against the 24 hour-of-day means. Optimistic:
        it is 24 denoised points.
      * ``r2_raw``          -- against all 41,640 raw hourly counts. This is the
        honest headline number: it counts Poisson counting noise in the
        residual.
      * ``r2_dummies_raw``  -- 24 free hour-of-day dummies against the same raw
        counts, as an upper bound on what *any* hour-of-day model can do.
    """
    hod_mean = df.groupby("hour")["arrivals"].mean().reindex(range(24)).to_numpy(float)
    hod_hour = (
        df.groupby("hour")["hour"].mean().reindex(range(24)).to_numpy(float)
    )
    w = 2.0 * np.pi / 24.0
    X = np.column_stack([np.ones(24), np.sin(w * hod_hour), np.cos(w * hod_hour)])
    beta, *_ = np.linalg.lstsq(X, hod_mean, rcond=None)

    def _r2(y: np.ndarray, yhat: np.ndarray) -> float:
        ss_tot = float(((y - y.mean()) ** 2).sum())
        return float(1.0 - ((y - yhat) ** 2).sum() / ss_tot) if ss_tot > 0 else float("nan")

    sine_hod = X @ beta

    raw = df["arrivals"].to_numpy(float)
    t_raw = df["hour"].to_numpy(float)
    Xr = np.column_stack([np.ones(len(t_raw)), np.sin(w * t_raw), np.cos(w * t_raw)])
    Xd = np.column_stack([np.ones(len(t_raw)), np.eye(24)[df["hour"].to_numpy(int)]])
    beta_raw, *_ = np.linalg.lstsq(Xr, raw, rcond=None)
    beta_dum, *_ = np.linalg.lstsq(Xd, raw, rcond=None)

    base = float(beta[0])
    amp_abs = float(np.hypot(beta[1], beta[2]))
    phase = float(np.arctan2(beta[2], beta[1]) % (2.0 * np.pi))
    peak_hour = float(((np.pi / 2.0 - np.arctan2(beta[2], beta[1])) % (2 * np.pi)) / w)
    emp_peak_hour = int(np.argmax(hod_mean))
    emp_trough_hour = int(np.argmin(hod_mean))

    return {
        "lambda_base": base,
        "amplitude": amp_abs / base,
        "amplitude_absolute": amp_abs,
        "phase": phase,
        "peak_hour": peak_hour,
        "trough_hour": float((peak_hour + 12.0) % 24.0),
        "empirical_peak_hour": emp_peak_hour,
        "empirical_peak_rate": float(hod_mean.max()),
        "empirical_trough_hour": emp_trough_hour,
        "empirical_trough_rate": float(hod_mean.min()),
        "empirical_peak_to_trough": float(hod_mean.max() / hod_mean.min()),
        "empirical_relative_swing": float(
            (hod_mean.max() - hod_mean.min()) / hod_mean.mean()
        ),
        "r2_hour_of_day": _r2(hod_mean, sine_hod),
        "r2_raw": _r2(raw, Xr @ beta_raw),
        "r2_dummies_raw": _r2(raw, Xd @ beta_dum),
        "hour_of_day_mean": [round(float(v), 4) for v in hod_mean],
        "n_hours": int(len(df)),
    }


def _dow_factors(df: pd.DataFrame, base_rate: float) -> dict[str, float]:
    """Mean arrival rate per weekday divided by the overall mean rate."""
    means = df.groupby("weekday")["arrivals"].mean()
    order = [d for d in WEEKDAY_ORDER if d in means.index]
    order += [d for d in means.index if d not in order]
    return {str(d): round(float(means[d] / base_rate), 4) for d in order}


# --- sustained surge ratio --------------------------------------------------
def sustained_surge_ratio(
    df: pd.DataFrame,
    window_hours: int = 24,
    baseline_days: int = 14,
) -> pd.DataFrame:
    """Ratio of the trailing ``window_hours`` mean to the trailing baseline mean.

    ``ratio[t] = mean(arrivals[t-window+1 .. t]) / mean(arrivals[t-B-1 .. t-1])``

    where ``B = baseline_days * 24``. The baseline window is shifted by one hour
    so it never overlaps the measurement window: the baseline a change detector
    would actually have at time ``t`` cannot contain the excursion it is about
    to flag. (Leakage here is small -- an overlapping baseline moves the max
    ratio by ~0.004 -- but the ex-ante definition is the defensible one.)

    Returns a DataFrame indexed by timestamp with columns ``ratio``,
    ``observed_rate`` (the window mean) and ``baseline_rate``.
    """
    s = pd.Series(df["arrivals"].to_numpy(float))
    observed = s.rolling(window_hours, min_periods=window_hours).mean()
    baseline = s.shift(1).rolling(baseline_days * 24, min_periods=baseline_days * 24).mean()
    ratio = observed / baseline
    out = pd.DataFrame(
        {
            "timestamp": df["timestamp"].to_numpy(),
            "ratio": ratio.to_numpy(),
            "observed_rate": observed.to_numpy(),
            "baseline_rate": baseline.to_numpy(),
        }
    )
    out = out[np.isfinite(out["ratio"].to_numpy()) & (out["baseline_rate"].to_numpy() > 0)]
    return out.reset_index(drop=True)

def extract_surge_windows(
    df: pd.DataFrame,
    ratio_threshold: float = 1.15,
    window_hours: int = 24,
    baseline_days: int = 14,
    min_duration_hours: int = 1,
    top_k: Optional[int] = None,
) -> pd.DataFrame:
    """Extract *real* sustained surge events from the UIHC hourly series.

    An event is a maximal run of consecutive hours in which the trailing
    ``window_hours`` mean exceeds ``ratio_threshold`` times the trailing
    ``baseline_days``-day mean (both ending at the same hour, baseline
    exclusive). These replace the invented 3x/12h flash flood: they are real
    hospital events with measured magnitudes and durations.

    Args:
        df: Output of :func:`load_uihc_arrivals`.
        ratio_threshold: Sustained-surge criterion (default 1.15).
        window_hours: Length of the trailing mean in the numerator (default 24).
        baseline_days: Length of the trailing baseline (default 14).
        min_duration_hours: Drop windows shorter than this (default 1, i.e. keep
            all). Use e.g. 6 to keep only day-scale events.
        top_k: If given, keep only the ``top_k`` events by peak ratio.

    Returns:
        DataFrame sorted by ``peak_ratio`` descending, with columns event_id,
        start, end, duration_hours, peak_ratio, mean_ratio, baseline_rate,
        peak_observed_rate, arrivals_total, arrivals_excess, weekday.
    """
    ratio_df = sustained_surge_ratio(
        df, window_hours=window_hours, baseline_days=baseline_days
    )
    if ratio_df.empty:
        return pd.DataFrame(
            columns=[
                "event_id", "start", "end", "duration_hours", "peak_ratio",
                "mean_ratio", "baseline_rate", "peak_observed_rate",
                "arrivals_total", "arrivals_excess", "weekday",
            ]
        )

    flag = (ratio_df["ratio"].to_numpy() > ratio_threshold).astype(int)
    starts = list(np.where(np.diff(flag) == 1)[0] + 1)
    ends = list(np.where(np.diff(flag) == -1)[0])
    if flag[0]:
        starts = [0] + starts
    if flag[-1]:
        ends = ends + [len(flag) - 1]

    rows = []
    for start, end in zip(starts, ends):
        span = ratio_df.iloc[start : end + 1]
        duration = int(end - start + 1)
        if duration < min_duration_hours:
            continue
        peak_row = span.loc[span["ratio"].idxmax()]
        baseline = float(span["baseline_rate"].mean())
        excess = float((span["ratio"].to_numpy() - 1.0).sum() * baseline)
        rows.append(
            {
                "start": pd.Timestamp(span["timestamp"].iloc[0]),
                "end": pd.Timestamp(span["timestamp"].iloc[-1]),
                "duration_hours": duration,
                "peak_ratio": round(float(span["ratio"].max()), 4),
                "mean_ratio": round(float(span["ratio"].mean()), 4),
                "baseline_rate": round(baseline, 3),
                "peak_observed_rate": round(float(peak_row["observed_rate"]), 3),
                "arrivals_total": int(
                    df.loc[
                        (df["timestamp"] >= span["timestamp"].iloc[0])
                        & (df["timestamp"] <= span["timestamp"].iloc[-1]),
                        "arrivals",
                    ].sum()
                ),
                "arrivals_excess": round(excess, 1),
                "weekday": str(span["timestamp"].iloc[0].strftime("%a")),
            }
        )

    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out = out.sort_values(["peak_ratio", "duration_hours"], ascending=False)
    if top_k is not None:
        out = out.head(top_k)
    return out.reset_index(drop=True).rename_axis("event_id").reset_index()


# --- top-level calibration --------------------------------------------------
def calibrate_from_uihc(
    df: Optional[pd.DataFrame] = None,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    ratio_threshold: float = 1.15,
) -> dict[str, Any]:
    """Calibrate ARBA's arrival model from the real UIHC hourly series.

    Returns a dict whose core keys match
    ``src.mimic_calibrator.get_mimic_calibrated_params()`` (``lambda_base``,
    ``amplitude``, ``phase``, ``acuity_mix``, ``source``) so the two are
    directly comparable, plus UIHC-specific diagnostics:
    ``dow_factor``, ``n_hours``, ``date_range``, ``surge_quantiles``,
    ``fit_r2``, ``peak_hour``, ``empirical_peak_hour``,
    ``empirical_peak_to_trough``, ``n_surge_windows`` and ``max_surge_ratio``.

    Acuity is NOT identifiable from this source (no triage field); ``acuity_mix``
    falls back to the NHAMCS-style default and is tagged
    ``acuity_mix_source`` accordingly. See the module docstring for the honest
    reading of amplitude, phase and R^2.
    """
    if df is None:
        df = load_uihc_arrivals(cache_dir=cache_dir)
    fit = fit_diurnal_sinusoid(df)
    base_rate = float(df["arrivals"].mean())
    ratio_df = sustained_surge_ratio(df)
    windows = extract_surge_windows(df, ratio_threshold=ratio_threshold)

    ratios = ratio_df["ratio"].to_numpy()
    quantiles = {
        f"p{pct}": round(float(np.percentile(ratios, pct)), 4)
        for pct in (50, 90, 95, 99)
    }
    quantiles["max"] = round(float(ratios.max()), 4)
    quantiles["min"] = round(float(ratios.min()), 4)

    params: dict[str, Any] = {
        # --- same shape as get_mimic_calibrated_params() ---
        "lambda_base": fit["lambda_base"],
        "amplitude": fit["amplitude"],
        "amplitude_absolute": fit["amplitude_absolute"],
        "phase": fit["phase"],
        "acuity_mix": dict(NHAMCS_DEFAULT_ACUITY_MIX),
        "source": SOURCE_LABEL,
        # --- UIHC extras ---
        "dow_factor": _dow_factors(df, base_rate),
        "n_hours": fit["n_hours"],
        "n_days": int(df["timestamp"].dt.normalize().nunique()),
        "n_arrivals": int(df["arrivals"].sum()),
        "date_range": [
            str(df["timestamp"].min()),
            str(df["timestamp"].max()),
        ],
        "surge_quantiles": quantiles,
        "fit_r2": {
            "sine_hour_of_day": round(fit["r2_hour_of_day"], 4),
            "sine_raw": round(fit["r2_raw"], 4),
            "dummies_raw": round(fit["r2_dummies_raw"], 4),
        },
        "peak_hour": round(fit["peak_hour"], 2),
        "trough_hour": round(fit["trough_hour"], 2),
        "empirical_peak_hour": fit["empirical_peak_hour"],
        "empirical_peak_rate": fit["empirical_peak_rate"],
        "empirical_trough_hour": fit["empirical_trough_hour"],
        "empirical_trough_rate": fit["empirical_trough_rate"],
        "empirical_peak_to_trough": round(fit["empirical_peak_to_trough"], 3),
        "empirical_relative_swing": round(fit["empirical_relative_swing"], 4),
        "acuity_mix_source": "assumed_nhamcs_default_not_observable_in_uihc",
        "surge_threshold": ratio_threshold,
        "n_surge_windows": int(len(windows)),
        "max_surge_ratio": (
            round(float(windows["peak_ratio"].max()), 4) if len(windows) else float("nan")
        ),
        "max_surge_duration_hours": (
            int(windows["duration_hours"].max()) if len(windows) else 0
        ),
        "licence": LICENCE,
        "url": FASTTS_URL,
        "hour_of_day_mean": fit["hour_of_day_mean"],
    }
    return params
