"""Tests for the real-data UIHC loader and the empirical_surge scenario.

These tests need the parsed UIHC hourly CSV cache under ``data/uihc/``. The
first run of ``load_uihc_arrivals`` builds it (from an already-downloaded
``fastTS`` tarball, or from CRAN); every later run reads the cache and needs
neither ``rdata`` nor the network. If neither the cache nor the tarball is
available the tests skip rather than fail, so an offline clone stays green.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.uihc_loader import (
    CACHE_CSV,
    DEFAULT_CACHE_DIR,
    TARBALL_SEARCH_PATHS,
    calibrate_from_uihc,
    extract_surge_windows,
    fit_diurnal_sinusoid,
    load_uihc_arrivals,
    sustained_surge_ratio,
)


def _data_available() -> bool:
    return (Path(DEFAULT_CACHE_DIR) / CACHE_CSV).exists() or any(
        p.exists() for p in TARBALL_SEARCH_PATHS
    )


requires_data = pytest.mark.skipif(
    not _data_available(),
    reason=(
        "UIHC data not cached; run `python -m experiments.run_uihc_calibration` "
        "once with network access to populate data/uihc/."
    ),
)


@pytest.fixture(scope="module")
def uihc_df() -> pd.DataFrame:
    """The UIHC hourly frame, loaded once for the whole module."""
    return load_uihc_arrivals()


@pytest.fixture(scope="module")
def uihc_params(uihc_df: pd.DataFrame) -> dict:
    return calibrate_from_uihc(df=uihc_df)


# --- loader -----------------------------------------------------------------
@requires_data
def test_loader_returns_full_hourly_series(uihc_df):
    """41,640 gap-free hourly counts spanning 2013-07-01..2018-03-31."""
    assert len(uihc_df) == 41_640
    assert {"timestamp", "arrivals", "hour", "weekday"}.issubset(uihc_df.columns)
    ts = uihc_df["timestamp"]
    assert ts.is_monotonic_increasing
    assert ts.duplicated().sum() == 0
    gaps = ts.diff().dropna().unique()
    assert list(gaps) == [pd.Timedelta(hours=1)], f"series has gaps: {gaps}"
    assert str(ts.min()) == "2013-07-01 00:00:00"
    assert str(ts.max()) == "2018-03-31 23:00:00"
    assert (uihc_df["arrivals"] >= 0).all()


@requires_data
def test_loader_reads_from_cache_without_network(uihc_df, tmp_path):
    """A second load (and a load into a fresh cache dir) hits the CSV cache.

    ``allow_download=False`` makes any network access a hard error, so passing
    it proves the cache path -- not a download -- satisfied the call.
    """
    cached_dir = Path(DEFAULT_CACHE_DIR)
    if not (cached_dir / CACHE_CSV).exists():
        pytest.skip("CSV cache absent (data came straight from the tarball)")

    again = load_uihc_arrivals(allow_download=False)
    pd.testing.assert_frame_equal(again, uihc_df)

    # Copy the cache into an isolated dir and load from there, offline.
    isolated = tmp_path / "uihc"
    isolated.mkdir()
    (isolated / CACHE_CSV).write_bytes((cached_dir / CACHE_CSV).read_bytes())
    from_cache = load_uihc_arrivals(cache_dir=isolated, allow_download=False)
    assert len(from_cache) == 41_640
    assert float(from_cache["arrivals"].mean()) == pytest.approx(6.6275, abs=1e-3)


# --- fit --------------------------------------------------------------------
@requires_data
def test_diurnal_fit_shape_matches_mimic_calibrator(uihc_params):
    """calibrate_from_uihc exposes the same core keys as get_mimic_calibrated_params."""
    from src.mimic_calibrator import get_mimic_calibrated_params

    mimic_keys = {"lambda_base", "amplitude", "phase", "acuity_mix", "source"}
    assert mimic_keys.issubset(uihc_params.keys())
    # And the shared keys carry the same *types* as the MIMIC calibrator's.
    mimic_params = get_mimic_calibrated_params()
    for key in ("lambda_base", "amplitude", "phase"):
        assert isinstance(uihc_params[key], float)
        assert isinstance(mimic_params[key], float)
    assert isinstance(uihc_params["acuity_mix"], dict)
    assert abs(sum(uihc_params["acuity_mix"].values()) - 1.0) < 1e-6


@requires_data
def test_fitted_amplitude_is_about_twice_the_old_assumption(uihc_params):
    """UIHC's real diurnal swing is ~0.59, roughly 2x the 0.3 ARBA assumed."""
    assert 0.45 < uihc_params["amplitude"] < 0.70
    assert uihc_params["amplitude"] > 2 * 0.30 * 0.9
    assert uihc_params["amplitude"] <= 1.0
    # Peak-to-trough on the empirical profile is even larger than 2A.
    assert uihc_params["empirical_peak_to_trough"] > 3.0
    assert uihc_params["empirical_relative_swing"] > 1.0


@requires_data
def test_peak_is_late_afternoon_not_midnight(uihc_params):
    """phase moves the peak from hour 6 (default pi/2) to mid/late afternoon."""
    assert 12.0 < uihc_params["peak_hour"] < 18.0
    assert uihc_params["empirical_peak_hour"] == 17
    assert uihc_params["empirical_peak_rate"] > uihc_params["empirical_trough_rate"]


@requires_data
def test_fit_quality_reported_honestly(uihc_df, uihc_params):
    """Sinusoid R^2 is ~0.50 raw, barely below 0.53 for free hour-of-day dummies."""
    fit = fit_diurnal_sinusoid(uihc_df)
    assert 0.45 < fit["r2_raw"] < 0.55
    assert 0.48 < fit["r2_dummies_raw"] < 0.58
    # The sinusoid is a worse functional form than 24 free dummies...
    assert fit["r2_raw"] < fit["r2_dummies_raw"]
    # ...but only slightly: the signal is roughly half diurnal shape.
    assert fit["r2_dummies_raw"] - fit["r2_raw"] < 0.05
    assert uihc_params["fit_r2"]["sine_raw"] == pytest.approx(fit["r2_raw"], abs=1e-4)


@requires_data
def test_lambda_base_matches_observed_mean_rate(uihc_df, uihc_params):
    assert uihc_params["lambda_base"] == pytest.approx(
        float(uihc_df["arrivals"].mean()), abs=1e-6
    )
    assert uihc_params["n_hours"] == 41_640
    assert uihc_params["n_arrivals"] == int(uihc_df["arrivals"].sum())


@requires_data
def test_dow_factor_is_a_multiplicative_index(uihc_params):
    dow = uihc_params["dow_factor"]
    assert set(dow) == {"Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"}
    assert all(0.9 < v < 1.1 for v in dow.values())
    # Monday is the busiest day, Saturday the quietest, in this series.
    assert dow["Mon"] == max(dow.values())
    assert dow["Sat"] == min(dow.values())


# --- surges -----------------------------------------------------------------
@requires_data
def test_surge_ratio_is_centred_on_one(uihc_df):
    ratio = sustained_surge_ratio(uihc_df)
    assert len(ratio) > 41_000  # only the first 336 hours are un-evaluable
    median = float(ratio["ratio"].median())
    assert 0.95 < median < 1.05, f"median ratio should be ~1, got {median}"
    # Real sustained surges are mild: the 99th percentile is well under 2x.
    assert float(ratio["ratio"].quantile(0.99)) < 1.35
    assert float(ratio["ratio"].max()) < 2.0


@requires_data
def test_extract_surge_windows_returns_contiguous_windows(uihc_df):
    windows = extract_surge_windows(uihc_df, ratio_threshold=1.15)
    assert not windows.empty
    assert (
        windows["peak_ratio"].to_numpy()[:-1] >= windows["peak_ratio"].to_numpy()[1:]
    ).all(), "rows must be sorted by peak ratio descending"

    idx = uihc_df.set_index("timestamp")["arrivals"]
    for row in windows.itertuples():
        start, end = pd.Timestamp(row.start), pd.Timestamp(row.end)
        assert end >= start
        # Contiguous: duration in hours == number of hourly timestamps spanned.
        span = idx.loc[start:end]
        assert len(span) == row.duration_hours
        assert (span.index.to_series().diff().dropna() == pd.Timedelta(hours=1)).all()
        assert row.peak_ratio > 1.15


@requires_data
def test_surge_windows_respect_threshold_and_duration_filter(uihc_df):
    loose = extract_surge_windows(uihc_df, ratio_threshold=1.15, min_duration_hours=1)
    tight = extract_surge_windows(uihc_df, ratio_threshold=1.15, min_duration_hours=6)
    assert len(tight) < len(loose)
    assert (tight["duration_hours"] >= 6).all()
    # A stricter threshold yields fewer, not more, events.
    stricter = extract_surge_windows(uihc_df, ratio_threshold=1.30, min_duration_hours=1)
    assert len(stricter) < len(loose)
    assert stricter["peak_ratio"].min() > 1.30


@requires_data
def test_real_surges_are_mild_versus_the_synthetic_flash_flood(uihc_df):
    """The worst real surge is far below the invented 3.0x / 12h flash flood."""
    windows = extract_surge_windows(uihc_df, ratio_threshold=1.15)
    worst = float(windows["peak_ratio"].max())
    assert 1.2 < worst < 1.5, f"worst real sustained surge was {worst}"
    assert worst < 3.0 / 1.5  # synthetic flash flood is >=1.5x worse


@requires_data
def test_top_k_limits_surge_rows(uihc_df):
    top3 = extract_surge_windows(uihc_df, min_duration_hours=6, top_k=3)
    assert len(top3) == 3
    assert top3["event_id"].tolist() == [0, 1, 2]


# --- empirical_surge scenario ----------------------------------------------
@requires_data
def test_empirical_surge_scenario_runs():
    """The empirical_surge replay runs end to end and returns the right schema."""
    from experiments.run_stress_tests import run_empirical_surge

    df = run_empirical_surge(
        n_reps=2,
        duration=72.0,
        out_path=Path(__file__).resolve().parent.parent
        / "results"
        / "stress_empirical_surge_test.csv",
    )
    try:
        assert set(df["scenario"]) == {"baseline", "empirical_surge"}
        assert len(df) == 2 * 2 * 2  # 2 scenarios x 2 policies x 2 reps
        assert (df["n_patients"] > 0).all()
        # The real surge must actually bite: it is not a no-op.
        base = df[df["scenario"] == "baseline"]["total_cost"].mean()
        surge = df[df["scenario"] == "empirical_surge"]["total_cost"].mean()
        assert surge > base
    finally:
        out = (
            Path(__file__).resolve().parent.parent
            / "results"
            / "stress_empirical_surge_test.csv"
        )
        for p in (out, out.with_suffix(out.suffix + ".manifest.json")):
            p.unlink(missing_ok=True)


@requires_data
def test_empirical_surge_uses_real_magnitude_and_duration():
    """The scenario's surge_mult/duration come from an actual UIHC window."""
    from experiments.run_stress_tests import SCENARIOS, get_empirical_surge

    params, provenance = get_empirical_surge(event=0)
    assert 1.0 < params["surge_mult"] < 2.0
    assert params["surge_mult"] < SCENARIOS["flash_flood"]["surge_mult"]
    assert 1 <= params["surge_duration"] <= 48
    assert params["surge_start"] == 24
    assert provenance["uihc_event_peak_ratio"] == pytest.approx(
        params["surge_mult"], abs=1e-6
    )
    assert provenance["uihc_event_arrivals_excess"] > 0
    assert str(provenance["uihc_event_start"]).startswith("201")


@requires_data
def test_empirical_surge_does_not_touch_existing_scenarios():
    """Guard: the addition must not have modified the four published scenarios."""
    from experiments.run_stress_tests import SCENARIOS

    assert set(SCENARIOS) == {
        "baseline", "flash_flood", "creeping_crisis", "acuity_flip",
    }
    assert SCENARIOS["baseline"]["surge_mult"] == 1.0
    assert SCENARIOS["flash_flood"]["surge_mult"] == 3.0
    assert SCENARIOS["flash_flood"]["surge_duration"] == 12
    assert SCENARIOS["creeping_crisis"]["surge_mult"] == 2.5
    assert SCENARIOS["acuity_flip"]["surge_mult"] == 2.0
    assert not np.isnan(SCENARIOS["flash_flood"]["surge_start"] * 1.0)
