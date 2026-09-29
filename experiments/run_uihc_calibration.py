"""Calibrate ARBA's arrival model from REAL UIHC ED arrival counts.

Uses the University of Iowa Hospital hourly ED arrival series (41,640 hours,
2013-07-01..2018-03-31) shipped in CRAN `fastTS` 1.0.3 -- public, anonymous,
no credentialing. See ``src/uihc_loader.py`` for provenance and caveats.

Writes:
  results/uihc_calibration.csv   fitted parameters + fit quality (long format)
  results/uihc_surges.csv        empirically extracted sustained-surge events

Usage:
    python -m experiments.run_uihc_calibration
    python -m experiments.run_uihc_calibration --threshold 1.20 --top 200
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.manifest import write_manifest
from src.uihc_loader import (
    DEFAULT_CACHE_DIR,
    SOURCE_LABEL,
    calibrate_from_uihc,
    extract_surge_windows,
    fit_diurnal_sinusoid,
    load_uihc_arrivals,
)

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"

# The scenario magnitudes this replaces are invented; these are measured.
SYNTHETIC_FLASH_FLOOD_MULT = 3.0
SYNTHETIC_FLASH_FLOOD_HOURS = 12


def _fmt(value) -> str:
    if isinstance(value, float):
        return f"{value:.6g}"
    if isinstance(value, dict):
        return "; ".join(f"{k}={v}" for k, v in value.items())
    if isinstance(value, list):
        return "; ".join(str(v) for v in value)
    return str(value)


def main() -> None:
    parser = argparse.ArgumentParser(description="UIHC real-data calibration")
    parser.add_argument(
        "--threshold", type=float, default=1.15,
        help="Sustained-surge ratio threshold (default 1.15)",
    )
    parser.add_argument(
        "--min-duration", type=int, default=1,
        help="Minimum sustained-surge duration in hours (default 1 = keep all)",
    )
    parser.add_argument(
        "--top", type=int, default=None,
        help="If set, keep only the N highest-peak surge events in the CSV",
    )
    parser.add_argument(
        "--cache-dir", type=str, default=str(DEFAULT_CACHE_DIR),
        help="Where the parsed hourly CSV cache lives",
    )
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=== UIHC real-data calibration ===")
    df = load_uihc_arrivals(cache_dir=args.cache_dir)
    print(f"Source: {SOURCE_LABEL}")
    print(f"  {len(df):,} hourly observations "
          f"{df['timestamp'].min()} .. {df['timestamp'].max()}")
    print(f"  {int(df['arrivals'].sum()):,} arrivals, "
          f"mean {df['arrivals'].mean():.3f}/hr, max {int(df['arrivals'].max())}/hr")

    params = calibrate_from_uihc(df=df, ratio_threshold=args.threshold)
    fit = fit_diurnal_sinusoid(df)
    windows = extract_surge_windows(
        df, ratio_threshold=args.threshold, min_duration_hours=args.min_duration
    )

    # --- honest comparison against the previously assumed values -----------
    prev_amp, prev_phase = 0.3, np.pi / 2
    print()
    print("--- Diurnal fit (least squares on 24 hour-of-day means) ---")
    print(f"  lambda_base            = {params['lambda_base']:.4f} arrivals/hr")
    print(f"  amplitude (relative)   = {params['amplitude']:.4f}   "
          f"(ARBA default was {prev_amp} -> {params['amplitude'] / prev_amp:.2f}x)")
    print(f"  amplitude (absolute)   = {params['amplitude_absolute']:.4f} arrivals/hr")
    print(f"  phase                  = {params['phase']:.4f} rad "
          f"(ARBA default was {prev_phase:.4f})")
    print(f"  fitted peak hour       = {params['peak_hour']:.2f}")
    print(f"  empirical peak hour    = {params['empirical_peak_hour']} "
          f"({params['empirical_peak_rate']:.2f}/hr);  "
          f"trough {params['empirical_trough_hour']} "
          f"({params['empirical_trough_rate']:.2f}/hr)")
    print(f"  peak/trough ratio      = {params['empirical_peak_to_trough']:.2f}x "
          f"(relative swing {params['empirical_relative_swing']:.2f})")
    print("  R^2:")
    print(f"    sinusoid vs 41,640 raw hourly counts = {params['fit_r2']['sine_raw']:.4f}  <-- headline")
    print(f"    24 hour-of-day dummies vs raw counts = {params['fit_r2']['dummies_raw']:.4f}  <-- ceiling")
    print(f"    sinusoid vs 24 hour-of-day means     = {params['fit_r2']['sine_hour_of_day']:.4f}"
          "  (optimistic: 24 denoised points)")
    print()
    print("--- Day-of-week factors (rate / overall mean) ---")
    print("  " + "  ".join(f"{k}:{v:.3f}" for k, v in params["dow_factor"].items()))
    print()
    print(f"--- Sustained surge ratio (24h mean / trailing 14d baseline, "
          f"threshold {args.threshold}) ---")
    sq = params["surge_quantiles"]
    print(f"  quantiles: p50={sq['p50']}  p90={sq['p90']}  "
          f"p95={sq['p95']}  p99={sq['p99']}  max={sq['max']}")
    print(f"  {len(windows)} windows found; largest peak ratio "
          f"{windows['peak_ratio'].max():.4f} lasting "
          f"{int(windows.loc[windows['peak_ratio'].idxmax(), 'duration_hours'])}h")
    print(f"  ARBA's synthetic flash_flood is {SYNTHETIC_FLASH_FLOOD_MULT}x for "
          f"{SYNTHETIC_FLASH_FLOOD_HOURS}h = "
          f"{SYNTHETIC_FLASH_FLOOD_MULT / windows['peak_ratio'].max():.2f}x the "
          "worst real sustained surge ever observed here")

    # --- write results ----------------------------------------------------
    cal_path = RESULTS_DIR / "uihc_calibration.csv"
    rows: list[dict[str, str]] = []

    def add(param: str, value, note: str = "") -> None:
        rows.append({"parameter": param, "value": _fmt(value), "note": note})

    add("source", params["source"])
    add("licence", params["licence"])
    add("url", params["url"])
    add("n_hours", params["n_hours"], "hourly arrival counts")
    add("n_days", params["n_days"])
    add("n_arrivals", params["n_arrivals"])
    add("date_range_start", params["date_range"][0])
    add("date_range_end", params["date_range"][1])
    add("lambda_base", round(params["lambda_base"], 6), "arrivals/hr (OLS intercept)")
    add("amplitude", round(params["amplitude"], 6),
        "relative; ARBA default 0.30 -- this is ~2x larger")
    add("amplitude_absolute", round(params["amplitude_absolute"], 6), "arrivals/hr")
    add("phase", round(params["phase"], 6),
        "rad; lambda=base*(1+A*sin(2pi*t/24+phase)); ARBA default pi/2=1.5708")
    add("peak_hour", round(params["peak_hour"], 4), "fitted sinusoid peak (late afternoon)")
    add("trough_hour", round(params["trough_hour"], 4))
    add("empirical_peak_hour", params["empirical_peak_hour"])
    add("empirical_peak_rate", round(params["empirical_peak_rate"], 4))
    add("empirical_trough_hour", params["empirical_trough_hour"])
    add("empirical_trough_rate", round(params["empirical_trough_rate"], 4))
    add("empirical_peak_to_trough", params["empirical_peak_to_trough"])
    add("empirical_relative_swing", params["empirical_relative_swing"],
        "(peak-trough)/mean; the sinusoid only reaches 2A=1.17... see amplitude")
    add("fit_r2_sine_raw", params["fit_r2"]["sine_raw"],
        "sinusoid vs 41,640 raw hourly counts -- headline fit quality")
    add("fit_r2_dummies_raw", params["fit_r2"]["dummies_raw"],
        "24 free hour-of-day dummies vs raw counts -- ceiling for any diurnal model")
    add("fit_r2_sine_hour_of_day", params["fit_r2"]["sine_hour_of_day"],
        "sinusoid vs 24 hour-of-day means; OPTIMISTIC (24 denoised points)")
    add("dow_factor", params["dow_factor"], "weekday mean rate / overall mean rate")
    add("surge_ratio_definition",
        f"mean(arrivals[t-23..t]) / mean(arrivals[t-336..t-1]); threshold "
        f"{args.threshold}")
    for k, v in params["surge_quantiles"].items():
        add(f"surge_ratio_{k}", v)
    add("n_surge_windows", params["n_surge_windows"])
    add("max_surge_ratio", params["max_surge_ratio"], "worst real sustained surge")
    add("max_surge_duration_hours", params["max_surge_duration_hours"])
    add("synthetic_flash_flood_mult", SYNTHETIC_FLASH_FLOOD_MULT,
        "for comparison -- INVENTED, not observed")
    add("synthetic_flash_flood_hours", SYNTHETIC_FLASH_FLOOD_HOURS)
    add("acuity_mix", params["acuity_mix"], params["acuity_mix_source"])
    for h in range(24):
        add(f"hod_observed_h{h:02d}", fit["hour_of_day_mean"][h], "mean arrivals/hr")
    sine = fit["lambda_base"] * (
        1.0
        + fit["amplitude"]
        * np.sin(2 * np.pi * np.arange(24) / 24.0 + fit["phase"])
    )
    for h in range(24):
        add(f"hod_sinefit_h{h:02d}", round(float(sine[h]), 4), "fitted sinusoid, arrivals/hr")

    import csv as _csv

    with open(cal_path, "w", newline="") as fh:
        w = _csv.DictWriter(fh, fieldnames=["parameter", "value", "note"])
        w.writeheader()
        w.writerows(rows)
    surge_path = RESULTS_DIR / "uihc_surges.csv"
    written = windows.head(args.top) if args.top else windows
    written.to_csv(surge_path, index=False)

    common = {
        "source": params["source"],
        "url": params["url"],
        "n_hours": params["n_hours"],
        "date_range": params["date_range"],
        "surge_ratio_threshold": args.threshold,
        "surge_window_hours": 24,
        "surge_baseline_days": 14,
        "min_duration_hours": args.min_duration,
    }
    write_manifest(
        cal_path,
        params={**common, "lambda_base": params["lambda_base"],
                "amplitude": params["amplitude"], "phase": params["phase"],
                "fit_r2": params["fit_r2"]},
        seeds=[],
        extra={
            "deterministic": True,
            "note": "No RNG: every value is a least-squares fit to observed data.",
        },
    )
    write_manifest(
        surge_path,
        params={**common, "top": args.top,
                "n_windows_written": int(len(written))},
        seeds=[],
        extra={
            "deterministic": True,
            "note": "No RNG: windows are contiguous runs extracted from UIHC counts.",
        },
    )

    print()
    print(f"Wrote {cal_path} ({len(rows)} parameter rows)")
    print(f"Wrote {surge_path} ({len(written)} surge events)")
    print()
    print("Top 10 real sustained surges (peak ratio x duration):")
    with pd_option():
        print(written.head(10).to_string(index=False))


class pd_option:
    """Local pandas display options (kept tiny so this script has no global state)."""

    def __enter__(self):
        import pandas as pd

        self._ctx = pd.option_context(
            "display.max_columns", None, "display.width", 200
        )
        return self._ctx.__enter__()

    def __exit__(self, *exc):
        return self._ctx.__exit__(*exc)


if __name__ == "__main__":
    main()
