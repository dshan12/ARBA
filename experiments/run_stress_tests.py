from pathlib import Path

import numpy as np
import pandas as pd

from experiments.manifest import write_manifest
from src.environment import EDEnvironment
from src.oracle import HindsightOracle
from src.patient import ACUITY_WEIGHTS, Acuity
from src.policies import AdaptivePolicy, RobustPolicy

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"

EPOCH_HOURS = 8
DURATION = 48.0
B_MAX = 20
N_REPS = 30
LAMBDA_BASE = 10.0

# Keep the historical keys for saved CSVs and downstream scripts.
SCENARIO_LABELS = {
    "baseline": "Baseline",
    "flash_flood": "12-hour 3x surge",
    "creeping_crisis": "Sustained 2.5x step",
    "acuity_flip": "2x surge, high-acuity mix",
}

SCENARIOS = {
    "baseline": {
        "surge_start": None,
        "surge_mult": 1.0,
        "surge_duration": 0,
    },
    "flash_flood": {
        "surge_start": 24,
        "surge_mult": 3.0,
        "surge_duration": 12,
    },
    "creeping_crisis": {
        "surge_start": 12,
        "surge_mult": 2.5,
        "surge_duration": 36,
    },
    "acuity_flip": {
        "surge_start": 24,
        "surge_mult": 2.0,
        "surge_duration": 24,
        "acuity_composition": {
            Acuity.CRITICAL: 0.25,
            Acuity.URGENT: 0.45,
            Acuity.ROUTINE: 0.30,
        },
    },
}


def get_hourly_counts(patients, duration):
    n_hours = int(np.ceil(duration))
    counts = np.zeros(n_hours, dtype=int)
    for p in patients:
        h = int(p.arrival_time)
        if h < n_hours:
            counts[h] += 1
    return counts


def compute_epoch_costs(patients, duration, epoch_hours):
    n_epochs = int(np.ceil(duration / epoch_hours))
    costs = np.zeros(n_epochs)
    for p in patients:
        epoch = int(p.arrival_time // epoch_hours)
        if epoch < n_epochs:
            if getattr(p, "diverted", False):
                costs[epoch] += float(getattr(p, "divert_cost", 4.0))
                continue
            w = duration if p.service_start is None else p.wait_time
            costs[epoch] += ACUITY_WEIGHTS[p.acuity] * w
    return costs


def compute_acuity_waits(patients, duration):
    """Per-acuity wait stats for the equity diagnostic.

    Diverted patients are EXCLUDED from the wait statistics (counted in
    n_diverted instead); non-diverted patients never served are assigned
    wait=duration, consistent with compute_epoch_costs.
    """
    stats = {}
    for ac in Acuity:
        waits = []
        n_diverted = 0
        for p in patients:
            if p.acuity is not ac:
                continue
            if getattr(p, "diverted", False):
                n_diverted += 1
                continue
            waits.append(duration if p.service_start is None else p.wait_time)
        stats[ac] = {
            "mean_wait": round(float(np.mean(waits)), 2) if waits else np.nan,
            "max_wait": round(float(np.max(waits)), 2) if waits else np.nan,
            "n": len(waits),
            "n_diverted": n_diverted,
        }
    return stats


def run_single(scenario_params, policy_type, seed, surge_start=None, policy_kwargs=None):
    kwargs = dict(scenario_params)
    env = EDEnvironment(
        B_max=B_MAX,
        lambda_base=LAMBDA_BASE,
        seed=seed,
        **kwargs,
    )

    if policy_type == "robust":
        policy = RobustPolicy(lambda_adv=LAMBDA_BASE, B_max=B_MAX)
    else:
        ak = dict(policy_kwargs or {})
        ak.setdefault("threshold", 5.0)
        policy = AdaptivePolicy(lambda_adv=LAMBDA_BASE, B_max=B_MAX, **ak)
        # Lets detection_delay/false_alarm properties attribute triggers.
        policy.surge_start_time = surge_start

    patients = env.run(duration=DURATION, allocation_policy=policy)
    return patients, policy, env


def compute_cusum_metrics(policy, patients, duration, surge_start):
    """Detection metrics from triggers recorded DURING the simulation.

    The policy's CUSUM is fed hourly counts by EDEnvironment.run (closed
    loop), so trigger_times below already had causal effect on admissions.
    This function only reads them — it must NOT call policy.update().
    """
    trigger_hour = float(policy.trigger_times[0]) if policy.trigger_times else None

    detect_delay = np.nan
    false_alarm = np.nan
    if trigger_hour is not None:
        if surge_start is not None and surge_start > 0:
            if trigger_hour >= surge_start:
                detect_delay = trigger_hour - surge_start
            else:
                false_alarm = 1.0
        else:
            false_alarm = 1.0
    else:
        detect_delay = np.nan
        false_alarm = 0.0

    return detect_delay, false_alarm, trigger_hour


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary_rows = []
    epoch_rows = []
    acuity_rows = []

    n_epochs = int(np.ceil(DURATION / EPOCH_HOURS))

    base_seed = 1000
    for scenario_name, scenario_params in SCENARIOS.items():
        surge_start = scenario_params.get("surge_start")
        print(f"  Scenario: {scenario_name}")

        for rep in range(N_REPS):
            seed = base_seed + rep

            pat_r, pol_r, env_r = run_single(scenario_params, "robust", seed)
            pat_a, pol_a, env_a = run_single(
                scenario_params, "adaptive", seed, surge_start=surge_start
            )

            oracle = HindsightOracle(B_max=B_MAX)
            V_star = oracle.compute_optimal(pat_r, total_time=DURATION)

            epoch_r = compute_epoch_costs(pat_r, DURATION, EPOCH_HOURS)
            epoch_a = compute_epoch_costs(pat_a, DURATION, EPOCH_HOURS)

            cost_r = float(np.sum(epoch_r))
            cost_a = float(np.sum(epoch_a))

            regret_r = cost_r - V_star if V_star != 0 else cost_r
            regret_a = cost_a - V_star if V_star != 0 else cost_a

            detect_delay_a, false_alarm_a, _ = compute_cusum_metrics(
                pol_a, pat_a, DURATION, surge_start
            )

            summary_rows.append({
                "scenario": scenario_name,
                "policy": "robust",
                "rep": rep,
                "total_cost": round(cost_r, 2),
                "V_star": round(V_star, 2),
                "regret": round(regret_r, 2),
                "detect_delay": np.nan,
                "false_alarm": np.nan,
                "n_patients": len(pat_r),
            })
            summary_rows.append({
                "scenario": scenario_name,
                "policy": "adaptive",
                "rep": rep,
                "total_cost": round(cost_a, 2),
                "V_star": round(V_star, 2),
                "regret": round(regret_a, 2),
                "detect_delay": (
                    round(detect_delay_a, 2) if not np.isnan(detect_delay_a) else np.nan
                ),
                "false_alarm": (
                    round(false_alarm_a, 2) if not np.isnan(false_alarm_a) else np.nan
                ),
                "n_patients": len(pat_a),
            })

            for pol_name, pats in (("robust", pat_r), ("adaptive", pat_a)):
                for ac, s in compute_acuity_waits(pats, DURATION).items():
                    acuity_rows.append({
                        "scenario": scenario_name,
                        "policy": pol_name,
                        "rep": rep,
                        "acuity": ac.value,
                        "mean_wait": s["mean_wait"],
                        "max_wait": s["max_wait"],
                        "n": s["n"],
                        "n_diverted": s["n_diverted"],
                    })

            for e in range(n_epochs):
                cum_regret_r = float(np.sum(epoch_r[: e + 1])) - V_star
                cum_regret_a = float(np.sum(epoch_a[: e + 1])) - V_star
                epoch_rows.append({
                    "scenario": scenario_name,
                    "policy": "robust",
                    "rep": rep,
                    "epoch": e,
                    "epoch_cost": round(float(epoch_r[e]), 2),
                    "cumulative_regret": (
                        round(cum_regret_r, 2) if V_star != 0
                        else round(float(np.sum(epoch_r[: e + 1])), 2)
                    ),
                })
                epoch_rows.append({
                    "scenario": scenario_name,
                    "policy": "adaptive",
                    "rep": rep,
                    "epoch": e,
                    "epoch_cost": round(float(epoch_a[e]), 2),
                    "cumulative_regret": (
                        round(cum_regret_a, 2) if V_star != 0
                        else round(float(np.sum(epoch_a[: e + 1])), 2)
                    ),
                })

    df_summary = pd.DataFrame(summary_rows)
    df_epoch = pd.DataFrame(epoch_rows)
    df_acuity = pd.DataFrame(
        acuity_rows,
        columns=["scenario", "policy", "rep", "acuity",
                 "mean_wait", "max_wait", "n", "n_diverted"],
    )

    summary_path = RESULTS_DIR / "multi_rep_summary.csv"
    epoch_path = RESULTS_DIR / "multi_rep_epoch_detail.csv"
    acuity_path = RESULTS_DIR / "acuity_waits.csv"
    df_summary.to_csv(summary_path, index=False)
    df_epoch.to_csv(epoch_path, index=False)
    df_acuity.to_csv(acuity_path, index=False)

    seeds = [1000 + rep for rep in range(N_REPS)]
    for p in (summary_path, epoch_path):
        write_manifest(
            p,
            params={
                "duration": DURATION,
                "epoch_hours": EPOCH_HOURS,
                "B_max": B_MAX,
                "n_reps": N_REPS,
                "lambda_base": LAMBDA_BASE,
                "seed_base": 1000,
                "scenarios": {k: str(v) for k, v in SCENARIOS.items()},
            },
            seeds=seeds,
        )

    print(f"Wrote {len(df_summary)} summary rows, {len(epoch_rows)} epoch rows")
    print(df_summary.groupby(["scenario", "policy"]).agg({
        "total_cost": ["mean", "std"],
        "regret": ["mean", "std"],
        "detect_delay": "mean",
        "false_alarm": "mean",
    }).round(2))

    # --- LaTeX-ready results table ---
    latex_rows = []
    for scenario_name in SCENARIOS:
        sub = df_summary[df_summary["scenario"] == scenario_name]
        for policy in ["robust", "adaptive"]:
            pol = sub[sub["policy"] == policy]
            cost_mean = pol["total_cost"].mean()
            cost_std = pol["total_cost"].std()
            regret_mean = pol["regret"].mean()
            regret_std = pol["regret"].std()
            detect = pol["detect_delay"].mean()
            delay = f"{detect:.1f}" if pd.notna(detect) else "---"
            latex_rows.append(
                f"  {SCENARIO_LABELS[scenario_name]} & {policy} "
                f"& ${cost_mean:.1f} \\pm {cost_std:.1f}$ "
                f"& ${regret_mean:.1f} \\pm {regret_std:.1f}$ "
                f"& {delay} \\\\"
            )
    latex_table = (
        "\\begin{table}[htbp]\n"
        "\\centering\n"
        "\\caption{Mean $\\pm$ SD across replications. The shared hindsight "
        "benchmark schedules beds without diversion.}\n"
        "\\label{tab:multi_rep}\n"
        "\\begin{tabular}{lcccr}\n"
        "\\toprule\n"
        "Scenario & Policy & Total Cost & Cost Minus Benchmark & Detect Delay (h) \\\\\n"
        "\\midrule\n"
        + "\n".join(latex_rows) + "\n"
        "\\bottomrule\n"
        "\\end{tabular}\n"
        "\\end{table}"
    )
    print("\nLaTeX-ready table:\n")
    print(latex_table)

    tex_path = RESULTS_DIR / "multi_rep_table.tex"
    with open(tex_path, "w") as f:
        f.write(latex_table)
    print(f"Wrote LaTeX table to {tex_path}")


# ---------------------------------------------------------------------------
# Empirical surge scenario (ADDITIONAL -- does not touch the 4 scenarios above)
# ---------------------------------------------------------------------------
# The `flash_flood` scenario uses an INVENTED surge: 3.0x the base arrival rate
# for 12h. The UIHC real-data study (src/uihc_loader.py) shows that the largest
# sustained excursion of the 24h mean above its trailing 14-day baseline across
# 41,640 hours (2013-07..2018-03) is a ratio of 1.36, lasting 26 hours -- the
# post-Christmas 2016 weekend. So the synthetic 3.0x is ~2.2x more severe than
# anything this hospital actually experienced.
#
# `empirical_surge` re-runs the same policy comparison with the REAL magnitude
# and REAL duration substituted in, holding lambda_base, amplitude, phase,
# B_max and the epoch grid at their existing values so the only difference from
# the matched `baseline` row is the surge itself. Its output goes to a separate
# file (results/stress_empirical_surge.csv); results/multi_rep_summary.csv and
# the other three scenarios are untouched.

EMPIRICAL_SURGE_DURATION = 72.0  # > surge_start + 26 so the recovery is observed
EMPIRICAL_SURGE_START = 24
EMPIRICAL_SCENARIO_NAME = "empirical_surge"


def get_empirical_surge(
    ratio_threshold: float = 1.15,
    min_duration_hours: int = 1,
    event: int = 0,
    cache_dir: str | None = None,
):
    """Return the real UIHC surge event to replay, plus its provenance.

    Args:
        ratio_threshold: Sustained-surge criterion (default 1.15).
        min_duration_hours: Ignore shorter windows (default 1 = keep all).
        event: Rank of the window to use, 0 = highest peak ratio. The event
            is selected by *peak ratio*; ties would be broken by duration.
        cache_dir: UIHC CSV cache location (defaults to src.uihc_loader's).

    Returns:
        ``(params_dict, provenance_dict)`` where params_dict has the
        ``surge_start`` / ``surge_mult`` / ``surge_duration`` keys that
        ``EDEnvironment`` expects.
    """
    from src.uihc_loader import extract_surge_windows, load_uihc_arrivals

    df = load_uihc_arrivals() if cache_dir is None else load_uihc_arrivals(cache_dir)
    windows = extract_surge_windows(
        df, ratio_threshold=ratio_threshold, min_duration_hours=min_duration_hours
    )
    if windows.empty:
        raise RuntimeError(
            f"No UIHC surge window exceeded ratio {ratio_threshold} "
            f"with min_duration_hours={min_duration_hours}"
        )
    row = windows.iloc[event]
    params = {
        "surge_start": EMPIRICAL_SURGE_START,
        "surge_mult": float(row["peak_ratio"]),
        "surge_duration": int(row["duration_hours"]),
    }
    provenance = {
        "uihc_event_start": str(row["start"]),
        "uihc_event_end": str(row["end"]),
        "uihc_event_peak_ratio": float(row["peak_ratio"]),
        "uihc_event_mean_ratio": float(row["mean_ratio"]),
        "uihc_event_weekday": str(row["weekday"]),
        "uihc_event_baseline_rate": float(row["baseline_rate"]),
        "uihc_event_arrivals_total": int(row["arrivals_total"]),
        "uihc_event_arrivals_excess": float(row["arrivals_excess"]),
        "uihc_ratio_threshold": ratio_threshold,
        "uihc_n_windows": int(len(windows)),
        "uihc_synthetic_comparison": (
            f"flash_flood is {SCENARIOS['flash_flood']['surge_mult']}x for "
            f"{SCENARIOS['flash_flood']['surge_duration']}h = "
            f"{SCENARIOS['flash_flood']['surge_mult'] / float(row['peak_ratio']):.2f}x "
            "the real peak ratio"
        ),
    }
    return params, provenance


def run_empirical_surge(
    n_reps: int = N_REPS,
    duration: float = EMPIRICAL_SURGE_DURATION,
    seed_base: int = 1000,
    ratio_threshold: float = 1.15,
    min_duration_hours: int = 1,
    event: int = 0,
    out_path: Path | None = None,
):
    """Replay the worst REAL UIHC surge against a matched no-surge baseline.

    Writes ``results/stress_empirical_surge.csv`` (per-rep rows in the same
    schema as ``multi_rep_summary.csv``) plus a manifest, and returns the
    summary DataFrame. Does not touch any existing result file.
    """
    surge_params, provenance = get_empirical_surge(
        ratio_threshold=ratio_threshold,
        min_duration_hours=min_duration_hours,
        event=event,
    )
    scenarios = {
        "baseline": {"surge_start": None, "surge_mult": 1.0, "surge_duration": 0},
        EMPIRICAL_SCENARIO_NAME: dict(surge_params),
    }

    n_epochs = int(np.ceil(duration / EPOCH_HOURS))
    summary_rows = []
    epoch_rows = []

    print(f"  Empirical surge (UIHC): {surge_params} over {duration}h")
    for scenario_name, scenario_params in scenarios.items():
        surge_start = scenario_params.get("surge_start")
        for rep in range(n_reps):
            seed = seed_base + rep

            pat_r, _, _ = run_single(scenario_params, "robust", seed)
            pat_a, pol_a, _ = run_single(
                scenario_params, "adaptive", seed, surge_start=surge_start
            )

            oracle = HindsightOracle(B_max=B_MAX)
            V_star = oracle.compute_optimal(pat_r, total_time=duration)

            epoch_r = compute_epoch_costs(pat_r, duration, EPOCH_HOURS)
            epoch_a = compute_epoch_costs(pat_a, duration, EPOCH_HOURS)
            cost_r, cost_a = float(np.sum(epoch_r)), float(np.sum(epoch_a))
            delay_a, false_alarm_a, _ = compute_cusum_metrics(
                pol_a, pat_a, duration, surge_start
            )

            for pol, cost, pat, delay, fa in (
                ("robust", cost_r, pat_r, np.nan, np.nan),
                ("adaptive", cost_a, pat_a, delay_a, false_alarm_a),
            ):
                summary_rows.append({
                    "scenario": scenario_name,
                    "policy": pol,
                    "rep": rep,
                    "total_cost": round(cost, 2),
                    "V_star": round(V_star, 2),
                    "regret": round(cost - V_star, 2) if V_star != 0 else round(cost, 2),
                    "detect_delay": round(delay, 2) if not np.isnan(delay) else np.nan,
                    "false_alarm": round(fa, 2) if not np.isnan(fa) else np.nan,
                    "n_patients": len(pat),
                })

            for e in range(n_epochs):
                for pol, epoch_cost in (("robust", epoch_r), ("adaptive", epoch_a)):
                    cum = float(np.sum(epoch_cost[: e + 1]))
                    epoch_rows.append({
                        "scenario": scenario_name,
                        "policy": pol,
                        "rep": rep,
                        "epoch": e,
                        "epoch_cost": round(float(epoch_cost[e]), 2),
                        "cumulative_regret": (
                            round(cum - V_star, 2) if V_star != 0 else round(cum, 2)
                        ),
                    })

    df_summary = pd.DataFrame(summary_rows)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = Path(out_path) if out_path else RESULTS_DIR / "stress_empirical_surge.csv"
    df_summary.to_csv(out_path, index=False)

    write_manifest(
        out_path,
        params={
            "duration": duration,
            "epoch_hours": EPOCH_HOURS,
            "B_max": B_MAX,
            "n_reps": n_reps,
            "lambda_base": LAMBDA_BASE,
            "seed_base": seed_base,
            "surge_start": EMPIRICAL_SURGE_START,
            "surge_mult": surge_params["surge_mult"],
            "surge_duration": surge_params["surge_duration"],
            "scenarios": {k: str(v) for k, v in scenarios.items()},
            **provenance,
        },
        seeds=[seed_base + rep for rep in range(n_reps)],
        extra={
            "note": (
                "Additional experiment: replays a REAL UIHC sustained surge. The "
                "4 scenarios in SCENARIOS and results/multi_rep_summary.csv are "
                "unchanged by this script."
            )
        },
    )
    print(f"Wrote {out_path} ({len(df_summary)} rows)")
    return df_summary


if __name__ == "__main__":
    import sys

    argv = sys.argv[1:]
    if "--empirical-surge" in argv:
        rest = [a for a in argv if a != "--empirical-surge"]
        reps = int(rest[rest.index("--reps") + 1]) if "--reps" in rest else N_REPS
        dur = (
            float(rest[rest.index("--duration") + 1])
            if "--duration" in rest
            else EMPIRICAL_SURGE_DURATION
        )
        df = run_empirical_surge(n_reps=reps, duration=dur)
        print()
        print(df.groupby(["scenario", "policy"]).agg({
            "total_cost": ["mean", "std"],
            "regret": ["mean", "std"],
            "detect_delay": "mean",
            "false_alarm": "mean",
        }).round(2))
    else:
        main()

