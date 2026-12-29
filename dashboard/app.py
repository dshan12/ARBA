"""ARBA interactive dashboard: live policy comparison + saved-result analysis.

Tab 1 (ED simulation): paired-CRN robust vs adaptive run with shared-oracle
  regret, oracle-free gain G(t) = C_robust(t) - C_adaptive(t), bed occupancy,
  CUSUM statistic vs threshold, and diversion/equity readouts.
Tab 2 (Regret Analysis): saved multi-rep CSVs with paired CIs.
Tab 3 (Theory): Lorden delay, overhead, shedding positivity, Roy-partition
  comparison computed live from src.theory (no hardcoded constants).
Tab 4 (Roy briefing): one-page status memo for Prof. Roy.
Tab 5 (Reallocation): companion allocation-timing study (fixed / periodic /
  change-triggered / oracle) with a live run and the saved results.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objs as go
import streamlit as st
from scipy.stats import t as student_t

from experiments.run_stress_tests import SCENARIO_LABELS
from src.environment import EDEnvironment
from src.oracle import HindsightOracle
from src.patient import ACUITY_WEIGHTS, Acuity
from src.policies import AdaptivePolicy, RobustPolicy
from src.theory import (
    _poisson_kl,
    bound_adaptive_gain,
    roy_partition_gap,
    shed_load_gain,
)

st.set_page_config(page_title="ARBA Dashboard", layout="wide")
st.title("ED bed allocation")


@st.cache_data
def load_results_csv(name: str):
    path = Path(__file__).resolve().parent.parent / "results" / name
    if path.exists():
        try:
            return pd.read_csv(path)
        except Exception:
            return None
    return None


def run_paired(lambda_base, surge_mult, surge_duration, h, B_max, duration,
               seed, gamma, divert_cost, deseasonalize=False,
               weighted_cusum=False, staff_beds=None, staff_night_ratio=1.0):
    surge_start = int(duration * 0.5)
    env_rob = EDEnvironment(
        B_max=B_max, lambda_base=lambda_base, surge_start=surge_start,
        surge_mult=surge_mult, surge_duration=surge_duration, seed=seed,
        staff_beds=staff_beds, staff_night_ratio=staff_night_ratio)
    env_adp = EDEnvironment(
        B_max=B_max, lambda_base=lambda_base, surge_start=surge_start,
        surge_mult=surge_mult, surge_duration=surge_duration, seed=seed,
        staff_beds=staff_beds, staff_night_ratio=staff_night_ratio)
    robust = RobustPolicy(lambda_adv=lambda_base, B_max=B_max, gamma=gamma)
    adaptive = AdaptivePolicy(
        lambda_adv=lambda_base, B_max=B_max, threshold=h, gamma=gamma,
        divert_cost=divert_cost, deseasonalize=deseasonalize,
        weighted_cusum=weighted_cusum)
    adaptive.surge_start_time = float(surge_start)
    pat_r = env_rob.run(duration=duration, allocation_policy=robust)
    pat_a = env_adp.run(duration=duration, allocation_policy=adaptive)
    return pat_r, pat_a, env_rob, env_adp, robust, adaptive, surge_start


def patient_cost(p, duration):
    if getattr(p, "diverted", False):
        return float(getattr(p, "divert_cost", 4.0))
    if p.service_start is not None:
        return ACUITY_WEIGHTS[p.acuity] * p.wait_time
    return ACUITY_WEIGHTS[p.acuity] * duration


def hourly_cost_series(patients, duration):
    """Charge each patient's cost to its arrival hour (oracle-free)."""
    n = int(np.ceil(duration))
    series = np.zeros(n)
    for p in patients:
        h = min(int(p.arrival_time), n - 1)
        series[h] += patient_cost(p, duration)
    return series


def compute_occupancy_timeseries(patients, duration, resolution=0.5):
    times = np.arange(0, duration, resolution)
    occ = np.zeros(len(times))
    for p in patients:
        if p.service_start is not None and not p.diverted:
            s = np.searchsorted(times, p.service_start)
            end = duration if p.service_end is None else p.service_end
            e = np.searchsorted(times, end)
            occ[s:e] += 1
    return times, occ


# --------------------------------------------------------------------------- #
# Companion reallocation study (Tab 5)
# --------------------------------------------------------------------------- #
REALLOC_REGIMES = ["stable", "sudden", "gradual", "spike", "volume"]
REGIME_LABELS = {
    "stable": "Stable demand", "sudden": "Abrupt shift", "gradual": "Gradual shift",
    "spike": "Brief spike", "volume": "Volume surge",
}
REALLOC_LABELS = {
    "fixed": "Fixed", "periodic": "Periodic",
    "change_triggered": "Change-triggered", "oracle": "Clairvoyant",
}
REALLOC_COLORS = {
    "fixed": "#7e8792", "periodic": "#1f77b4",
    "change_triggered": "#d05d36", "oracle": "#478775",
}


def _realloc_regime(name):
    from src.reallocation.scenarios import (
        COMPOSITION_MULT,
        VOLUME_MULT,
        GradualDrift,
        StableDemand,
        SuddenStep,
        TemporarySpike,
    )
    base = np.array([2.0, 8.0])
    if name == "stable":
        return StableDemand(base)
    if name == "sudden":
        return SuddenStep(base, COMPOSITION_MULT, t0=48)
    if name == "gradual":
        return GradualDrift(base, COMPOSITION_MULT, t0=48, dur=48)
    if name == "spike":
        return TemporarySpike(base, COMPOSITION_MULT, t0=48, dur=12)
    return SuddenStep(base, VOLUME_MULT, t0=48, name="volume")


@st.cache_data
def run_realloc_live(regime_name, switch, thresh, seed, horizon=168.0, B=20):
    """Run the four allocation rules on one shared demand stream."""
    from src.reallocation.model import (
        FlexibleCapacityEnv,
        Unit,
        generate_stream,
    )
    from src.reallocation.policies import (
        ChangeTriggeredAllocation,
        FixedAllocation,
        OracleAllocation,
        PeriodicAllocation,
    )
    units = [Unit("crit", 1.0, 3.0), Unit("gen", 1.0, 1.5)]
    base = np.array([2.0, 8.0])
    regime = _realloc_regime(regime_name)
    env = FlexibleCapacityEnv(units, B, horizon, switching_cost=switch)
    stream = generate_stream(regime, horizon, int(seed), units)
    common = dict(units=units, B=B, weights=env.weights,
                  mean_service=env.mean_service, base_rate=base)
    policies = [
        FixedAllocation(**common),
        PeriodicAllocation(**common, period=12.0),
        ChangeTriggeredAllocation(**common, threshold=thresh, rel_shift=1.0),
        OracleAllocation(**common, regime=regime),
    ]
    rows = []
    for pol in policies:
        m = env.run(pol, stream, base)
        rows.append({
            "policy": pol.name,
            "unmet": round(m.unmet_weighted, 1),
            "idle_bed_hours": round(m.idle_bed_hours, 1),
            "beds_moved": m.beds_moved,
            "switching_cost": round(m.switching_cost, 1),
            "total_cost": round(m.total_cost, 1),
        })
    return rows


tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["ED simulation", "ED results", "Theory", "Roy briefing", "Reallocation"])

with tab1:
    st.caption("Compare a fixed bed reservation with a policy that diverts routine arrivals after a CUSUM alarm.")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        lambda_base = st.slider("Baseline arrivals per hour", 5, 30, 10)
        B_max = st.slider("Physical beds", 5, 40, 20)
        seed = st.number_input("Seed", 0, 9999, 42, step=1)
    with c2:
        surge_mult = st.slider("Surge multiplier", 1.0, 5.0, 3.0, step=0.1)
        surge_dur = st.slider("Surge duration (hours)", 1, 40, 12)
    with c3:
        h_threshold = st.slider("CUSUM threshold", 1.0, 20.0, 5.0, step=0.5)
        gamma = st.slider("Reserved fraction", 0.0, 0.5, 0.2, step=0.05)
    with c4:
        duration = st.slider("Run length (hours)", 24, 168, 72)
        divert_cost = st.slider("Cost per diversion", 1.0, 16.0, 4.0, step=0.5)
        with st.expander("Staffing and detector options"):
            deseasonalize = st.checkbox("Adjust for time of day", value=False)
            weighted_cusum = st.checkbox(
                "Weight arrivals by acuity", value=False,
                help="Weighting changes the alarm rate at a given threshold.")
            staff_beds = st.slider("Staffed beds", 5, 40, 20, step=1)
            use_staff = st.checkbox("Enable staffing cap", value=False)
            staff_night = st.slider("Night staffing fraction", 0.5, 1.0, 1.0, step=0.1)

    if st.button("Run simulation", type="primary"):
        with st.spinner("Simulating both policies on the same arrivals…"):
            pat_r, pat_a, env_rob, env_adp, rob, adp, s0 = run_paired(
                lambda_base, surge_mult, surge_dur, h_threshold, B_max,
                duration, int(seed), gamma, divert_cost, deseasonalize,
                weighted_cusum,
                staff_beds if use_staff else None, staff_night)

        oracle = HindsightOracle(B_max=B_max)
        V_star = oracle.compute_optimal(pat_r, total_time=duration)
        total_r = sum(patient_cost(p, duration) for p in pat_r)
        total_a = sum(patient_cost(p, duration) for p in pat_a)
        # Shared-oracle pairing: same V* for both (identical arrival sets
        # under paired CRN), so gain cancels the oracle exactly.
        gain = total_r - total_a

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Robust cost", f"{total_r:,.1f}")
        k2.metric("Adaptive cost", f"{total_a:,.1f}")
        k3.metric("Hindsight benchmark", f"{V_star:,.1f}")
        k4.metric("Robust − adaptive cost", f"{gain:,.1f}")
        st.caption(
            f"Surge at hour {s0}. First alarm: "
            f"{f'hour {adp.trigger_times[0]:g}' if adp.trigger_times else 'none'}. "
            f"Routine diversions: {adp.n_diverted}. The hindsight benchmark schedules "
            "physical beds and does not model diversion.")

        # Oracle-free cumulative gain G(t)
        hr = hourly_cost_series(pat_r, duration)
        ha = hourly_cost_series(pat_a, duration)
        G = np.cumsum(hr - ha)
        fig_g = go.Figure()
        fig_g.add_trace(go.Scatter(x=np.arange(len(G)), y=G, mode="lines",
                                    name="Robust − adaptive", line_color=REALLOC_COLORS["periodic"]))
        fig_g.add_hline(y=0, line_width=1, line_color=REALLOC_COLORS["fixed"])
        fig_g.add_vline(x=s0, line_dash="dot",
                        annotation_text="surge start")
        if adp.trigger_times:
            fig_g.add_vline(x=adp.trigger_times[0], line_dash="dash",
                            annotation_text="CUSUM trigger")
        fig_g.update_layout(title="Cost difference by arrival hour",
                            xaxis_title="Arrival hour", yaxis_title="Cumulative cost difference",
                            height=320, hovermode="x unified")
        st.plotly_chart(fig_g, use_container_width=True)

        # Occupancy (in-service beds; queue backlog annotated)
        t_occ, occ_r = compute_occupancy_timeseries(pat_r, duration)
        _, occ_a = compute_occupancy_timeseries(pat_a, duration)
        fig_o = go.Figure()
        fig_o.add_trace(go.Scatter(x=t_occ, y=occ_r, mode="lines",
                                    name="Robust", line=dict(color=REALLOC_COLORS["fixed"], dash="dash")))
        fig_o.add_trace(go.Scatter(x=t_occ, y=occ_a, mode="lines",
                                    name="Adaptive", line=dict(color=REALLOC_COLORS["periodic"])))
        fig_o.add_hline(y=B_max, line_dash="dot", line_color=REALLOC_COLORS["fixed"],
                        annotation_text=f"Physical beds ({B_max})")
        if use_staff:
            fig_o.add_trace(go.Scatter(
                x=t_occ, y=[env_rob.effective_capacity(t) for t in t_occ],
                mode="lines", line_shape="hv", name="Staffed capacity",
            ))
        fig_o.update_layout(title="Occupied beds", xaxis_title="Hour", yaxis_title="Beds in service",
                            height=300, hovermode="x unified")
        st.plotly_chart(fig_o, use_container_width=True)

        # CUSUM statistic vs threshold
        hours, scores = zip(*adp.cusum_trace)
        fig_c = go.Figure()
        fig_c.add_trace(go.Scatter(x=hours, y=scores, mode="lines", name="S_t"))
        fig_c.add_hline(y=h_threshold, line_dash="dash",
                        annotation_text="h")
        fig_c.update_layout(xaxis_title="Hour", yaxis_title="CUSUM S_t",
                            height=260, hovermode="x unified")
        st.plotly_chart(fig_c, use_container_width=True)

        # Per-acuity waits + diversion readout
        from src.equity import acuity_mean_waits
        wr = acuity_mean_waits(pat_r, duration, include_diverted=False)
        wa = acuity_mean_waits(pat_a, duration, include_diverted=False)
        wtab = pd.DataFrame({
            "acuity": ["CRITICAL", "URGENT", "ROUTINE"],
            "robust_wait": [wr[Acuity.CRITICAL], wr[Acuity.URGENT],
                            wr[Acuity.ROUTINE]],
            "adaptive_wait": [wa[Acuity.CRITICAL], wa[Acuity.URGENT],
                              wa[Acuity.ROUTINE]],
        })
        st.dataframe(wtab, use_container_width=True)
        st.caption("Wait averages exclude diverted patients. Patients still waiting "
                   "at the horizon are assigned the full simulation duration.")
        n_div = sum(1 for p in pat_a if getattr(p, "diverted", False))
        st.caption(f"Diverted (routine only): {n_div} at c={divert_cost} each "
                   f"= {n_div * divert_cost:.1f}. Critical and urgent patients "
                   f"are not diverted, but their waits can change.")

with tab2:
    st.subheader("ED stress tests")
    metric_labels = {
        "total_cost": "Total cost",
        "regret": "Cost minus hindsight benchmark",
        "n_patients": "Number of arrivals",
    }
    metric_choice = st.selectbox("Metric", list(metric_labels), format_func=metric_labels.get)
    scenario_filter = st.multiselect(
        "Scenarios", list(SCENARIO_LABELS), format_func=SCENARIO_LABELS.get,
        default=["flash_flood", "creeping_crisis"])
    st.caption("The sustained surge was a step increase. The high-acuity mix was in place from hour zero.")
    if metric_choice == "regret":
        st.caption("The benchmark is a feasible schedule without diversion. Negative differences "
                   "are possible and do not measure regret against a hindsight optimum.")
    df = load_results_csv("multi_rep_summary.csv")
    if df is None:
        st.info("Run python -m experiments.run_stress_tests first.")
    else:
        need = {"scenario", "policy", "total_cost", "V_star", "regret", "n_patients"}
        missing = need - set(df.columns)
        if missing:
            st.warning(f"CSV missing columns: {sorted(missing)}")
        else:
            dff = df[df["scenario"].isin(scenario_filter)] if scenario_filter else df
            grp = dff.groupby(["scenario", "policy"])[metric_choice].agg(
                ["mean", "std", "count"]).reset_index()
            grp["scenario"] = grp["scenario"].map(SCENARIO_LABELS)
            grp["se"] = grp["std"] / np.sqrt(grp["count"])
            grp["ci95"] = student_t.ppf(0.975, grp["count"] - 1) * grp["se"]
            fig = go.Figure()
            for pol in ["robust", "adaptive"]:
                sub = grp[grp["policy"] == pol]
                fig.add_trace(go.Bar(name=pol.title(), x=sub["scenario"],
                                     y=sub["mean"],
                                     error_y=dict(type="data", array=sub["ci95"],
                                                  visible=True)))
            fig.update_layout(barmode="group", height=400,
                              yaxis_title=metric_labels[metric_choice])
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(grp, use_container_width=True)

            pair_keys = ["scenario", *[key for key in ("rep", "seed") if key in dff]]
            if len(pair_keys) > 1 and not dff.duplicated([*pair_keys, "policy"]).any():
                paired = dff.pivot(index=pair_keys, columns="policy", values=metric_choice)
                if {"robust", "adaptive"} <= set(paired.columns):
                    differences = (paired["robust"] - paired["adaptive"]).dropna()
                    gains = differences.groupby(level="scenario").agg(["mean", "std", "count"])
                    gains = gains.rename(index=SCENARIO_LABELS)
                    radius = (
                        student_t.ppf(0.975, gains["count"] - 1)
                        * gains["std"] / np.sqrt(gains["count"])
                    )
                    st.caption("Paired differences (robust − adaptive) and 95% confidence intervals.")
                    st.dataframe(
                        gains.assign(lower_95=gains["mean"] - radius, upper_95=gains["mean"] + radius)
                        .rename(columns={"count": "pairs"})
                        [["pairs", "mean", "lower_95", "upper_95"]],
                        use_container_width=True,
                    )

with tab3:
    st.subheader("Detection and allocation bounds")
    tc1, tc2, tc3 = st.columns(3)
    with tc1:
        t_l0 = st.number_input("λ₀", 1.0, 30.0, 10.0, key="t_l0")
        t_l1 = st.number_input("λ₁", 1.0, 60.0, 30.0, key="t_l1")
    with tc2:
        t_T = st.number_input("T", 1, 336, 48, key="t_T")
        t_h = st.number_input("h", 0.5, 20.0, 5.0, key="t_h")
    with tc3:
        t_B = st.number_input("B_max", 1, 60, 20, key="t_B")
        t_c = st.selectbox("Cost", ["worst", "expected"], key="t_c")
    kl = _poisson_kl(t_l1, t_l0)
    st.write(f"D_KL(λ₁‖λ₀) = {kl:.4f} nats")
    g = bound_adaptive_gain(t_T, t_l1 - t_l0, t_B, t_l0, h=t_h, cost=t_c)
    st.write(f"Lorden delay ≤ {g['delay']:.2f} h; overhead = {g['overhead']:.1f}; "
             f"slope win = {g['slope_win']:.1f}/h (ρ = {g['rho']:.2f})")
    s = shed_load_gain(t_l0, t_l1 / t_l0, surge_hours=12.0)
    st.write(f"Shedding (12 h hold): N = {s['N_diverted_expected']:.0f}, "
             f"W_min = {s['W_min_hours']:.1f} h, net ≥ {s['net_gain_lower_bound']:.0f} "
             f"(positive iff H(m−1) > 2c/w = 8.0; here {12.0 * (t_l1 / t_l0 - 1):.1f})")
    r = roy_partition_gap(t_T, t_B, t_l0, t_l1, h=t_h, cost=t_c)
    st.write(f"Roy manual K=4 mismatch ≤ {r['manual_mismatch_hours']:.1f} h "
             f"(overhead ≤ {r['manual_overhead']:.0f}) vs CUSUM overhead "
             f"{r['cusum_overhead']:.0f} with no a priori τ*.")

with tab4:
    st.subheader("Research notes")
    st.markdown("""
Nohadani and Roy (2017) specify the time segments in advance. In this model,
the CUSUM alarm sets the boundary from arrivals observed during the run.
The Theory tab compares the cost of those two ways of choosing a boundary.

The Poisson detection bound applies to the raw-count model under its stated
assumptions. The acuity-weighted option changes the observations and needs its
own calibration.

The **ED results** tab reads the 30-pair stress tests from disk. The simulated
cost difference between policies does not depend on the hindsight benchmark.
The original briefing is in `docs/roy_update.md`.
""")

with tab5:
    st.subheader("Moving beds between units")
    st.caption(
        "All four rules see the same arrivals. A patient is turned away if their unit has no free bed."
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        regime_name = st.selectbox("Regime", REALLOC_REGIMES, index=1, format_func=REGIME_LABELS.get)
    with c2:
        switch = st.slider("Switching cost / bed", 0, 60, 5)
    with c3:
        thresh = st.slider("CUSUM threshold h", 1.0, 12.0, 8.0, 0.5)
    with c4:
        seed = int(st.number_input("Seed", value=9000, step=1))

    live = pd.DataFrame(run_realloc_live(regime_name, switch, thresh, seed))
    live = live.set_index("policy").rename(index=REALLOC_LABELS)
    st.markdown("#### One run")
    st.dataframe(
        live.rename_axis("Rule"),
        column_config={
            "unmet": st.column_config.NumberColumn("Unmet demand", format="%.1f"),
            "idle_bed_hours": st.column_config.NumberColumn("Idle bed-hours", format="%,.1f"),
            "beds_moved": st.column_config.NumberColumn("Beds moved", format="%d"),
            "switching_cost": st.column_config.NumberColumn("Switching cost", format="%,.1f"),
            "total_cost": st.column_config.NumberColumn("Total cost", format="%,.1f"),
        },
    )

    fig = go.Figure()
    fig.add_bar(
        x=[p for p in live.index],
        y=live["unmet"].to_numpy(),
        marker_color=list(REALLOC_COLORS.values()),
        text=live["unmet"].to_numpy(),
        textposition="outside",
    )
    fig.update_layout(title="Unmet demand by rule",
                      yaxis_title="Weighted patient count",
                      showlegend=False, height=320)
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("#### Saved experiments")
    left, right = st.columns(2)
    summ = load_results_csv("reallocation_summary.csv")
    with left:
        if summ is not None:
            fig2 = go.Figure()
            for pol in ["fixed", "periodic", "change_triggered", "oracle"]:
                sub = summ[summ["policy"] == pol]
                fig2.add_bar(x=sub["regime"].map(REGIME_LABELS), y=sub["unmet_weighted_mean"],
                             name=REALLOC_LABELS[pol],
                             marker_color=REALLOC_COLORS.get(pol, "#888"))
            fig2.update_layout(barmode="group", height=340,
                                title="Mean unmet demand",
                                yaxis_title="Weighted patient count",
                                legend=dict(orientation="h", y=-0.25))
            st.plotly_chart(fig2, use_container_width=True)
        else:
            st.info("Run `python -m experiments.run_reallocation_study` to "
                    "populate the saved-study chart.")

    dur = load_results_csv("reallocation_sweep_duration.csv")
    with right:
        if dur is not None:
            fig3 = go.Figure()
            fig3.add_scatter(x=dur["duration"], y=dur["ct_minus_fixed"],
                             mode="lines+markers", name="CT − Fixed",
                             line=dict(color=REALLOC_COLORS["change_triggered"]))
            fig3.add_hline(y=0, line_dash="dash", line_color="black")
            fig3.update_layout(
                height=340, xaxis_type="log",
                 title="Effect of shift duration",
                 xaxis_title="Shift duration (hours)",
                 yaxis_title="Change-triggered − fixed unmet")
            st.plotly_chart(fig3, use_container_width=True)
        else:
            st.info("Run `python -m experiments.run_reallocation_sensitivity "
                    "--sweep duration` for the crossover curve.")
