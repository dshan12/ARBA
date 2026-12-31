# ARBA status update — for Professor Roy

Historical briefing. The current manuscript replaces the regret and hourly
cost bounds discussed below. The demo MIMIC-IV exercise uses an admission-type
proxy and is a preliminary calibration, not clinical validation.

**To:** Professor Roy
**From:** Darshan Sathish Kumar (UTSA Honors College, Math + CS)
**Date:** 2026-10-14
**Re:** CUSUM-automated temporal partitioning for non-stationary ED bed allocation

## 1. What ARBA is, in one paragraph

ARBA couples a Poisson CUSUM change detector to admission control for a
20-bed emergency department. While no surge is confirmed the policy is exactly
the static Bertsimas–Sim robust rule (Γ = 0.2 reservation); once the CUSUM
fires, routine arrivals are diverted to alternate care at fixed cost
c_divert = 4.0 and the robustness budget is re-centered by sliding-window MLE.
The detector is fed hourly counts *inside* the SimPy loop, so detections
causally change admissions. Code: `src/policies.py::AdaptivePolicy`,
`src/cusum.py`, `src/environment.py`.

## 2. Relation to Nohadani & Roy (2017)

Nohadani & Roy partition the horizon into pre-specified temporal segments and
fit one uncertainty set per segment for radiation therapy. ARBA automates that
segmentation: the CUSUM is the data-driven switch that selects the boundary
τ̂ online, and the MLE re-centers U at the post-shift estimate. Formally
(`src/theory.py::roy_partition_gap`, Dashboard → Theory tab):

- Roy K-segment static partition: R ≤ Σ_k C·|I_k|·miscoverage(U_k).
- ARBA (M = K−1 shifts): same sum with realized segment lengths + detection
  overhead M·C·(h+κ)/D_KL (Theorem 3a).
- Worked example (T=48, 10→30, K=4, C̄=272): manual worst-case mismatch 6 h
  (≤1632) vs CUSUM overhead ≈1127 with no a priori τ*.
- When change times are known, manual partition wins by the detection delay;
  when unknown (the ED case), the uniform grid pays K·C slack while CUSUM
  attains two-segment cost up to O(log T).

Related Roy-group work cited in-text: Sun et al. (2023, POM) for CVaR/equity framing
and, as of 2026-10-16, Roy et al. (2020, Adv. Rad. Onc.) as the risk-adjusted-CUSUM
precedent for the acuity-weighted detector (related work + §AdaptivePolicy).

## 3. Honest theoretical claim (no sublinear-total sleight of hand)

- **Lemma 1:** Poisson KL ≥ 0 + quadratic small-shift approx (appendix proof).
- **Theorem 1 (Lorden 1971, Poisson):** E[delay] ≤ (h+κ)/D_KL, two overshoot
  bounds (crude log r·λ₁ vs Lorden-Lemma-2 closed form, code takes min).
  10→30: ≤2.9 h (empirical 2.1 h); 10→12: ≤38.3 h (empirical drift 5.8 h).
- **Theorem 2/3a (gain vs static robust):** gap grows linearly
  (1−ρ)·C·(T−τ*) − O(log T); **only** detection+OCO overhead is O(log T).
- **Theorem 3b (total vs hindsight oracle):** linear with improved slope
  ρ = Γ_eff/Γ < 1 (empirical ρ̂ 0.88 flash / 0.61 creeping / 0.98 acuity).
- **Theorem 3c (shedding):** net ≥ N(w·W_min − c), positive ⟺ H(m−1) > 2c/w.
- Stated openly as bounds-with-constants (C_max = 2000 worst-case vs
  C̄ = 272 expected-mix, ~7.4× apart), bound ≈8–35× looser than realized.

## 4. Empirical results (30 replications, paired CRN, shared oracle)

This section records the October briefing and its earlier benchmark-based
percentages. See the [current ED stress-test results](../README.md#ed-stress-test-rerun)
for the realized-cost comparison and the scenario definitions used by that runner.

| Scenario | Static | Adaptive | Δ | p |
|---|---|---|---|---|
| Baseline | 30,686 | 30,686 | 0.0% (specificity) | identical |
| Flash flood 3× step | 79,021 | 69,692 | **11.8%** | <1e−26 |
| Creeping drift 2.5× | 52,541 | 31,951 | **39.2%** | <1e−36 |
| Acuity flip | 228,913 | 223,744 | **2.3%** | <1e−27 |

Delays 2.1 h step / 5.8 h drift within Lorden bounds; zero false alarms in 30
baseline runs. T=168 gain curve is oracle-free G(t) (descriptive fits, not
exponent tests). MIMIC-IV-calibrated mix: 1.8% (routine share 41% vs 60%).
Negative-result audit (§8.3): reservation-only expansion = 0% — diversion is
the binding lever; equity module prices the transfer (counterfactual waits,
neutral divert price, Pareto frontiers).

## 5. What I changed this week (rigor + reproducibility)

1. `src/theory.py`: removed dead Lambda_max-cancelling line, corrected Hazan
   algebra comment, added `roy_partition_gap()` + overshoot-best default.
2. `src/equity.py`: documented `maxmin_equity` as best-off tripwire (tests pin
   min), added true-Rawlsian `worst_off_wait` (max), flagged Atkinson/GE as
   variants vs textbook forms.
3. `src/policies.py` / `online_learning.py` / `oracle.py` / `cusum.py`:
   documented phantom `expansion_factor`, 2δ separation rationale, OGD-vs-ONS
   mismatch, acuity-primary greedy order, k reference value — behavior
   unchanged, all published numbers intact.
4. `paper/paper.tex`: removed duplicated proof-step lines.
5. `dashboard/app.py`: rewrote (4 tabs) — fixed the partial-sum-minus-full-V*
   regret curve (now oracle-free G(t)), added CUSUM S_t-vs-h panel,
   per-acuity waits, diversion ledger, Γ/c_divert/seed/B_max controls, live
   theory calculator, and this memo.
6. `src/simulation.py`: added `served_avg_wait` alongside (not replacing)
   the published `avg_wait` convention, plus `env_kwargs` passthrough.

## 5b. Follow-up batch, 2026-10-16 (Roy citation + weighted detector + staffing)

7. **Roy (2020) cited in-text** (`paper.tex` related work + new
   acuity-weighted-detector paragraph): our weighted detector is framed as
   its demand-surveillance analogue. Paper rebuilds clean (0 errors,
   0 undefined citations).
8. **Weighted CUSUM wired end-to-end** (`environment.py` feeds per-bin mean
   acuity weight; `policies.py` scores count·w̄/w̄₀, preserving the null mean
   but not the Poisson law, so Theorem 1 does not directly apply): true mid-run flip 10/30/60→25/45/30 +
   2× surge — raw delay 3–5 h vs weighted 1–2 h at h=5 (6/6 faster); at
   recalibrated h=8, zero baseline false alarms with 1–3 h delay.
   Honest trade-off documented: weighting adds per-bin noise, threshold
   must rise to hold ARL₀; `weight_baseline` must match the null mix.
9. **Staffing coupling** (`staff_beds` cap + night derate, off by default,
   via `B_cap` state; all headline runs bit-identical): 20→10 staffed caps
   raise surge cost 229,871→325,266; 0.5 night derate alone →247,848.
   Assumptions explicit (1:1 nurse:bed, instant handoffs, no absenteeism).
10. Dashboard Live tab: weighted toggle + staffing-cap controls; Roy tab updated.
11. New `tests/test_weighted_staffing.py` (8 tests, pass); 54-test regression
    suite passes; only pre-existing lint remains.

## 6. Questions for you

1. ~~Should Roy et al. (2020) risk-adjusted CUSUM move from `references.bib`
   into an in-text citation (monitoring precedent)?~~ Done 2026-10-16.
2. Is the manual-vs-automated partition framing (`roy_partition_gap`) worth
   promoting into the paper as a numbered remark?
3. Any objection to the honesty posture: linear-total-with-better-slope plus
   priced-transfer equity, rather than a sublinear headline?

## 7. Pointers

- Paper: `paper/paper.tex` (builds clean), Figs `paper/fig_*.pdf`
- Reproduce: `pytest tests/ -q`, `python -m experiments.run_stress_tests`
- Dashboard: `streamlit run dashboard/app.py`
- Theory entry: `src/theory.py` (Theorems 1, 3a, 3b, 3c + Roy gap)
