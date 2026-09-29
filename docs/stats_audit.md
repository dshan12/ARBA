# Statistical Rigor + Reproducibility Audit (Task 4)

Date: 2026-09-28 · Branch: arba-v2-publishable · Auditor: Task-4 subagent
Scope: `experiments/run_stress_tests.py`, `results/multi_rep_summary.csv` (240 rows = 4 scenarios × 2 policies × 30 reps),
`results/multi_rep_epoch_detail.csv` (1440 rows), `src/theory.py::compute_sublinear_gap`,
`tests/test_stress.py`, `paper/paper.tex` Results section. **Audit only — no source/experiment edits, nothing committed.**

## 1. Pairing / pseudoreplication check — PASS (with one caveat)

**Design (verified in code + data):** `run_stress_tests.py:120-129` uses `seed = base_seed + rep`
(`base_seed=1000`) and runs **both** policies with the **same seed** per rep. The oracle `V_star`
is computed once from the robust run's arrivals (`:131-132`) and shared. Data confirms correct pairing:
for every scenario, `V_star` **and** `n_patients` match exactly between robust/adaptive rows within each
rep (checked all 120 pairs programmatically). So the **paired t-test is the correct test**, and pairing
is by rep/seed, not mismatched. Common-random-numbers (CRN) is a deliberate variance-reduction design,
not pseudoreplication: reps are independent across `rep` (distinct seeds 1000–1029); CRN only induces
within-pair correlation, which the paired test correctly accounts for.

**Caveat — shared-oracle correlation:** because `V_star` is identical within a pair, `regret_r − regret_a
= cost_r − cost_a` exactly; the oracle contributes zero to the difference. This is fine, but it means the
paired test is effectively a test on total-cost differences. Also note 3 reps have **negative regret**
(baseline rep 3 adaptive −4815.8; rep 24 robust −10605.2 / adaptive −13184.2): the greedy oracle is an
*upper bound* on true V*, so negative regret is possible. Paper already discloses this (Discussion §
"Oracle quality"). It does not invalidate the paired comparison (same oracle both arms) but confirms
regret magnitudes are lower bounds.

**Recomputed paired statistics** (regret_r − regret_a, n=30; script `/tmp/run_audit.py`, uncommitted):

| Scenario | mean Δ | SD Δ | paired t (df=29) | raw p (t) | Wilcoxon p | Cohen's dz | 95% CI on Δ | CI excl. 0? | Shapiro p (Δ) | Δ>0 frac |
|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 9109.9 | 5939.8 | 8.40 | 2.94e-09 | 4.66e-08 | 1.53 | [6891.9, 11327.8] | **yes** | 0.625 | 28/30 |
| flash_flood | 9401.5 | 4297.5 | 11.98 | 9.39e-13 | 1.86e-09 | 2.19 | [7796.7, 11006.2] | **yes** | 0.260 | 30/30 |
| creeping_crisis | 9240.7 | 3754.6 | 13.48 | 5.11e-14 | 1.86e-09 | 2.46 | [7838.7, 10642.7] | **yes** | 0.947 | 30/30 |
| acuity_flip | 11918.6 | 2695.0 | 24.22 | 8.62e-21 | 1.86e-09 | 4.42 | [10912.2, 12924.9] | **yes** | 0.116 | 30/30 |

t-statistics reproduce the paper's Table 3 exactly (8.40 / 11.98 / 13.48 / 24.22). All CIs exclude 0
by wide margins. Shapiro-Wilk on differences: all p > 0.1, so normality assumption for the t-test is
unproblematic. Wilcoxon agrees everywhere. Effect sizes are very large (dz 1.5–4.4) — real, but see §4
on the gamma confound inflating the baseline/acuity-flip gaps.

Minor numeric note: paper Table 1's "±95% CI" values (e.g. baseline robust ±6960) match **1.96·SE**
(normal approx), not **t(29)·SE** (which gives ±7263). Difference is ~4%; recommend switching to
t-based CIs or relabeling. Recomputed t-based half-widths: baseline R/A ±7263/±6365; flash R/A
±4051/±3809; creeping R/A ±4676/±4531; acuity R/A ±4666/±4251.

## 2. Multiple comparisons — Holm-Bonferroni (8 tests), all survive

Family: 4 scenarios × 2 tests (paired t + Wilcoxon) = 8 tests at α=0.05.

| Rank | Test | raw p | Holm adj. p | Reject @0.05? |
|---|---|---|---|---|
| 1 | acuity_flip / t | 8.62e-21 | 6.89e-20 | yes |
| 2 | creeping_crisis / t | 5.11e-14 | 3.57e-13 | yes |
| 3 | flash_flood / t | 9.39e-13 | 5.63e-12 | yes |
| 4 | flash_flood / Wilcoxon | 1.86e-09 | 9.31e-09 | yes |
| 5 | creeping_crisis / Wilcoxon | 1.86e-09 | 7.45e-09 | yes |
| 6 | acuity_flip / Wilcoxon | 1.86e-09 | 5.59e-09 | yes |
| 7 | baseline / t | 2.94e-09 | 5.88e-09 | yes |
| 8 | baseline / Wilcoxon | 4.66e-08 | 4.66e-08 | yes |

**No scenario loses significance.** Smallest adjusted p is 4.7e-08 (baseline Wilcoxon), still ~6 orders
of magnitude below 0.05. Recommendation: add one sentence + adjusted p-values (or "all Holm-adjusted
p < 1e-7") to Table 3's caption; no conclusion changes.

## 3. Sublinearity claim — ⚠️ NOT SUPPORTED by shipped data; do not claim without new analysis

Paper Results § "Regret Growth Over Time" states: *"A log-log regression of cumulative regret against
time yields exponents in the range 0.6–0.8 for the adaptive policy, compared to 0.9–1.1 for the robust
policy, consistent with sublinear growth."* The Discussion then hedges ("limits our ability... needed
to conclusively estimate"). The hedge is good but the point estimate range is **not reproducible from
`results/multi_rep_epoch_detail.csv`**:

- **What the CSV contains:** `cumulative_regret` at epoch e = (partial cost sum through e) − (FULL-horizon
  V*). This is negative for 5 of 6 epochs (83% of mean-curve points ≤ 0 in every scenario×policy).
  `compute_sublinear_gap` clips at 1e-10, so 5 of 6 regression points sit at log(1e-10) = −23.02 and the
  fit is garbage. Recomputed betas on the mean curve: **≈20.9–21.4 with 95% CIs ≈ [−29, +72]**
  (df=3 — see next bullet). Per-rep median betas ≈ 21 with IQR width < 1. **No CI excludes 1.0; none is
  even near 0.6–1.1.** Full table from `/tmp/run_audit.py` output retained in audit log.
- **Attempted rescue via cumulative cost:** fitting cumsum(epoch_cost) instead gives betas **1.78–2.81,
  all CIs entirely above 1.0** (superlinear — expected: cost accumulates ~linearly and early epochs are
  cheap, so log-log slope > 1 over 6 points). Also does not reproduce 0.6–0.8 / 0.9–1.1.
- **Structural problem — T=6 points:** with 6 epochs and t=1 dropped, the OLS regression has **n=5,
  df=3**. Even with clean positive data, 95% CIs would span roughly ±0.3–1.0+ (observed CI half-widths
  ~±50 on regret, ~±0.3–1.0 on cost). The design cannot estimate an exponent precisely; any reported
  range without CIs overstates evidence.
- `compute_sublinear_gap` itself is correctly implemented and honestly documented (docstring states the
  autocorrelation caveat; tests only assert qualitative behavior on synthetic log/sqrt/linear curves —
  appropriate). The problem is applying it to (a) negative partial-regret data and (b) n=5 points, then
  reporting point estimates without CIs.

**Required actions (for Task 1 / paper editors, not done here):**
1. Either delete the "0.6–0.8 vs 0.9–1.1" sentence or replace with: "With only 6 epochs, log-log
   regression CIs span [−29, +72] and no CI excludes 1.0; the horizon is insufficient to estimate the
   growth exponent." The existing Discussion sentence ("longer experiments (168+ hours) would be needed
   to conclusively estimate") should be promoted into the Results paragraph itself.
2. If an exponent analysis is wanted, it needs per-hour (not per-8h-epoch) cumulative *proper* regret
   (partial oracle, or regret-vs-robust gain curve), ≥48+ time points, plus HAC/Newey-West or block-bootstrap
   CIs — not plain OLS. Do not reuse the current epoch_detail column for this.

## 4. Baseline 29% improvement — ⚠️ SUSPICIOUS, likely gamma confound; must re-run post-fix

**Confirmed mechanism (read `src/policies.py:96-109`):** `RobustPolicy` always reserves
`ceil(0.2 · available)` beds, while `AdaptivePolicy.get_action` sets `gamma_eff = 0.0` whenever **not**
in adaptive mode (line 107). In baseline there is no surge → CUSUM never triggers (zero false alarms
confirmed in data: all baseline `detect_delay`/`false_alarm` fields NaN/0.0) → adaptive behaves as a
**gamma=0.0 greedy policy** while robust behaves as **gamma=0.2**. The 29.4% "improvement" (Δ=9110,
28/30 reps positive) therefore measures *reserving fewer beds under stationary load*, not adaptation.
Same confound inflates acuity-flip's 28% (pre-trigger hours) and, to a lesser extent, all scenarios'
pre-detection windows. Post-fix (Task 1: adaptive gamma defaults to 0.2 when not triggered), **all
numbers in Tables 1–3, the abstract, and §Conclusion must be regenerated** — significance may persist
but effect sizes will shrink, plausibly most in baseline.

**Do NOT re-run here** (per instructions — expensive). Exact re-run command for the fixing agent:

```bash
python experiments/run_stress_tests.py   # regenerates results/multi_rep_summary.csv, results/multi_rep_epoch_detail.csv, results/multi_rep_table.tex (30 reps × 4 scenarios)
```

then re-execute the verification: `python3 /tmp/run_audit.py` (uncommitted script; rerun after
regeneration) and confirm paper Tables 1–3 + abstract percentages + Fig. `fig_cumulative_regret.pdf`
(source script TBD — figure was not regenerated in this audit).

## 5. Reproducibility audit

- **Dependencies unpinned (both files):** `requirements.txt` and `pyproject.toml` use only lower bounds
  (`simpy>=4.0, numpy>=1.24, scipy>=1.10, pandas>=2.0, cvxpy>=1.4, ...`). No upper bounds, no lockfile
  (`pip freeze` / `uv.lock` absent — checked). Installed env resolves to numpy 2.4.6 / scipy 1.17.1 /
  pandas 3.0.3 / simpy 4.1.2 / cvxpy 1.9.1 / highspy 1.14.0 / matplotlib 3.11.1. NumPy ≥1.24 vs installed
  2.x is a real drift risk (RNG stream changes across major versions can shift exact replicate values).
  Recommend: pin `==` versions in requirements + commit a `pip freeze` lockfile (or `uv.lock`).
- **Seeds — good in experiment code, absent in test config:** `run_stress_tests.py` (base 1000+rep, matched
  across policies), `simulation.py` (42+i default), `run_mimic_validation.py` (42+rep), `run_factorial.py`
  (2000+idx·100+rep) all seed `np.random.default_rng` explicitly. But `tests/conftest.py` contains **no
  seeding/global fixture** (only sys.path insert) — tests rely on per-test hardcoded seeds (42), which is
  fine, but there is no global determinism guard (e.g. `PYTHONHASHSEED`, torch/cupy not used — N/A).
- **Nondeterminism sources inventoried:** (a) unpinned numpy/scipy versions (RNG stream + `stats` behavior);
  (b) HiGHS MILP oracle — deterministic per version but version-unpinned (`highspy>=1.6`) and has a
  greedy fallback for >20k binaries, so solver path can differ by environment; (c) wall-clock-free —
  no `time.time()` seeds found in src/experiments (grep); (d) dict/set iteration — acuity dicts are
  insertion-ordered, no hash-randomization dependence spotted; (e) `results/stress_*.csv`
  (`stress_none/flash/creeping/acuity`, 7–35 rows) are **stale artifacts from an older runner/scale**
  (values incompatible with multi_rep_summary, e.g. flash_flood regrets ~10^2–10^3 vs ~10^4) — recommend
  deleting or documenting to avoid confusion; audit used only `multi_rep_summary.csv`.
- **Missing provenance:** CSVs carry no header metadata (code version, package versions, timestamp,
  git hash). Recommend the runner write a `results/run_manifest.json` on each regeneration.

## Bottom line for coordinator

1. Pairing correct; paired tests appropriate; all t-stats reproduce; every 95% CI excludes 0; effects huge (dz 1.5–4.4).
2. Holm-Bonferroni over 8 tests: **everything stays significant** (max adj. p ≈ 5e-08). One caption sentence suffices.
3. **Sublinearity sentence must go or be rewritten**: shipped epoch data yields beta≈21, CI [−29,+72], nothing
   excludes 1.0; T=6 points cannot support exponent claims. Hedge already exists in Discussion — extend to Results.
4. **Baseline 29% is confounded** (adaptive gamma_eff=0.0 vs robust 0.2 pre-trigger; `src/policies.py:103-107`).
   Post-fix full re-run required (`python experiments/run_stress_tests.py`); all tables/abstract/conclusion numbers stale until then.
5. Pin dependencies + lockfile; add run manifest; remove/document stale `stress_*.csv`; note Table 1 CIs are 1.96·SE not t-based.
