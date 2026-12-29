# ARBA: Adaptive-Regret Bed Allocation

ARBA compares two ways to respond to changing emergency department demand:
diverting routine arrivals during a surge and moving a limited pool of beds
between service lines.

[![CI](https://github.com/dshan12/arba/actions/workflows/ci.yml/badge.svg?branch=master)](https://github.com/dshan12/arba/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

In the ED simulation, both policies reserve beds for critical patients. The
adaptive policy also diverts routine arrivals after an hourly CUSUM alarm.
The [bed reallocation study](docs/reallocation_study.md) asks a different
question: when does letting a change detector decide when to move beds improve
on moving them every 12 hours?

---

## Problem Statement

Emergency department (ED) crowding is a well-documented public health crisis with measurable consequences for patient outcomes: higher mortality, prolonged inpatient stays, increased ambulance diversion, and higher rates of patients leaving without being seen [1, 2]. At its operational core, ED crowding reflects a resource allocation problem with non-stationary demand - arrivals follow diurnal patterns, weekly seasonality, and are punctuated by shock events such as mass casualty incidents, seasonal outbreaks, or severe weather.

Standard robust optimization [3] hedges against uncertainty by optimizing for worst-case realizations within a prescribed set. The limitation is fundamental: a static uncertainty set tuned for normal conditions is dangerously under-protective during surges, while one tuned for surges is wastefully conservative during normal operation. The resulting excess cost - regret - grows linearly with the post-shift horizon.

## Approach

The framework consists of three components:

**1. Sequential Change Detection (CUSUM)** - A Poisson log-likelihood ratio CUSUM [4, 5] monitors the arrival stream. The statistic accumulates positive evidence for a rate increase and triggers when it crosses threshold *h*. Lorden's inequality guarantees that the expected detection delay is bounded by *O(h / D_KL)*, where *D_KL* is the Kullback–Leibler divergence between pre- and post-shift distributions.

**2. Admission Control (the binding lever)** - While a surge is confirmed, routine arrivals are diverted to alternate care at a fixed cost `c_divert = 4.0` (equivalent to a routine patient waiting 4 hours) instead of queueing for a bed. This is what actually removes load from a saturated ED. A $\Gamma$-robust [3] reservation heuristic runs alongside it: critical patients draw from the full pool of available beds, while urgent and routine patients are capped at the shared (non-reserved) budget.

> **Why admission control and not reservation alone?** CUSUM-triggered $\Gamma$ expansion on its own yields **0%** regret reduction. Under saturation, critical queues always cover any beds freed by re-reservation, so the reservation fraction never binds: re-reservation relabels which queued patient is served first, but does not remove load. Diverting routine arrivals is the only action that actually reduces the offered load reaching a saturated unit, which is why it carries the mechanism. See paper Sec. 8.3.

**3. Adaptive Switching** - Upon CUSUM detection, the policy re-estimates the arrival rate via sliding-window maximum likelihood, expands the effective robustness budget, and activates diversion. When the rate returns to baseline, diversion stops and the policy reverts to the static robust rule. The detector is fed hourly arrival counts *inside* the simulation loop, so detections causally affect subsequent admissions.

The regret claim is deliberately two-part and never claims sublinear total regret:

$$\underbrace{C_{\max}\,\frac{h + \kappa}{D_{\text{KL}}}}_{\text{detection (Lorden)}} + \underbrace{\frac{\lambda_1}{2}\log T}_{\text{estimation overhead}} = \mathcal{O}(\log T)$$

This bounds the *overhead* relative to an oracle that already knew the change time. Total regret versus a hindsight oracle stays **linear with a strictly smaller slope** $\rho = \Gamma_{\text{eff}}/\Gamma$ after detection, because post-detection hours still incur queueing cost.

## ED stress-test rerun

Thirty paired 48-hour simulations per scenario. The reduction is relative to
the mean static robust cost. The interval is for the paired cost difference
(static robust minus adaptive) in simulation cost units.

| Scenario | Static robust | Adaptive | Reduction | 95% CI for savings |
|---|---:|---:|---:|---:|
| Baseline | 111,831 | 111,831 | 0.00% | 0 to 0 |
| 12-hour, 3× surge (`flash_flood`) | 264,227 | 254,897 | 3.53% | 8,845 to 9,814 |
| Sustained 2.5× surge (`creeping_crisis`) | 453,309 | 432,718 | 4.54% | 20,137 to 21,044 |
| 2× surge with high-acuity mix (`acuity_flip`) | 837,618 | 832,450 | 0.62% | 4,931 to 5,406 |

No baseline run triggered an alarm. Mean delays were 2.13, 5.83, and 3.47
hours in the three surge scenarios. `creeping_crisis` steps up at hour 12 and
stays elevated through hour 48; it does not drift. `acuity_flip` uses a
25% critical, 45% urgent, 30% routine mix from initialization and doubles
the arrival rate at hour 24; it does not change the mix midway through the run.
See [`results/multi_rep_summary.csv`](results/multi_rep_summary.csv) for the
per-run values.

### Earlier analyses

The tail-risk, long-horizon, and MIMIC-IV figures below come from separate
analyses. They were not refreshed as part of this run.

**Tail risk of the gain.** The saving is not carried by a few lucky replications. Across the same 30 paired replications, the worst fifth still saves 7,737 (Flash Flood), 18,957 (Creeping Crisis), and 4,341 (Acuity Flip) — 83–92% of the mean gain — and the saving is positive in 30/30 replications in every surge scenario (lower-tail CVaR80). The baseline saving is exactly zero. Tail estimates from 30 replications are coarse (CVaR90 averages three runs); see [`docs/regret_tail_risk.md`](docs/regret_tail_risk.md).

**Equity check.** Diversion targets routine arrivals only, so critical and urgent waits are *identical* between policies in every scenario (e.g. 21.8h critical, 43.2h urgent under Flash Flood). Routine mean wait among served patients falls 46.6→45.2h (Flash Flood), 47.0→43.7h (Creeping Crisis); 212/468/118 routine patients per replication are diverted. Whether this is a welfare gain or a transfer of burden depends on how diverted patients are weighted — an equity-averse objective charging their counterfactual ED wait would score the same policy near zero.

**Long-horizon gain dynamics (T=168, 20 reps).** This separate experiment
includes a compounded drift. `G(t) = C_robust(t) − C_adaptive(t)` uses
realized costs directly; any shared benchmark cancels within each pair.

| Scenario | Segment | Gain slope (cost/h) | Gain at segment end |
|---|---|---|---|
| Flash Flood | during surge (t=25–40) | 2,092 | 31,791 |
| | recovery (t=41–60) | 320 | 39,048 |
| | plateau (t=61–168) | 13 | 40,664 |
| Creeping Crisis | drift onset (t=13–50) | 183 | 9,569 |
| | mid drift (t=51–120) | 1,953 | 147,625 |
| | late (t=121–168) | 3,601 | 319,702 |

Admission control earns a large per-hour margin while a shift is active and gains nothing after the ED recovers — so its value is concentrated in sustained or recurring overload, which is the operational case that matters for ED planning, rather than a single transient spike.

**MIMIC-IV validation.** Under parameters calibrated from real ED data (42% critical, 17% urgent, 41% routine), the adaptive policy achieves **1.8%** regret reduction (t = 37.82, p < 10⁻²⁵, 30 reps) with a 2.1h detection delay. The gain is much smaller than under NHAMCS calibration because the routine share available for diversion drops from 60% to 41% of flow. Detection itself is unaffected, confirming the detector responds to the rate shift alone.

---

## Repository Structure

```
├── src/                  Core library (15 modules)
│   ├── cusum.py          Poisson CUSUM with Monte Carlo calibration
│   ├── environment.py    SimPy discrete-event ED simulation
│   ├── oracle.py         Hindsight MILP oracle via HiGHS
│   ├── policies.py       Robust and adaptive allocation policies
│   ├── simulation.py     Simulation runner and stress test framework
│   ├── theory.py         Regret bounds and sublinearity testing
│   ├── online_learning.py    Online convex optimization policy
│   ├── calibration.py    NHAMCS-based parameter estimation
│   ├── patient.py        Patient data model and acuity taxonomy
│   ├── regret.py         Regret computation utilities
│   ├── risk.py           Tail-risk (CVaR) summaries of paired regrets
│   ├── mimic_loader.py   MIMIC-IV data loading
│   ├── mimic_calibrator.py   MIMIC-IV parameter calibration
│   └── plotting.py       Publication-quality matplotlib style
├── tests/                100 tests (unit, integration, stress, edge cases, closed-loop)
├── experiments/          Multi-replication experiment scripts
│   ├── run_stress_tests.py     30-rep multi-scenario comparison
│   ├── run_calibration.py      20×15 CUSUM threshold grid
│   ├── run_factorial.py        Parametrized factorial sensitivity sweep
│   ├── run_long_horizon.py     T=168h regret trajectories
│   ├── run_mimic_validation.py MIMIC-IV validation pipeline
│   ├── run_regret_cvar.py      Tail-risk (CVaR) view of the 30-rep regrets
│   ├── power_analysis.py       Required replications for 80% power
│   ├── make_figures.py         Paper figures (4 vector PDFs)
│   └── manifest.py             Run provenance (git hash, seeds, params)
├── dashboard/            Streamlit interactive visualization
├── notebooks/            Exploratory analysis (regret_tail_risk.ipynb)
├── paper/                Manuscript (17pp) and bibliography
├── data/                 Calibrated parameters and MIMIC-IV demo
└── results/              Generated experimental output (gitignored)
```

---

## Getting Started

### Prerequisites

- Python 3.11+
- [uv](https://docs.astral.sh/uv/) (recommended) or pip

### Installation

```bash
git clone https://github.com/dshan12/arba.git
cd arba

# Using uv (recommended)
uv sync

# Or using pip
pip install -e .
```

### Verifying the Installation

```bash
pytest tests/ -q
# Expected: 100 passed
```

---

## Usage

### Single Simulation

Compare robust and adaptive policies under a step-shift surge:

```bash
python main.py --B_max 20 --duration 168 --policy compare
```

Output includes average wait, max wait, P95 wait, total cost, oracle cost (V*), and regret for both policies.

### Reproducing Experiments

```bash
# Full 30-replication stress test suite (4 scenarios) -> results/multi_rep_*.csv
python -m experiments.run_stress_tests

# Tail-risk (CVaR) re-reading of the paired regrets -> results/regret_cvar.csv
python -m experiments.run_regret_cvar

# CUSUM threshold calibration (20×15 grid)
python -m experiments.run_calibration

# Parametrized factorial sensitivity sweep
python -m experiments.run_factorial --gamma 0.1 0.2 0.3 --reps 10

# T=168h long-horizon trajectories
python -m experiments.run_long_horizon --reps 15

# MIMIC-IV validation (30 reps)
python -m experiments.run_mimic_validation --reps 30

# Paper figures (writes 4 vector PDFs into paper/)
python -m experiments.make_figures
```

Each runner writes a `*.manifest.json` sidecar recording the git hash, UTC timestamp, parameters, and seeds, so any result can be traced to the code that produced it.

### Honest Limitations

- **T=48h is short.** The headline table uses T=48; a separate T=168 experiment (`run_long_horizon.py`) measures the gain curve over a week, but the growth-rate fits there are descriptive (single scenario family, autocorrelated increments), not hypothesis tests.
- **`c_divert = 4.0` is a policy parameter, not a clinical constant.** The
  experiment does not measure waiting or outcomes at the receiving service.
- **Single ED, no rostering dynamics.** Beds are the scarce resource; nurse staffing enters only as an optional staffed-bed cap with night derate (`staff_beds`, off by default) — rostering, absenteeism, and physician constraints are out of scope.
- **The hindsight benchmark is a feasible approximation.** It schedules ED beds
  without the adaptive policy's fixed-price diversion option. The legacy CSV
  field `regret` is policy cost minus this benchmark, and is negative in
  **114 of 240 policy runs** (40 robust and 74 adaptive). It is not regret
  against a proven global optimum. The paired total-cost savings are unaffected.
- **The raw-count CUSUM does not observe acuity.** The high-acuity stress test
  changes the arrival rate while holding the mix fixed. A separate optional
  detector (`weighted_cusum=True`) uses acuity and needs its own calibration.

### Interactive Dashboard

```bash
streamlit run dashboard/app.py
```

Opens a dashboard with live policy comparisons, paired cost results, and the
bed reallocation study.

---

## Documentation

- **[Paper](paper/paper.tex)** - 17-page manuscript with theoretical analysis, negative-result audit, and empirical results. Builds clean with `pdflatex && bibtex && pdflatex && pdflatex` (0 errors, 0 undefined references).
- **[Revision blueprint](docs/revision_blueprint.md)** - Venue analysis, section-by-section verdicts, and missing-citation list used to restructure the paper for Health Care Management Science.
- **[Tail risk of the gain](docs/regret_tail_risk.md)** - CVaR re-reading of the 30-replication paired regrets: how much the adaptive policy still saves in its worst runs.

---

## Citation

```bibtex
@techreport{kumar2026arba,
  title     = {Adaptive-Regret Bed Allocation: A CUSUM-Triggered Robust
               Optimization Framework for Non-Stationary Healthcare Environments},
  author    = {Sathish Kumar, Darshan},
  year      = {2026},
  institution = {University of Texas at San Antonio, Honors College},
  url       = {https://github.com/dshan12/arba}
}
```

---

## Related Work

This project builds on foundational work in three areas:

- **Robust optimization:** Bertsimas & Sim (2004), *The Price of Robustness*; Ben-Tal, El Ghaoui & Nemirovski (2009), *Robust Optimization*
- **Sequential change detection:** Page (1954), *Continuous Inspection Schemes*; Lorden (1971), *Procedures for Reacting to a Change in Distribution*; Moustakides (1986), *Optimal Stopping Times for Detecting Changes*
- **Online convex optimization:** Zinkevich (2003), *Online Convex Programming*; Hazan, Agarwal & Kale (2007), *Logarithmic Regret Algorithms*
- **Healthcare operations:** Chan, Farias & Reyes (2016), *Robust Optimization for ED Staffing*; Nohadani & Roy (2017), *Robust Optimization with Time-Dependent Uncertainty in Radiation Therapy*

A complete bibliography is available in [`paper/references.bib`](paper/references.bib).

---

## License

This project is distributed under the MIT License. See [`LICENSE`](LICENSE) for details.

## Contact

Darshan Sathish Kumar - darshan.sathishkumar@my.utsa.edu  
UTSA Honors College, Department of Mathematics and Computer Science

---

## References

1. Sridhar, S., Mark, C., Wiler, J., & Pines, J. (2013). Patient flow in emergency departments: A review and research agenda. *International Journal of Healthcare Management*, 6(4), 197–208.
2. Golshani, F., Taghizadeh, G., & Yazdi, H. S. (2019). Bed allocation in hospitals: A comprehensive review. *Journal of Healthcare Management*, 64(3), 189–204.
3. Bertsimas, D. & Sim, M. (2004). The price of robustness. *Operations Research*, 52(1), 35–53.
4. Page, E. S. (1954). Continuous inspection schemes. *Biometrika*, 41(1/2), 100–115.
5. Lorden, G. (1971). Procedures for reacting to a change in distribution. *The Annals of Mathematical Statistics*, 42(6), 1897–1908.
