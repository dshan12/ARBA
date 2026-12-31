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

Robust optimization [3] hedges against uncertainty within a prescribed set.
In this setting, a fixed reservation may be a poor fit when demand changes.
The simulations measure the cost of the fixed rule and the adaptive rule on
the same arrival stream.

## Approach

The framework consists of three components:

**1. Sequential change detection.** A Poisson CUSUM monitors hourly arrivals
and raises an alarm when the score crosses threshold *h*.

**2. Admission Control (the binding lever)** - While a surge is confirmed, routine arrivals are diverted to alternate care at a fixed cost `c_divert = 4.0` (equivalent to a routine patient waiting 4 hours) instead of queueing for a bed. This is what actually removes load from a saturated ED. A $\Gamma$-robust [3] reservation heuristic runs alongside it: critical patients draw from the full pool of available beds, while urgent and routine patients are capped at the shared (non-reserved) budget.

When all available beds are claimed by critical patients, changing the
reservation does not change whom the rule admits. Diverting arrivals
changes the load entering the queue.

**3. Adaptive Switching** - Upon CUSUM detection, the policy re-estimates the arrival rate via sliding-window maximum likelihood, expands the effective robustness budget, and activates diversion. When the rate returns to baseline, diversion stops and the policy reverts to the static robust rule. The detector is fed hourly arrival counts *inside* the simulation loop, so detections causally affect subsequent admissions.

The manuscript gives a detection-delay bound for independent Poisson counts
and a detector tuned to the actual shift. It does not establish an
estimation-regret rate for the sliding-window estimator or a regret slope for
the implemented policy. Bed capacity alone cannot bound queueing cost.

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

**Preliminary MIMIC-IV demo calibration.** The demo uses admission type as
an acuity proxy rather than measured ESI triage scores. In the historical
paired simulation, the adaptive policy saved about 6,398 modeled cost units
and the mean detection delay was 2.1 hours. This checks sensitivity to an
alternative calibration; it does not establish clinical validity.

---

## Repository Structure

```
├── src/                  Core library (15 modules)
│   ├── cusum.py          Poisson CUSUM with Monte Carlo calibration
│   ├── environment.py    SimPy discrete-event ED simulation
│   ├── oracle.py         Hindsight MILP oracle via HiGHS
│   ├── policies.py       Robust and adaptive allocation policies
│   ├── simulation.py     Simulation runner and stress test framework
│   ├── theory.py         Poisson delay bound and historical diagnostics
│   ├── online_learning.py    Online convex optimization policy
│   ├── calibration.py    Synthetic parameter fitting and MIMIC-IV demo option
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
│   ├── run_mimic_validation.py MIMIC-IV calibration experiment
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

# MIMIC-IV demo calibration experiment (30 reps)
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

- **[ED admission-control manuscript](paper/paper.tex)** — CUSUM-triggered admission and reservation decisions for a single emergency department.
- **[ED reference audit](docs/reference_audit.md)** — Source checks and corrections for the original manuscript.
- **[Bed-reallocation extension manuscript](paper/reallocation.tex)** — When to move vacant beds between units, and how switching costs and equity affect the result. See the [study documentation](docs/reallocation_study.md) for experiment details.
- **[Revision blueprint](docs/revision_blueprint.md)** - Venue analysis, section-by-section verdicts, and missing-citation list used to restructure the paper for Health Care Management Science.
- **[Tail risk of the gain](docs/regret_tail_risk.md)** - CVaR re-reading of the 30-replication paired regrets: how much the adaptive policy still saves in its worst runs.

Build the two PDFs from the repository root:

```bash
cd paper
latexmk -pdf -interaction=nonstopmode -halt-on-error paper.tex reallocation.tex
```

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
- **Healthcare operations:** Hu, Chan & Dong (2025), *Prediction-Driven Surge Planning with Application to Emergency Department Nurse Staffing*; Nohadani & Roy (2017), *Robust Optimization with Time-Dependent Uncertainty in Radiation Therapy*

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
