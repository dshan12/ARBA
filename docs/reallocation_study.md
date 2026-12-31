# Does detecting a demand change before reallocating beds help?

*A simulation study of allocation-timing rules under non-stationary hospital
demand.*

## Research question

> When hospital demand changes, does detecting that change before reallocating
> beds improve performance compared with simpler allocation rules?

### Relation to earlier work

[Flexible bed allocations for hospital wards](https://doi.org/10.1007/s10729-016-9364-4)
already uses Erlang loss models to study ward capacity and compares dedicated,
pooled, and earmarked beds.
[Efficient Short-Term Allocation and Reallocation of Patients to Floors of a
Hospital During Demand Surges](https://doi.org/10.1287/opre.1080.0584) studies
proactive patient transfers in anticipation of a surge.
[Dynamic allocation of bed capacity during pandemic outbreaks](https://doi.org/10.1007/s10729-025-09747-1)
uses stochastic lookahead and models the lead time for repurposing rooms.
The question here is narrower: in a fixed pool of beds, what does triggering
a review from observed arrivals buy relative to reviewing on a clock, when
transfers cost money and occupied beds cannot move? These comparisons place
the study in context; they do not establish priority for the question or method.

Four rules are compared on identical demand realisations:

| Rule | What it does |
|---|---|
| **Fixed** | Keeps the original bed allocation. |
| **Periodic** | Re-solves the allocation every fixed interval (12 h). |
| **Change-triggered** | Re-solves only when a per-unit CUSUM fires. |
| **Oracle** | Knows the true demand trajectory (clairvoyant benchmark). |

Outcomes are reported separately: **unmet demand**, **unused capacity**, and
the **cost of changing allocations** (switching cost). We report whatever the
experiments show, including the regimes where the simpler rule wins.

## Model

A pool of `B` beds is split across `K` service lines ("units"); the **split is
the decision**. Each unit is an `M/M/c/c` loss system, so an arrival that finds
no free bed *in its own unit* is **unmet** (offloaded to alternate care). Beds
assigned to one unit cannot serve another, so a stale split leaves one unit
idle while another blocks demand — this is the mechanism that makes *when* you
reallocate matter.

- **Offered load** `l_k = λ_k · E[S_k]` (Erlangs).
- **Blocking probability** with `x_k` beds is `B_erlang(l_k, x_k)`; the
  **blocked-patient rate** is `λ_k · B_erlang(l_k, x_k)` (equivalently the
  Erlang loss `l_k · B_erlang` in *bed-hours*, i.e. `l_k` per hour).
- Defaults: `K = 2` (high-acuity `crit`, general `gen`), `E[S] = (3, 1.5)` h,
  baseline rates `λ = (2, 8)`, `B = 20`, horizon `T = 168` h, switching cost
  `c = 5` per bed moved.

### Why a loss system, and why *composition* shifts

Reallocation is fundamentally about moving capacity *released by a shrinking
unit* to a *growing* one, so the cleanest and most decision-relevant regimes
are **composition shifts** (one unit's demand rises while the other's falls).
A **pure volume surge** (both units rise) is retained as a boundary case: the
system saturates, most occupants are un-evictable, and although reallocation is
*not* impossible, its relative value is much smaller and detection-based rules
capture less of it. The contrast between the two families is one of the study's
findings.

### Objective: blocked *patients*, not bed-hours

The reported outcome is blocked *patients*, so the allocation minimizes
`Σ_k w_k · λ_k · B_erlang(l_k, x_k)`. Since `λ_k = l_k / E[S_k]`, the per-load
weights passed to `optimal_split` are `w_k / E[S_k]`
(`patient_alloc_weights`). With heterogeneous service times this is **not** the
same as minimizing lost bed-hours — using the raw weights would over-provision
the long-stay unit. The test suite pins the distinction.

## Optimal static allocation (theory)

Minimising total weighted expected loss,

```
min_{x >= 0, sum x = B}  Σ_k w_k · l_k · B_erlang(l_k, x_k),
```

is a separable convex integer program (`w_k · l_k · B_erlang` is convex and
non-increasing in `x_k`). **Greedy marginal allocation** — give each successive
bed to the unit with the largest marginal loss reduction — is therefore exactly
optimal; it is checked against brute force in the test suite.

## When does adaptation pay? (theory)

Let `L(x; l) = Σ_k w_k · l_k · B_erlang(l_k, x_k)` (cost/hour) and let

```
Δ = L(x_stale; l) − L(x*; l)  >= 0
```

be the **misallocation penalty** per hour of holding a stale split. This is
a steady-state comparison on a single constant-load episode of duration `H`.
Suppose a policy makes one fully feasible transfer to the optimal split after
`d` hours, with no false alarms, return move, or explicit idle-capacity charge.
It avoids `Δ` per hour for the remaining `H − d` hours and pays `c_switch`
per transferred bed. The break-even condition when `d < H` is:

```
change-triggered beats fixed  <=>  Δ · (shift duration − delay) > c_switch · beds_moved
```

If `d ≥ H`, no switch occurs within the episode and the two costs tie in
this calculation. Here `d` is time to the completed move, not necessarily
the alarm time. In the simulator, transfers can be partial, the estimated
split can differ from the optimum, and total cost can also include idle
bed-hours and a return move. The inequality is an interpretation of the
model, not a threshold estimated by the duration sweep.

The periodic comparison in `src/reallocation/theory.py` is an approximation
under a constant transfer size, uniform shift phase, and a long-run alarm
frequency of `1/ARL0`. A review or alarm need not move any beds, and
`horizon/ARL0` is not an exact finite-horizon alarm count.

## Experimental design

- **Common random numbers.** One NHPP demand stream is drawn per seed by
  Lewis–Shedler thinning and shared by all four rules, so every difference is
  attributable to allocation timing, not demand noise.
- **Repetitions.** 40 paired replications per regime (`results/reallocation_study.csv`).
- **Regimes.** `stable`, `sudden` (sustained composition shift at t=48),
  `gradual` (48 h ramp), `spike` (12 h composition spike), `volume` (pure
  volume surge, boundary).
- **CUSUM.** Per-unit two-sided Page CUSUM tuned to a proportional shift of
  `rel_shift = 1.0`. The main comparison uses `h = 8`; the threshold sweep
  is exploratory and reuses seeds from the main study.
- **Oracle.** A clairvoyant heuristic that considers the current-load optimum
  and checks its benefit against switching cost using the future demand curve.
  It does not optimize an entire sequence of moves.

## Results (40 paired replications)

Every timing rule can now complete an outstanding transfer as occupied beds
become available, and no transfers are charged at the end of the run. The
default study rerun produced these means for weighted unmet demand:

| Regime | Fixed | Periodic | Change-triggered | Oracle |
|---|---:|---:|---:|---:|
| stable | 231.0 | 235.9 | 232.8 | 231.0 |
| sudden | 366.9 | 239.9 | 233.8 | 218.4 |
| gradual | 333.4 | 233.2 | 238.8 | 224.8 |
| spike | 238.7 | 267.2 | 246.5 | 238.7 |
| volume | 1002.8 | 909.4 | 905.5 | 897.2 |

Mean composite cost at 5 cost units per bed moved:

| Regime | Fixed cost | Periodic cost | CT cost | Oracle cost | CT / periodic switching |
|---|---:|---:|---:|---:|---:|
| stable | 1129.6 | 1231.1 | 1145.7 | 1129.6 | 5.6 / 70.1 |
| sudden | 1783.9 | 1309.0 | 1237.1 | 1143.5 | 44.1 / 98.0 |
| gradual | 1630.3 | 1275.4 | 1258.4 | 1176.6 | 47.5 / 85.6 |
| spike | 1197.7 | 1398.4 | 1268.5 | 1197.7 | 70.6 / 129.5 |
| volume | 1500.7 | 1528.2 | 1499.4 | 1500.3 | 25.9 / 44.8 |

On the abrupt shift, change-triggered allocation prevented about 133 more
turnaways than holding the original split and incurred less than half the
switching cost of the periodic rule. On gradual drift, periodic served more
patients, while change-triggered had the lower composite cost. The fixed split
had the lowest mean cost under stable demand and during the 12-hour spike
(tied with clairvoyance). In the volume surge, both online rules served around
95 more patients than the fixed rule, but composite costs were close: more
idle bed-hours and transfer costs offset much of the reduction in turnaways.

### When adaptation pays: the crossover

A shift-duration sweep (`results/reallocation_sweep_duration.csv`,
`fig_realloc_duration.pdf`) locates the boundary directly:

| Shift duration | 2 h | 4 h | 6 h | 9 h | 12 h | 18 h | 24 h | 36 h | 60 h |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CT − Fixed unmet | +0.4 | +4.9 | +10.1 | +9.7 | +7.8 | −0.2 | −5.1 | −21.8 | −55.2 |

Mean unmet demand was almost tied at 18 hours. The first tested duration with
a difference larger than one patient in favor of detection was 24 hours.
This is a comparison of sample means, not an estimated duration threshold.

### Detection sensitivity vs. false alarms

Threshold sweep (`results/reallocation_sweep_threshold.csv`):

| `h` | 1 | 2 | 3 | 5 | 8 | 12 |
|---|---:|---:|---:|---:|---:|---:|
| switching cost under stable demand | 952.5 | 352.9 | 130.4 | 33.1 | 8.1 | 0.0 |
| unmet on shift (sudden) | 250.3 | 239.4 | 233.1 | 235.1 | 235.8 | 235.3 |
| mean hour of first alarm | 2.6 | 8.9 | 24.2 | 47.4 | 52.8 | 57.4 |

The shift starts at hour 48. Small thresholds often fired before the shift and
incurred more switching cost even when the demand rate was stable. In this
sweep, changing the threshold from 8 to 12 eliminated stable-demand alarms
without materially changing mean unmet demand in the sustained shift.

### Switching cost

`results/reallocation_sweep_switchcost.csv`, `fig_realloc_switchcost.pdf`:
For the sustained shift, mean composite cost favored change-triggered at 50
per bed moved and favored fixed at 80. For the 12-hour spike, change-triggered
was slightly cheaper at zero but more expensive at every positive price tested.

## Equity and demand uncertainty

The timing study above optimises one objective — weighted blocked patients — and
scores distributional outcomes only after the fact. Sun et al. (2023), studying
anesthesiologist scheduling under demand uncertainty, argue for three changes
that transfer directly: put equity **inside** the optimisation; trace the
efficiency/equity trade-off with an ε-constraint frontier; and handle demand
uncertainty with CVaR rather than a point forecast. This section adds those to
the allocation decision and measures what they cost.

### Model

Let `u_k = λ_k · B_erlang(l_k, x_k)` be the blocked-patient rate at unit `k`
(patients/h) and `b_k = B_erlang(l_k, x_k)` its blocking probability. The
equity functional is the sum of absolute deviations

```
E(x; l) = Σ_k |b_k − mean(b)|,
```

the form Sun et al. found to give the best runtime/quality trade-off. (The
absolute blocked-rate form `Σ|u_k − mean(u)|`, the range, and the max are also
implemented; the scale-free probability form is the default because the units
differ in size — 2 vs 8 arrivals/h.) The equity-constrained allocation solves

```
min_x  Σ_k a_k · l_k · B_erlang(l_k, x_k)
s.t.   E(x; l) <= ε,   Σ_k x_k = B,   x_k ∈ Z_+,
```

with `a_k = w_k / E[S_k]`, so the objective remains blocked patients. For a
finite set of load scenarios `l^(s)` with equal probability, the CVaR-robust
version replaces the objective with

```
tail score = mean of the largest ceil((1−α) · n) scenario losses
scenario loss(s) = Σ_k a_k · l_k^(s) · B_erlang(l_k^(s), x_k)
```

where `n` is the number of scenarios. This approximates CVaR by including
whole scenarios (two of nine at α = 0.8) and can be combined with the
equity cap. The solver enumerates every integer
composition of `B`: exact for the two-unit instance (21 splits), guarded for
larger `K` (`src/reallocation/equity.py`). The unconstrained case remains the
exact separable-convex `optimal_split`.

The policies now accept an optional
`allocator(loads, B, alloc_weights, mean_service)` hook. Its default is
`optimal_split`, so every result above is unchanged. The equity experiment
passes an allocator whose cap is a fraction of the *efficiency* split's
disparity, recomputed at each revision; `frac = 0.5` asks for at most half the
disparity of the efficiency benchmark at whatever loads are currently
estimated. This makes the cap scale-free and lets the same rule run in every
regime.

### The frontier is discrete, and the last mile of equity is expensive

`results/reallocation_equity_frontier.csv` enumerates the exact nondominated
points at each regime's evaluation-time load vector:

| Regime (load crit/gen) | Split | Weighted blocked/h | SAD | Note |
|---|---:|---:|---:|---|
| stable (6, 12) | 7 / 13 | 1.609 | 0.030 | min SAD |
| | 6 / 14 | 1.468 | 0.148 | |
| | 5 / 15 | **1.407** | 0.275 | efficiency |
| composition shift (12, 6) | 13 / 7 | 1.360 | 0.030 | min SAD |
| | 12 / 8 | **1.282** | 0.077 | efficiency |
| volume surge (12, 21.6) | 7 / 13 | 8.393 | 0.041 | min SAD |
| | 6 / 14 | 8.104 | 0.148 | |
| | 4 / 16 | 7.593 | 0.365 | 50% cap |
| | 0 / 20 | **6.867** | 0.801 | efficiency — crit starved |

The volume row is the important one: under equal clinical weights the
efficiency split gives the critical unit **zero beds** and blocks 100% of its
arrivals, because the general unit has 1.8× the offered load. A cap at 50% of
the efficiency split's disparity moves four beds to crit (4/16): weighted
blocked patients rise 10.6% (6.87 → 7.59/h) and SAD falls 54% (0.801 → 0.365).
A tighter 25% cap moves six beds and costs 18%. This is a distributional choice,
not an efficiency improvement: the total number of blocked patients rises
either way. Even the most equitable split (7/13) leaves the critical unit
blocking ~49% of its arrivals under this surge — equity redistributes scarcity,
it does not create capacity.

For the composition shift the frontier has only two points: one bed separates
the efficiency split (12/8, SAD 0.077) from the most equitable split (13/7, SAD
0.030), at +6.1% blocked patients. A 25%-of-baseline cap is **infeasible** here
— the minimum achievable SAD is 39% of the efficiency split's — and the solver
flags it rather than silently violating the cap. That is a discreteness artifact
of two units, not a modelling failure.

For stable demand, the frontier shows the same convexity: reducing disparity by
46% (0.275 → 0.148) costs +4.3%, while reducing it by 89% (→ 0.030) costs
+14.4%. The marginal price of equity rises steeply.

### Simulated price of equity (20 paired replications)

The same timing rules were run with an equity-aware allocator (`frac = 0.5`),
all starting from the same efficiency base split. `Δ` compares the mean to the
efficiency-only version of the same timing rule. A negative SAD change means
blocking probabilities became more similar.

| Regime | Periodic Δunmet | Periodic ΔSAD | CT Δunmet | CT ΔSAD |
|---|---:|---:|---:|---:|
| stable | +6.2% | −69.1% | −0.1% | −5.7% |
| sudden | +0.7% | −55.1% | −1.0% | −38.5% |
| gradual | +0.7% | −52.7% | −1.5% | −22.5% |
| spike | +5.8% | −60.3% | +7.4% | −48.8% |
| volume | +9.1% | −54.3% | +9.2% | −51.9% |

The table shows percentage changes in means. Under the volume surge, the
equity cap reduced blocking disparity by about half and raised unmet demand by
about 9% for both timing rules. During sustained composition shifts, the
periodic rule's unmet demand increased by less than 1%, and mean unmet demand
under the change-triggered rule fell slightly.

The realized disparity falls in every regime, including the ones where the
analytic cap was over-binding because of discreteness. The cap is evaluated on
estimated loads at each revision, however, so it is a design constraint, not a
hard guarantee on realized disparity.

### CVaR targets and blocking disparity

The CVaR design uses nine equiprobable scenarios formed by scaling each unit's
load by `{0.85, 1.0, 1.15}` (`α = 0.8`; `α = 0.9` is also reported). At the
stable load vector the CVaR-optimal split (3/17) raises expected blocked
patients by 6.3% (1.481 → 1.574/h) to cut CVaR80 by 3.6% (2.142 → 2.064/h); it
does so by moving two beds from the critical to the general unit, and SAD rises
from 0.275 to 0.549. In the paired simulation, the CVaR-robust periodic rule
shows the same direction:

| Regime | Δunmet vs efficiency-only | ΔSAD vs efficiency-only |
|---|---:|---:|
| stable | +3.7% | +52.6% |
| sudden | +3.1% | +18.9% |
| gradual | +4.2% | +24.8% |
| spike | +4.0% | +47.9% |
| volume | −0.4% | +6.0% |

Periodic CVaR targets increased mean disparity in every regime. The combined
equity and CVaR rule had the same simulated outcomes as the equity-only rule
in these runs.

### What this extension does and does not show

- It shows that equity and demand uncertainty can be put **inside** the
  allocation decision, solved exactly for the two-unit instance, and priced on
  the same scale as the timing results. The allocator hook is backward
  compatible: the default timing study is unchanged.
- On a transient spike, the equity-aware change-triggered rule had higher
  mean unmet demand than fixed (269.7 vs 242.9) and its own efficiency-only
  version (251.1).
- The equity metric is on **blocking probabilities**, not clinical outcomes, and
  the clinical weights are equal in this study. If the critical unit carried a
  higher weight, the efficiency split would already protect it; the equity
  constraint is about process fairness across service lines, not triage
  priority.
- The ±15% scenario set is a stress test, not a calibrated forecast
  distribution. The CVaR numbers are illustrative of the mechanism, not a
  demand-forecast validation.
- Exact enumeration is limited to small `K`
  (`C(B+K−1, K−1) <= 200,000`); a larger instance raises rather than silently
  falling back to an unverified heuristic. The efficiency-only solver remains
  exact for any `K`.
- The frontier is **discrete**. A cap just below a frontier point can force a
  much more equitable and much more expensive split; this is visible in the
  stable row above and is a property of integer bed allocation, not an
  optimisation error.

## Limitations

- The model has two units, exponential service times, and no waiting queues
  or boarding. The size of the effects could change under those extensions.
- The detector is tuned to a proportional shift of a specified size.
  Different shift magnitudes can change the timing comparison.
- The oracle is a clairvoyant heuristic. It has the lowest mean unmet demand
  in these runs, but it does not provide a bound on composite cost.
- Demand is synthetic. The results do not establish performance at a hospital.

## Reproducibility

```
python -m experiments.run_reallocation_study --reps 40
python -m experiments.run_reallocation_sensitivity --sweep duration
python -m experiments.run_reallocation_sensitivity --sweep threshold
python -m experiments.run_reallocation_sensitivity --sweep switchcost
python -m experiments.run_reallocation_equity --reps 20
python -m experiments.make_reallocation_figures
python -m pytest tests/test_reallocation.py tests/test_reallocation_equity.py
```

The raw study, equity simulation, and sensitivity CSVs have `.manifest.json`
sidecars with the run parameters and seeds. Sources: `src/reallocation/` (`allocation.py`,
`model.py`, `policies.py`, `scenarios.py`, `metrics.py`, `theory.py`,
`equity.py`); `experiments/run_reallocation_study.py`,
`experiments/run_reallocation_sensitivity.py`,
`experiments/run_reallocation_equity.py`,
`experiments/make_reallocation_figures.py`;
`tests/test_reallocation.py`, `tests/test_reallocation_equity.py`.
The equity figure is `paper/fig_realloc_equity.pdf`.

## Relation to ARBA

The ED admission-control experiment changes which patients enter the queue.
This study keeps arrivals the same and changes how beds are divided between
units. Both use CUSUM, but their costs measure different decisions and cannot
be compared directly.
