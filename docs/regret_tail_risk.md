# Tail risk of the adaptive gain

Sun et al. (2023) study anesthesiologist scheduling under demand uncertainty and
judge schedules on CVaR and equity rather than the mean alone, because a policy
that wins on average can still lose badly in a minority of runs. This note applies
the CVaR lens to ARBA's existing comparison. It does not change the model, the
policies, the calibration, or the research question: it re-reads the paired
per-replication regrets already produced by `experiments/run_stress_tests.py`.

## What is measured

For each replication `r` and scenario, both policies face the same patients and
the same hindsight optimum `V*(r)`, so the regret difference is

```
gain(r) = regret_robust(r) - regret_adaptive(r)
```

`gain` is positive when adaptation saves cost. The mean of `gain` is the headline
reduction. The lower-tail CVaR at level `α` is the average of the worst
`(1 - α)` share of replications — the saving the policy still delivers in its bad
runs. It is computed with `src.risk.lower_tail_cvar`.

## Result

30 paired replications per scenario (same seeds, common random numbers):

| Scenario | Mean gain | Share of robust regret | CVaR80 gain | CVaR90 gain | Worst replication |
|---|---:|---:|---:|---:|---:|
| Flash Flood | 9,329 | 11.8% | 7,737 (9.8%) | 7,495 (9.5%) | 7,172 |
| Creeping Crisis | 20,591 | 39.2% | 18,957 (36.1%) | 18,612 (35.4%) | 18,480 |
| Acuity Flip | 5,169 | 2.3% | 4,341 (1.9%) | 4,165 (1.8%) | 3,960 |
| Baseline (no surge) | 0 | 0.0% | 0 | 0 | 0 |

The adaptive advantage is not carried by a few lucky replications: it is positive
in 30/30 replications in every surge scenario, and the worst fifth of runs still
retains 83% (Flash), 92% (Creeping), and 84% (Acuity Flip) of the mean gain. The
baseline row is the specificity check and is exactly zero, because the CUSUM never
fires and the two policies coincide.

## Caveats

- 30 replications is a small sample for a tail statistic. CVaR80 averages six
  observations and CVaR90 averages three, so the 90% column is coarse. Read it as
  a sanity check on the sign and rough size of the tail, not as a precise estimate.
- One seed family (`base_seed = 1000`) and one parameter set. This is a re-reading
  of the reported runs, not a new sensitivity study.
- The gain is a cost difference under the project's existing weights (critical
  100, urgent 10, routine 1) and diversion price. It is not a welfare statement;
  the equity caveat in the README still applies.

## Reproducing

```bash
python -m experiments.run_stress_tests   # writes results/multi_rep_summary.csv
python -m experiments.run_regret_cvar    # writes results/regret_cvar.csv
```

`experiments/run_regret_cvar.py` only reads the first file. It raises a clear
error if the stress-test output is missing. The `notebooks/regret_tail_risk.ipynb`
notebook shows the same table and the per-replication gain distribution; it needs
Jupyter, which is not a project dependency.

Sun et al.'s equity-constrained idea is already represented in this repository by
`src/equity.py` and `experiments/run_equity_frontier.py`, which score diversion on
efficiency, equity, and opportunity and trace the ε-constraint frontier. This note
adds only the missing risk lens.

## Reference

Sun, K., Sun, M., Agrawal, D., Dravenstott, R., Rosinia, F., and Roy, A. (2023).
"Equitable anesthesiologist scheduling under demand uncertainty using
multiobjective programming." *Production and Operations Management* 32(11),
3565–3583.
