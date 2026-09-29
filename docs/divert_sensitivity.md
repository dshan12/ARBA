# Diversion-mechanism sensitivity (5 reps, seeds 1000–1004)

Probe script: `/tmp/divert_sens.py` (not committed). Uses
`experiments.run_stress_tests.run_single` (+ new optional `policy_kwargs`
passthrough) and `HindsightOracle`. Regret = policy cost − V*; V* and robust
cost cached per (scenario, seed), so robust regret is identical across configs
within a scenario. Metric: mean regret reduction % = (R_robust − R_adaptive)/R_robust × 100.

## A. divert_cost sweep (divert_urgent=False, h=5.0)

| scenario | divert_cost | R_robust | R_adaptive | reduction % | n_diverted | delay (h) |
|---|---|---|---|---|---|---|
| flash_flood | 2.0 | 76609 | 67538 | 11.8 | 197.2 | 2.2 |
| flash_flood | 4.0 | 76609 | 67932 | 11.3 | 197.2 | 2.2 |
| flash_flood | 8.0 | 76609 | 68721 | 10.3 | 197.2 | 2.2 |
| flash_flood | 16.0 | 76609 | 70299 | 8.2 | 197.2 | 2.2 |
| creeping_crisis | 2.0 | 47765 | 27010 | 43.5 | 451.2 | 5.8 |
| creeping_crisis | 4.0 | 47765 | 27912 | 41.6 | 451.2 | 5.8 |
| creeping_crisis | 8.0 | 47765 | 29717 | 37.8 | 451.2 | 5.8 |
| creeping_crisis | 16.0 | 47765 | 33327 | 30.2 | 451.2 | 5.8 |

Gain degrades gracefully over an 8× cost range and stays positive at 16.0.
(n_diverted/delay invariant to divert_cost, as expected — cost only prices,
never triggers, diversion.)

## B. divert_urgent on flash_flood (divert_cost=4.0, h=5.0)

| divert_urgent | R_adaptive | reduction % | n_diverted | delay (h) |
|---|---|---|---|---|
| False | 67932 | 11.3 | 197.2 | 2.2 |
| True | 16429 | 78.6 | 305.4 | 2.2 |

## C. threshold h on flash_flood (divert_cost=4.0, divert_urgent=False)

| h | R_adaptive | reduction % | n_diverted | delay (h) |
|---|---|---|---|---|
| 3.0 | 66911 | 12.7 | 220.4 | 1.2 |
| 5.0 | 67932 | 11.3 | 197.2 | 2.2 |
| 8.0 | 69050 | 9.9 | 171.8 | 3.4 |

Lower h detects ~1h sooner per step and diverts ~25 more patients; regret moves
only ±1.5pp — not knife-edge.

## Recommendations

(a) **divert_cost = 4.0 is defensible as a fast-track clinic price, and
conservative.** A diverted routine patient is charged 4.0 = w_rout(1) × 4h,
i.e. the top of a plausible 2–4h fast-track/urgent-care wait. The alternative
in the saturated sim is queueing behind the surge at 10–40h waits (cost
10–40 at w=1), so 4.0 understates the status-quo cost it replaces. The sweep
supports this: the adaptive gain survives even at 16.0 (above any plausible
fast-track wait), so 4.0 is not load-bearing — it is a conservative,
easy-to-defend pick, not a tuned one.

(b) **divert_urgent=True helps the number enormously (11% → 79%) but should
stay OFF.** The extra ~108 diverted patients are urgent (w=10) charged the
routine-calibrated 4.0 — roughly a 10× undercharge versus their weight-implied
ED wait cost. The 78.6% is therefore mostly a pricing artifact, and diverting
urgent-acuity patients to a fast-track clinic is clinically the hardest part
to defend. Keep `divert_urgent=False` (current default); any future urgent
diversion needs its own weight-scaled price (e.g. ~40) and clinical justification.

(c) **h sensitivity is mild: keep h=5.0.** h=3 buys ~1h faster detection and
+1.4pp regret reduction on flash_flood, h=8 costs −1.4pp — but lower h raises
false-alarm risk in non-surge regimes (unmeasured here; both scenarios contain
a real surge). h=5.0 with ~2h delay sits in the flat middle; no reason to change
the default.

Tests: `pytest tests/test_stress.py -q` → 16 passed after the change.
Committed: only the backwards-compatible `policy_kwargs` passthrough in
`run_single` (message `expt: policy_kwargs passthrough in run_single`).
