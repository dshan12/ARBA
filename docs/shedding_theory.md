# Load-Shedding Gain Bound (Theorem 3c) — referee-checkable derivation

## Setup
Baseline rate $\lambda_0$ (10/hr). Surge: rate jumps to
$\lambda_1 = m\lambda_0$ for $H$ hours ($m$ = `surge_mult`, $H$ = `surge_hours`).
While CUSUM `adaptive_mode` is active, all ROUTINE arrivals (fraction
$f=0.6$) are diverted at fixed cost $c=4.0$ each
(`AdaptivePolicy.should_divert`; critical/urgent still queue, so their costs
cancel out of the comparison). Queued routine hour costs $w=1$.

## Assumptions (numbered, all explicit in `shed_load_gain` docstring)
- **S1.** Constant surge $\lambda_1 = m\lambda_0$ for $H$ hours.
- **S2.** Expected diverted count $N = f\lambda_1 H$.
- **S3.** Service capacity sized to baseline, $\mu = \lambda_0$/hr, so excess
  inflow is $\lambda_0(m-1)$/hr and fluid backlog $B(t)=\lambda_0(m-1)t$.
- **S4.** FIFO fluid wait $B(t)/\mu = (m-1)t$ **lower-bounds** the true
  stochastic expected wait (queue never idles). Uniform arrival epochs give
  $W_{\min} = (m-1)H/2$.
- **S5–S6.** Divert cost $c$ and queue weight $w$ as above.

## Bound
$$\text{avoided} \ge N w W_{\min},\quad
  \text{divert} = Nc,\quad
  \text{net} \ge N\,(wW_{\min} - c).$$
**Positivity (shed leg):** net $> 0 \iff H(m-1) > 2c/w$.
**Composed** (`bound_adaptive_gain_shedding`): net_gain $\ge$ shed_net $-$
overhead, with overhead = Theorem-3a detection+OCO term; positive iff
$N(w(m-1)H/2 - c) > O(T,\delta_{\min},\ldots)$.

## Flash-flood instantiation ($\lambda_0=10$, $m=3$, $H=12$, $c=4$, $w=1$)
$N = 0.6\cdot30\cdot12 = 216$; $W_{\min} = 2\cdot12/2 = 12$ h;
avoided $\ge 216\cdot12 = 2592$; divert $= 216\cdot4 = 864$;
**net $\ge 1728 > 0$** (check: $12\cdot2=24 > 8$ ✓).
Context only: shed Erlangs $= 0.6\cdot30\cdot e^{1.125} \approx 55.4$
($E[S_{\rm rout}] = \exp(1+0.5^2/2) \approx 3.08$ h from `SERVICE_TIME_PARAMS`).
Detection overhead at $h=5$ ($\delta_{\min}=20$, delay $\approx1.6$ h):
$\approx 766$ (expected-cost scale) → composed net $\approx 962 > 0$;
$\approx 5261$ (worst-case scale) → composed net $<0$ (same ~7.4× slope story
as Theorems 3a/3b).

## Tiny surge ($m=1.1$, $H=2$)
$N = 13.2$; $W_{\min} = 0.1$ h; net $\ge 13.2(0.1-4) = -51.5 < 0$
(check: $2\cdot0.1 = 0.2 < 8$ ✓) — theory correctly says don't shed.
Net falls linearly in $c$ (monotonicity test).
