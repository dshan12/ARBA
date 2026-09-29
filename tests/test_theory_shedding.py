"""Theorem 3c tests: load-shedding gain bound (additive, referee-checkable).

Positivity: flash-flood numbers (3x, 12 h, divert cost 4.0) give net > 0;
a tiny surge (1.1x, 2 h) gives net < 0 -- the theory correctly predicts
when shedding is / is not worthwhile.  Monotonicity: net gain falls as
divert_cost rises.  Composition: bound_adaptive_gain_shedding equals
shed_net - overhead algebraically.
"""

import numpy as np

from src.theory import bound_adaptive_gain_shedding, shed_load_gain


def test_shed_positive_flash_flood():
    s = shed_load_gain(10.0, 3.0, routine_frac=0.6, divert_cost=4.0,
                       w_rout=1.0, surge_hours=12.0)
    # N = 0.6*30*12 = 216; W_min = 2*12/2 = 12 h.
    assert s["N_diverted_expected"] == 216.0
    assert s["W_min_hours"] == 12.0
    assert s["divert_cost_total"] == 216.0 * 4.0
    assert s["avoided_queue_cost_lower_bound"] == 216.0 * 12.0
    assert s["net_gain_lower_bound"] == 216.0 * (12.0 - 4.0) > 0.0
    # Offered shed load: 0.6*30*E[S_rout], E[S_rout]=exp(1.125)~3.08.
    assert abs(s["offered_load_shed_Erlangs"] - 18.0 * np.exp(1.125)) < 1e-9


def test_shed_negative_tiny_surge():
    s = shed_load_gain(10.0, 1.1, routine_frac=0.6, divert_cost=4.0,
                       w_rout=1.0, surge_hours=2.0)
    # W_min = 0.1*2/2 = 0.1 h << divert cost 4.0 -> net < 0.
    import pytest

    assert s["W_min_hours"] == pytest.approx(0.1)
    assert s["net_gain_lower_bound"] < 0.0


def test_shed_monotone_divert_cost():
    nets = [shed_load_gain(10.0, 3.0, divert_cost=c,
                           surge_hours=12.0)["net_gain_lower_bound"]
            for c in (0.0, 4.0, 8.0, 20.0)]
    assert nets[0] > nets[1] > nets[2] > nets[3]
    # Offered load and avoided cost do not depend on divert_cost.
    base = shed_load_gain(10.0, 3.0, divert_cost=4.0, surge_hours=12.0)
    hi = shed_load_gain(10.0, 3.0, divert_cost=20.0, surge_hours=12.0)
    assert hi["offered_load_shed_Erlangs"] == base["offered_load_shed_Erlangs"]
    assert hi["avoided_queue_cost_lower_bound"] == \
        base["avoided_queue_cost_lower_bound"]
    assert hi["divert_cost_total"] > base["divert_cost_total"]


def test_composition_is_shed_minus_overhead():
    from src.theory import bound_adaptive_gain

    kw = dict(surge_mult=3.0, surge_hours=12.0, routine_frac=0.6,
              divert_cost=4.0, h=5.0, cost="expected")
    comp = bound_adaptive_gain_shedding(48, 20.0, 20, 10.0, **kw)
    shed_net = shed_load_gain(10.0, 3.0)["net_gain_lower_bound"]
    over = bound_adaptive_gain(48, 20.0, 20, 10.0, h=5.0,
                               cost="expected")["overhead"]
    assert comp["shed_net"] == shed_net
    assert comp["overhead"] == over
    assert comp["net_gain"] == shed_net - over
    # Flash flood clears even the detection overhead at expected-cost scale.
    assert comp["net_gain"] > 0.0
    # ... but not the ~7.4x looser worst-case overhead: Documents scale gap.
    comp_worst = bound_adaptive_gain_shedding(48, 20.0, 20, 10.0,
                                              surge_mult=3.0, surge_hours=12.0,
                                              h=5.0, cost="worst")
    assert comp_worst["net_gain"] < comp["net_gain"]
    # Composed gain inherits divert_cost monotonicity.
    lo = bound_adaptive_gain_shedding(48, 20.0, 20, 10.0, surge_mult=3.0,
                                      surge_hours=12.0, divert_cost=0.0,
                                      h=5.0, cost="expected")["net_gain"]
    assert lo > comp["net_gain"]
