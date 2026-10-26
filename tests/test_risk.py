"""Tests for the empirical CVaR helpers."""

import pytest

from src.risk import empirical_cvar, lower_tail_cvar


def test_cvar_averages_the_worst_half():
    assert empirical_cvar([1, 2, 3, 4], level=0.5) == pytest.approx(3.5)


def test_cvar_with_one_observation_in_the_tail_is_the_maximum():
    assert empirical_cvar([1, 2, 3, 4, 5], level=0.8) == pytest.approx(5.0)


def test_cvar_ignores_input_order():
    assert empirical_cvar([4, 1, 3, 2], level=0.5) == empirical_cvar(
        [1, 2, 3, 4], level=0.5
    )


def test_cvar_weights_the_boundary_observation_fractionally():
    # Four values at level 0.4 leave a tail mass of 2.4: the top two values
    # plus 40% of the third.
    assert empirical_cvar([1, 2, 3, 4], level=0.4) == pytest.approx(
        (4 + 3 + 0.4 * 2) / 2.4
    )


def test_cvar_of_a_constant_is_that_constant():
    assert empirical_cvar([7.0] * 10, level=0.9) == pytest.approx(7.0)


def test_cvar_is_never_below_the_mean():
    values = [1, 2, 3, 4, 100]
    assert empirical_cvar(values, level=0.8) >= sum(values) / len(values)


def test_lower_tail_cvar_takes_the_smallest_values():
    assert lower_tail_cvar([1, 2, 3, 4], level=0.5) == pytest.approx(1.5)


def test_lower_tail_cvar_matches_the_maximum_in_a_thin_tail():
    assert lower_tail_cvar([1, 2, 3, 4, 5], level=0.8) == pytest.approx(1.0)


def test_lower_tail_is_never_above_the_mean():
    values = [1, 2, 3, 4, 100]
    assert lower_tail_cvar(values, level=0.8) <= sum(values) / len(values)


@pytest.mark.parametrize("level", [0.0, 1.0, -0.1, 1.5])
def test_level_must_be_strictly_between_zero_and_one(level):
    with pytest.raises(ValueError):
        empirical_cvar([1.0, 2.0], level=level)


def test_empty_input_rejected():
    with pytest.raises(ValueError):
        empirical_cvar([])


def test_nan_rejected():
    with pytest.raises(ValueError):
        empirical_cvar([1.0, float("nan")])
