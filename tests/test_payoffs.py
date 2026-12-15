"""Payoffs against hand-computed values."""

import numpy as np
import pytest

from bermudan.payoffs import basket_put, max_call, put


def test_max_call_hand_values():
    s = np.array([[90.0, 120.0, 100.0], [80.0, 95.0, 99.0], [100.0, 100.0, 100.0]])
    np.testing.assert_array_equal(max_call(s, 100.0), [20.0, 0.0, 0.0])


def test_basket_put_hand_values():
    s = np.array([[90.0, 120.0, 60.0], [100.0, 110.0, 120.0]])  # means 90 and 110
    np.testing.assert_array_equal(basket_put(s, 100.0), [10.0, 0.0])


def test_put_hand_values_and_single_asset_requirement():
    np.testing.assert_array_equal(put(np.array([[36.0], [44.0]]), 40.0), [4.0, 0.0])
    with pytest.raises(ValueError):
        put(np.array([[36.0, 44.0]]), 40.0)


@pytest.mark.parametrize("payoff", [max_call, basket_put])
def test_reduces_last_axis_only(payoff):
    s = np.random.default_rng(0).uniform(50.0, 150.0, size=(4, 5, 3))
    out = payoff(s, 100.0)
    assert out.shape == (4, 5)
    assert np.all(out >= 0.0)
    np.testing.assert_array_equal(out[2, 3], payoff(s[2, 3], 100.0))


def test_put_shape():
    assert put(np.full((4, 5, 1), 30.0), 40.0).shape == (4, 5)
