import numpy as np
import pytest

from src.realised import (annualised_volatility, change_interval, circular_block_indices,
                          realised_variance, variance_change)


def test_realised_variance_uses_divisor_one_less_than_the_window(rng):
    returns = rng.normal(0, 0.01, (22, 3))
    weights = np.array([0.5, 0.7, -0.2])
    portfolio = returns @ weights
    expected = ((portfolio - portfolio.mean()) ** 2).sum() / 21
    assert realised_variance(weights, returns) == pytest.approx(expected)
    with pytest.raises(ValueError):
        realised_variance(weights, returns[:1])


def test_annualisation_and_change():
    assert annualised_volatility(np.array([1e-4, 3e-4])) == pytest.approx(100 * np.sqrt(0.0504))
    assert variance_change(np.array([1.0, 1.0]), np.array([2.0, 2.0])) == pytest.approx(-50.0)


def test_blocks_are_consecutive_and_wrap():
    index = circular_block_indices(50, 24, 200)
    assert index.shape == (200, 50)
    assert index.min() >= 0 and index.max() < 50
    assert np.all((np.diff(index[:, :24], axis=1) % 50) == 1)


def test_interval_of_a_constant_ratio_is_degenerate(rng):
    before = rng.uniform(1, 2, 100)
    low, high = change_interval(0.8 * before, before, draws=500)
    assert low == pytest.approx(-20.0) and high == pytest.approx(-20.0)
