import numpy as np
import pytest

from data.generate_synthetic import random_instance
from src.model import (covariance_model, fit_single_index, identity_closest_correlation,
                       is_strictly_balanced, model_from_covariance, shrinkage_intensity)


def one_factor_returns(seed: int = 1, n: int = 20, T: int = 120) -> np.ndarray:
    rng = np.random.default_rng(seed)
    market = rng.normal(0.0, 0.01, (T, 1))
    return market * rng.uniform(0.5, 1.5, n) + rng.normal(0.0, 0.01, (T, n))


def test_target_correlation_for_equal_weights_has_off_diagonal_minus_one_nineteenth():
    P = identity_closest_correlation(np.full(20, 1 / np.sqrt(20)))
    assert np.allclose(P[~np.eye(20, dtype=bool)], -1 / 19)
    assert np.allclose(np.diag(P), 1.0)


def test_reference_model_satisfies_the_index_identity():
    a = np.full(20, 0.05)
    fit = fit_single_index(one_factor_returns(), a)
    model = covariance_model(fit, 1.0)
    assert a @ fit.b == pytest.approx(1.0, abs=1e-12)
    assert np.allclose(model.V @ a, model.sigma_index * model.c, atol=1e-14)
    assert np.linalg.eigvalsh(model.V).min() > 0


def test_sample_model_equals_the_sample_covariance():
    returns = one_factor_returns(2)
    fit = fit_single_index(returns, np.full(20, 0.05))
    assert np.allclose(covariance_model(fit, 0.0).V, np.cov(returns, rowvar=False))


def test_all_shrinkage_models_share_exposures_and_residual_volatilities():
    fit = fit_single_index(one_factor_returns(3), np.full(20, 0.05))
    intensity = shrinkage_intensity(fit)
    assert 0.0 <= intensity <= 1.0
    models = [covariance_model(fit, s) for s in (0.0, intensity, 1.0)]
    for model in models[1:]:
        assert np.array_equal(model.c, models[0].c)
        assert np.array_equal(model.d, models[0].d)
        assert np.allclose(np.diag(model.V), np.diag(models[0].V))


def test_decomposition_of_a_covariance_matrix():
    instance = random_instance(6, np.random.default_rng(0))
    model = model_from_covariance(instance.Sigma, instance.a)
    assert np.allclose(model.c**2 + model.d**2, np.diag(instance.Sigma))
    assert instance.a @ model.beta == pytest.approx(1.0)
    assert is_strictly_balanced(model.w)


def test_invalid_returns_are_rejected():
    with pytest.raises(ValueError):
        fit_single_index(np.ones((2, 3)), np.full(3, 1 / 3))
    returns = one_factor_returns()
    returns[0, 0] = np.nan
    with pytest.raises(ValueError):
        fit_single_index(returns, np.full(20, 0.05))
    with pytest.raises(ValueError):
        covariance_model(fit_single_index(one_factor_returns(), np.full(20, 0.05)), 1.5)
