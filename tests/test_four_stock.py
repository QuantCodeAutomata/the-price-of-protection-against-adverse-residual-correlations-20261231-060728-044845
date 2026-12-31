import numpy as np
import pytest

from src import config
from src.four_stock import fitted_optimal_t, four_stock_model, portfolio_from_t_g, signal_mandate
from src.mandate import critical_basis, min_variance
from src.worst_case import bound_U, fitted_variance, worst_case_variance


def test_starting_portfolio_matches_the_paper():
    model, mandate = four_stock_model(), signal_mandate()
    x = min_variance(model, mandate).x
    assert np.allclose(x, [0.83984, 0.13984, 0.27033, -0.25000], atol=5e-6)
    assert fitted_variance(x, model) == pytest.approx(0.966233, abs=1e-6)
    assert worst_case_variance(x, model) == pytest.approx(1.641484, abs=1e-6)
    assert np.allclose(x, portfolio_from_t_g(fitted_optimal_t(1.5), 1.5))


def test_the_bound_is_exact_for_an_even_number_of_equal_weights(rng):
    model = four_stock_model()
    for _ in range(10):
        x = rng.normal(0.25, 0.4, 4)
        assert worst_case_variance(x, model) == pytest.approx(bound_U(x, model), rel=1e-6)


def test_fixing_the_combined_position_removes_the_critical_cone():
    model = four_stock_model()
    mandate = signal_mandate(fitted_optimal_t(config.FOUR_STOCK_GROSS_LIMIT))
    solution = min_variance(model, mandate)
    assert solution.binding
    assert critical_basis(mandate, solution).shape[1] == 0
