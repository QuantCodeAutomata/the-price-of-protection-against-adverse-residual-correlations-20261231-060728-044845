import numpy as np
import pytest

from data.generate_synthetic import random_portfolio, tied_portfolio
from src.worst_case import (adverse_matrix, adverse_matrix_from_signs, bound_U,
                            brute_force_discrepancy, closing_polygon, distance_L,
                            extremal_portfolio, fitted_variance, is_admissible,
                            partition_discrepancy, residual_worst_case, sharp_constant, tie_test,
                            weighted_median, worst_case_variance)


def test_weighted_median_balances_the_weights():
    values, weights = np.array([3.0, 1.0, 2.0, 10.0]), np.array([0.2, 0.3, 0.4, 0.1])
    z = weighted_median(values, weights)
    assert weights[values < z].sum() <= 0.5 + 1e-12
    assert weights[values > z].sum() <= 0.5 + 1e-12
    assert weighted_median(np.array([5.0]), np.array([1.0])) == 5.0
    with pytest.raises(ValueError):
        weighted_median(np.array([]), np.array([]))


def test_distance_is_the_minimum_over_the_shift(instance_model, rng):
    x = random_portfolio(8, 1.5, rng)
    L, _ = distance_L(x, instance_model)
    grid = [np.sum(instance_model.w * np.abs(x / instance_model.a - z))
            for z in x / instance_model.a]
    assert L == pytest.approx(min(grid))


def test_worst_case_lies_between_fitted_variance_and_bound(instance_model, rng):
    eta_star, eta_0, _ = sharp_constant(instance_model.w)
    assert 0 < eta_0 <= eta_star <= 1
    for _ in range(10):
        x = random_portfolio(8, 1.5, rng)
        H, K = residual_worst_case(x, instance_model)
        L, _ = distance_L(x, instance_model)
        W = worst_case_variance(x, instance_model)
        assert fitted_variance(x, instance_model) <= W * (1 + 1e-6)
        assert W <= bound_U(x, instance_model) * (1 + 1e-6)
        assert eta_star * L**2 <= H * (1 + 1e-6)
        assert is_admissible(K, instance_model.w, 1e-6)
        dx = instance_model.d * x
        assert dx @ K @ dx == pytest.approx(H, rel=1e-6)


@pytest.mark.parametrize("size", [1, 2, 7, 12, 19])
def test_partition_discrepancy_matches_enumeration(size, rng):
    weights = rng.uniform(0.1, 1.0, size)
    assert partition_discrepancy(weights) == pytest.approx(
        brute_force_discrepancy(weights), abs=1e-12)


def test_equal_weights_with_even_number_of_assets_give_a_sharp_constant_of_one():
    eta_star, eta_0, delta = sharp_constant(np.full(20, 0.05))
    assert delta == pytest.approx(0.05)
    assert eta_star == pytest.approx(1.0)
    assert eta_0 == pytest.approx(1 - (1 / 19) ** 2)


def test_the_sharp_constant_is_attained(instance_model):
    x, ratio = extremal_portfolio(instance_model)
    assert x.sum() == pytest.approx(1.0)
    assert ratio == pytest.approx(sharp_constant(instance_model.w)[0], rel=1e-5)


def test_equality_condition_predicts_attainment(instance_model, rng):
    outcomes = set()
    for _ in range(25):
        x = tied_portfolio(instance_model.a, rng, 3.0)
        equal = tie_test(x, instance_model).equal
        gap = 1 - worst_case_variance(x, instance_model) / bound_U(x, instance_model)
        outcomes.add(equal)
        if equal:
            assert gap < 1e-6
            K = adverse_matrix(x, instance_model)
            assert is_admissible(K, instance_model.w)
            assert np.linalg.matrix_rank(K, tol=1e-8) <= 3
            dx = instance_model.d * x
            assert dx @ K @ dx == pytest.approx(distance_L(x, instance_model)[0] ** 2)
        else:
            assert gap > 1e-8
    assert outcomes == {True, False}


def test_closing_polygon_sums_to_zero(rng):
    for _ in range(20):
        lengths = rng.uniform(0.1, 1.0, 6)
        lengths[0] = min(lengths[0], lengths[1:].sum())
        angles = closing_polygon(lengths)
        assert abs(np.sum(lengths * np.exp(1j * angles))) < 1e-12
    with pytest.raises(ValueError):
        closing_polygon(np.array([3.0, 1.0, 1.0]))


def test_matrix_from_sign_coefficients_is_admissible():
    w = np.full(6, 1 / 6)
    s = np.array([1.0, 1.0, -1.0, -1.0, 0.4, -0.4])
    assert is_admissible(adverse_matrix_from_signs(s, w), w)


def test_zero_portfolio_is_rejected(instance_model):
    with pytest.raises(ValueError):
        residual_worst_case(np.zeros(8), instance_model)
