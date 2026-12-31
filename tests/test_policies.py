import cvxpy as cp
import numpy as np
import pytest

from src.mandate import critical_basis, full_investment, gross_path, min_variance
from src.policies import (bound_reallocation, gross_tightening, local_coefficients,
                          minimum_of_bound, move_to_index, price, reallocation,
                          smallest_stress_on_path, smallest_worst_case)
from src.solver import solve
from src.worst_case import (bound_U, fitted_variance, residual_worst_case, sharp_constant,
                            worst_case_variance)


@pytest.fixture(scope="module")
def decision(fitted_model):
    mandate = full_investment(10)
    solution = min_variance(fitted_model, mandate)
    path = gross_path(fitted_model, mandate)
    W0 = worst_case_variance(solution.x, fitted_model)
    return fitted_model, mandate, solution, path, W0


def test_minimum_variance_portfolio_is_feasible_and_optimal(decision, rng):
    model, mandate, solution, _, _ = decision
    assert mandate.contains(solution.x)
    best = fitted_variance(solution.x, model)
    for _ in range(200):
        y = solution.x + 0.01 * rng.standard_normal(10)
        y += (1 - y.sum()) / 10
        if mandate.contains(y):
            assert fitted_variance(y, model) >= best - 1e-15


def test_path_breakpoints_solve_the_tightened_problem(decision):
    model, mandate, _, path, _ = decision
    assert len(path) > 1
    for point in path[1:]:
        direct = min_variance(model, mandate.with_gross(point.gross))
        assert fitted_variance(point.x, model) == pytest.approx(
            fitted_variance(direct.x, model), rel=1e-7)


def test_reallocation_is_never_dearer_than_the_alternatives(decision):
    model, mandate, solution, path, W0 = decision
    limit = 0.9 * W0
    x = reallocation(model, mandate, limit)
    assert x is not None and mandate.contains(x, 1e-6)
    assert worst_case_variance(x, model) <= limit * (1 + 1e-6)
    cost = price(x, solution.x, model)
    assert cost >= 0
    tightened = gross_tightening(model, path, limit)
    moved = move_to_index(model, solution.x, limit)
    for alternative in (tightened, moved):
        if alternative is not None:
            assert price(alternative[0], solution.x, model) >= cost - 1e-6


def test_move_towards_the_index_follows_the_closed_form(decision):
    model, _, solution, _, W0 = decision
    result = move_to_index(model, solution.x, 0.9 * W0)
    assert result is not None
    x, t = result
    assert 0 < t <= 1
    assert worst_case_variance(x, model) == pytest.approx(0.9 * W0, rel=1e-7)
    expected = ((1 - t) * model.c @ solution.x + t * model.sigma_index) ** 2 \
        + (1 - t) ** 2 * residual_worst_case(solution.x, model)[0]
    assert expected == pytest.approx(0.9 * W0, rel=1e-6)
    assert move_to_index(model, solution.x, 1e-3 * W0) is None


def test_unreachable_limits_are_reported_as_infeasible(decision):
    model, mandate, _, path, W0 = decision
    _, smallest = smallest_worst_case(model, mandate, W0)
    assert reallocation(model, mandate, 0.5 * smallest) is None
    assert gross_tightening(model, path, 0.5 * smallest) is None
    assert smallest_stress_on_path(model, path)[2] >= smallest * (1 - 1e-6)


def test_bounds_bracket_the_smallest_worst_case(decision):
    model, mandate, _, _, W0 = decision
    _, smallest = smallest_worst_case(model, mandate, W0)
    eta_0 = sharp_constant(model.w)[1]
    upper = minimum_of_bound(model, mandate, 1.0, W0)
    lower = minimum_of_bound(model, mandate, eta_0, W0)
    assert lower * (1 - 1e-6) <= smallest <= upper * (1 + 1e-6)


def test_bound_reallocation_meets_the_limit_on_the_bound(decision):
    model, mandate, _, _, W0 = decision
    limit = 0.9 * W0
    x = bound_reallocation(model, mandate, limit)
    assert bound_U(x, model) <= limit * (1 + 1e-6)
    assert fitted_variance(x, model) >= fitted_variance(
        reallocation(model, mandate, limit), model) * (1 - 1e-6)


def test_slope_along_gross_tightening_matches_a_difference(decision):
    model, mandate, solution, path, W0 = decision
    local = local_coefficients(model, mandate, solution, path)
    step = 1e-5
    moved = solution.x + step * local.u_G
    difference = (W0 - worst_case_variance(moved, model)) / step
    assert local.chi == pytest.approx(difference, rel=1e-2)
    basis = critical_basis(mandate, solution)
    assert np.allclose(mandate.E @ basis, 0)


def test_leading_term_of_the_reallocation_price(decision):
    model, mandate, solution, path, W0 = decision
    local = local_coefficients(model, mandate, solution, path)
    delta = 1e-3 * W0
    x = reallocation(model, mandate, W0 - delta)
    excess = fitted_variance(x, model) - fitted_variance(solution.x, model)
    predicted = delta**2 / local.M + (local.mu * delta / local.chi if local.mu else 0) * 0
    assert excess == pytest.approx(predicted, rel=0.05)


def test_an_empty_mandate_is_reported(fitted_model):
    with pytest.raises(ValueError):
        min_variance(fitted_model, full_investment(10, 0.5))


def test_solver_reports_infeasibility():
    x = cp.Variable()
    assert solve(cp.Problem(cp.Minimize(x), [x >= 1, x <= 0])) is False
