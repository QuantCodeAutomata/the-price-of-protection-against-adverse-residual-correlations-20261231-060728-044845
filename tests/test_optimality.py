import numpy as np
import pytest

from src.mandate import full_investment, min_variance
from src.optimality import penalised_solutions, polygon_margin, sdp_condition, verify_condition
from src.policies import bound_reallocation, reallocation
from src.worst_case import bound_U, fitted_variance, worst_case_variance


def test_polygon_margin_sign():
    w = np.full(4, 0.25)
    assert polygon_margin(np.zeros(4), w) > 0
    assert polygon_margin(np.array([0.0, 1.0, 1.0, 1.0]), w) < 0


def test_a_verified_solution_of_the_bound_problem_is_optimal(fitted_model):
    mandate = full_investment(10)
    start = min_variance(fitted_model, mandate)
    limit = 0.8 * worst_case_variance(start.x, fitted_model)
    certificate = verify_condition(
        bound_reallocation(fitted_model, mandate, limit), fitted_model, mandate, limit)
    exact = reallocation(fitted_model, mandate, limit)
    assert certificate.verified
    assert certificate.ties >= 1 and certificate.rho >= 0 and certificate.nu > 0
    assert bound_U(certificate.x, fitted_model) == pytest.approx(limit, rel=1e-7)
    assert fitted_variance(certificate.x, fitted_model) == pytest.approx(
        fitted_variance(exact, fitted_model), rel=1e-6)


def test_penalised_problems_agree_when_the_feasibility_test_passes(instance_model):
    mandate = full_investment(8)
    passed = 0
    for theta in (0.1, 0.5, 0.9):
        x_bound, x_exact = penalised_solutions(instance_model, mandate, theta)

        def value(x, stress):
            return (1 - theta) * fitted_variance(x, instance_model) + theta * stress

        with_bound = value(x_bound, bound_U(x_bound, instance_model))
        exact = value(x_exact, worst_case_variance(x_exact, instance_model))
        assert exact <= with_bound * (1 + 1e-6)
        if sdp_condition(x_bound, instance_model, mandate, theta / (1 - theta), 1e-5):
            passed += 1
            assert exact == pytest.approx(with_bound, rel=1e-5)
    assert 0 < passed < 3
