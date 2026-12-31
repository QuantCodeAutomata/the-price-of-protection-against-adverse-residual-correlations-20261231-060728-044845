"""The synthetic validation of Proposition 1 and Theorems 1 and 2."""

import numpy as np
import pytest

from data.generate_synthetic import random_instance
from src import config
from src.synthetic_checks import check_instance, check_theorem2


@pytest.fixture(scope="module")
def summary() -> dict:
    return check_instance(6, np.random.default_rng(5), 10)


def test_inequalities_and_sharp_constant_hold(summary):
    for name in ("B_le_W", "W_le_U", "eta_L2_le_H", "H_le_L2"):
        assert summary[f"max_excess_{name}"] <= config.INEQUALITY_TOL
    assert summary["eta_0"] <= summary["eta_star"] <= 1.0
    assert summary["min_ratio_sampled"] >= summary["eta_star"] - config.INEQUALITY_TOL
    assert summary["extremal_ratio"] == pytest.approx(summary["eta_star"], abs=1e-6)


def test_adverse_matrices_are_admissible_and_of_low_rank(summary):
    assert summary["condition_holds"] > 0
    assert summary["adverse_admissible"] == summary["condition_holds"]
    assert summary["adverse_max_rank"] <= 3
    assert summary["adverse_max_attainment_error"] < 1e-9


def test_the_condition_separates_equality_from_strict_inequality(summary):
    assert summary["condition_disagreements"] == 0


def test_passing_the_feasibility_test_means_equal_values(instance_model):
    for theta in config.SYNTHETIC_THETAS:
        passed, gap = check_theorem2(instance_model, theta)
        assert gap >= -config.INEQUALITY_TOL
        if passed:
            assert abs(gap) < 1e-5


def test_generated_instances_are_strictly_balanced():
    instance = random_instance(5, np.random.default_rng(1))
    assert instance.a.sum() == pytest.approx(1.0)
    assert np.linalg.eigvalsh(instance.Sigma).min() > 0
