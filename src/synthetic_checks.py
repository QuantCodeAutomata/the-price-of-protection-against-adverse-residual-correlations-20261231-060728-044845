"""Numerical checks of Proposition 1 and Theorems 1 and 2 on synthetic covariance matrices."""

from typing import NamedTuple

import numpy as np

from data.generate_synthetic import random_instance, random_portfolio, tied_portfolio
from src import config
from src.mandate import full_investment
from src.model import StockModel, model_from_covariance
from src.optimality import penalised_solutions, sdp_condition
from src.worst_case import (adverse_matrix, bound_U, brute_force_discrepancy,
                            certified_upper_bound, distance_L, extremal_portfolio,
                            fitted_variance, is_admissible, residual_worst_case, sharp_constant,
                            tie_test, unrestricted_maximum_attainable, worst_case_variance)


class PortfolioCheck(NamedTuple):
    """Exact and bounding variances of one portfolio."""

    B: float
    W: float
    U: float
    H: float
    L: float
    condition: bool


def sparse_portfolio(n: int, rng: np.random.Generator) -> np.ndarray:
    """A fully invested long-short portfolio with at least one zero position."""
    size = int(rng.integers(2, n))
    support = rng.choice(n, size=size, replace=False)
    values = rng.uniform(0.2, 1.0, size) * rng.choice([-1.0, 1.0], size=size, p=[0.4, 0.6])
    if abs(values.sum()) < 0.3:
        values = np.abs(values)
    x = np.zeros(n)
    x[support] = values / values.sum()
    return x


def evaluate(x: np.ndarray, model: StockModel) -> PortfolioCheck:
    """B, W, U, H, L and the condition of Proposition 1 at x."""
    H = residual_worst_case(x, model)[0]
    return PortfolioCheck(
        B=fitted_variance(x, model),
        W=float(model.c @ x) ** 2 + H,
        U=bound_U(x, model),
        H=H,
        L=distance_L(x, model)[0],
        condition=tie_test(x, model).equal,
    )


def inequality_violations(check: PortfolioCheck, eta_star: float) -> dict[str, float]:
    """Relative excess of the left over the right side of each inequality (<= 0 if it holds)."""
    scale = check.U
    return {
        "B_le_W": (check.B - check.W) / scale,
        "W_le_U": (check.W - check.U) / scale,
        "eta_L2_le_H": (eta_star * check.L**2 - check.H) / scale,
        "H_le_L2": (check.H - check.L**2) / scale,
    }


def check_adverse_matrix(x: np.ndarray, model: StockModel) -> tuple[bool, int, float]:
    """Admissibility, rank and attainment error of K* = ss' + Phi at a portfolio with W = U."""
    K = adverse_matrix(x, model)
    u = model.d * x
    L = distance_L(x, model)[0]
    rank = int(np.linalg.matrix_rank(K, tol=1e-9))
    return is_admissible(K, model.w), rank, float(abs(u @ K @ u - L**2) / bound_U(x, model))


def check_unrestricted(x: np.ndarray, model: StockModel) -> tuple[bool, bool]:
    """Condition (11) and whether H(x) numerically equals (sum d_i |x_i|)^2."""
    maximum = float(np.abs(model.d * x).sum()) ** 2
    H = residual_worst_case(x, model)[0]
    return (unrestricted_maximum_attainable(x, model.w),
            bool(maximum - H <= config.INEQUALITY_TOL * maximum))


def check_theorem2(model: StockModel, theta: float) -> tuple[bool, float]:
    """Outcome of test (27) and the relative value gap between the U and W problems.

    Returns:
        Whether (27) is feasible at the solution of the bound problem, and
        [value with U - exact optimal value] / exact optimal value.
    """
    mandate = full_investment(model.a.size, config.SYNTHETIC_GROSS_LIMIT)
    x_bound, x_exact = penalised_solutions(model, mandate, theta)
    with_bound = (1 - theta) * fitted_variance(x_bound, model) + theta * bound_U(x_bound, model)
    exact = ((1 - theta) * fitted_variance(x_exact, model)
             + theta * worst_case_variance(x_exact, model))
    passed = sdp_condition(x_bound, model, mandate, theta / (1 - theta), config.SYNTHETIC_KKT_TOL)
    return passed, (with_bound - exact) / exact


def check_instance(n: int, rng: np.random.Generator, portfolios: int) -> dict:
    """All checks on one synthetic instance with n assets."""
    instance = random_instance(n, rng)
    model = model_from_covariance(instance.Sigma, instance.a)
    eta_star, eta_0, delta = sharp_constant(model.w)
    others = np.delete(model.w, int(np.argmax(model.w)))
    delta_error = abs(delta - brute_force_discrepancy(others)) if n <= 16 else np.nan

    draws = [random_portfolio(n, config.SYNTHETIC_GROSS_LIMIT, rng) for _ in range(portfolios)]
    draws += [tied_portfolio(model.a, rng, config.SYNTHETIC_GROSS_LIMIT)
              for _ in range(portfolios)]
    worst = {name: -np.inf for name in ("B_le_W", "W_le_U", "eta_L2_le_H", "H_le_L2")}
    ratios, unequal_gaps, equal_gaps, adverse, uncertified = [], [], [], [], 0
    for x in draws:
        check = evaluate(x, model)
        for name, value in inequality_violations(check, eta_star).items():
            worst[name] = max(worst[name], value)
        if check.L > 1e-9:
            ratios.append(check.H / check.L**2)
        gap = (check.L**2 - check.H) / check.U
        if check.condition:
            equal_gaps.append(gap)
            admissible, rank, error = check_adverse_matrix(x, model)
            adverse.append((admissible, rank, error))
            uncertified += not (admissible and error <= config.ATTAINMENT_TOL)
        else:
            unequal_gaps.append(gap)
            strict_gap = check.L**2 - certified_upper_bound(x, model)
            uncertified += not strict_gap > config.STRICT_GAP_TOL * check.L**2

    unrestricted = [check_unrestricted(sparse_portfolio(n, rng), model)
                    for _ in range(portfolios)]
    _, extremal_ratio = extremal_portfolio(model)
    theorem2 = [check_theorem2(model, theta) for theta in config.SYNTHETIC_THETAS]
    return {
        "n": n,
        "eta_star": eta_star,
        "eta_0": eta_0,
        "delta_error": delta_error,
        "min_ratio_sampled": min(ratios),
        "extremal_ratio": extremal_ratio,
        "portfolios": len(draws),
        **{f"max_excess_{name}": value for name, value in worst.items()},
        "condition_holds": len(equal_gaps),
        "condition_disagreements": uncertified,
        "max_gap_condition_holds": max(equal_gaps, default=0.0),
        "min_gap_condition_fails": min(unequal_gaps, default=np.nan),
        "adverse_admissible": sum(ok for ok, _, _ in adverse),
        "adverse_max_rank": max((rank for _, rank, _ in adverse), default=0),
        "adverse_max_attainment_error": max((err for _, _, err in adverse), default=0.0),
        "unrestricted_holds": sum(cond for cond, _ in unrestricted),
        "unrestricted_disagreements": sum(cond != hit for cond, hit in unrestricted),
        "theorem2_passed": sum(passed for passed, _ in theorem2),
        "theorem2_failed": sum(not passed for passed, _ in theorem2),
        "theorem2_max_gap_passed": max((abs(g) for ok, g in theorem2 if ok), default=0.0),
        "theorem2_max_gap_failed": max((g for ok, g in theorem2 if not ok), default=0.0),
    }
