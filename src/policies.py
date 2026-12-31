"""The three ways of meeting a stress limit and their prices (Sections 3, 4 and 6)."""

from typing import NamedTuple

import cvxpy as cp
import numpy as np
from scipy.optimize import linprog

from src import config
from src.mandate import Mandate, PathPoint, QPSolution, critical_basis
from src.model import StockModel
from src.solver import RETRY_SETTINGS, solve
from src.worst_case import (fitted_variance, residual_constraint, residual_worst_case,
                            worst_case_variance)


class LocalCoefficients(NamedTuple):
    """Local quantities at the minimum-variance portfolio (Section 4).

    Attributes:
        M: squared norm of the projected gradient of W on the critical face.
        mu: shadow price of the gross limit (zero when slack).
        chi: reduction of W per unit reduction of gross exposure.
        u_G: gross-tightening direction per unit reduction of gross.
        u_R: reallocation direction per unit reduction of W.
    """

    M: float
    mu: float
    chi: float
    u_G: np.ndarray
    u_R: np.ndarray
    psi: np.ndarray


def price(x: np.ndarray, x0: np.ndarray, model: StockModel) -> float:
    """pi = 100 [B(x) / B(x0) - 1], in per cent."""
    return 100.0 * (fitted_variance(x, model) / fitted_variance(x0, model) - 1.0)


def _scaled(model: StockModel, level: float) -> StockModel:
    """Model in units of sqrt(level), so that the stress limit becomes one."""
    root = float(np.sqrt(level))
    return model._replace(c=model.c / root, d=model.d / root)


def meets_limit(x: np.ndarray, model: StockModel, stress_limit: float) -> bool:
    """Whether W(x) <= limit up to the relative tolerance."""
    return worst_case_variance(x, model) <= stress_limit * (1.0 + config.STRESS_REL_TOL)


def _check_limit(x: np.ndarray, model: StockModel, stress_limit: float) -> None:
    excess = worst_case_variance(x, model) / stress_limit - 1.0
    if excess > 10 * config.STRESS_REL_TOL:
        raise ValueError(f"solution misses the stress limit by {excess:.2e} (relative)")


def reallocation(
    model: StockModel, mandate: Mandate, stress_limit: float
) -> np.ndarray | None:
    """argmin B over the mandate subject to W(x) <= limit (eq. 28); None if infeasible.

    Infeasibility is decided by the smallest W over the mandate, because the solver
    does not reliably certify it for the problem with the quadratic objective.
    """
    if smallest_worst_case(model, mandate, stress_limit)[1] > stress_limit * (
            1.0 + config.STRESS_REL_TOL):
        return None
    n = model.a.size
    scale = float(np.mean(np.diag(model.V)))
    unit = _scaled(model, stress_limit)
    x, y = cp.Variable(n), cp.Variable(n)
    constraints = [
        mandate.E @ x == mandate.e,
        cp.norm1(x) <= mandate.gross_limit,
        cp.square(unit.c @ x) + cp.sum(y) <= 1.0,
        residual_constraint(x, y, unit),
    ]
    problem = cp.Problem(cp.Minimize(cp.quad_form(x, cp.psd_wrap(model.V / scale))), constraints)
    # The limit binds at the optimum, so the distance of W from it measures the
    # accuracy of a solution; other solver settings are tried until it is small.
    best, best_gap = None, np.inf
    for settings in RETRY_SETTINGS:
        if not solve(problem, **settings):
            raise ValueError("a feasible reallocation problem was reported infeasible")
        gap = abs(worst_case_variance(x.value, model) / stress_limit - 1.0)
        if gap < best_gap:
            best, best_gap = x.value, gap
        if best_gap <= config.STRESS_REL_TOL:
            break
    _check_limit(best, model, stress_limit)
    return best


def _segment_crossing(start: np.ndarray, end: np.ndarray, unit: StockModel) -> float | None:
    """Smallest t in [0, 1] with W((1-t) start + t end) <= 1, or None.

    W is convex along the segment, so Newton steps built on the subgradient
    2 (c c' + D K* D) x approach the first crossing from the left and prove that
    there is none once a tangent stays above the limit on [t, 1].
    """
    direction = end - start
    t = 0.0
    for _ in range(100):
        x = start + t * direction
        H, K = residual_worst_case(x, unit)
        excess = float(unit.c @ x) ** 2 + H - 1.0
        if excess <= 0.1 * config.STRESS_REL_TOL:
            return t
        subgradient = 2.0 * (unit.c * float(unit.c @ x) + unit.d * (K @ (unit.d * x)))
        slope = float(subgradient @ direction)
        if slope >= 0.0 or t - excess / slope > 1.0:
            return None
        t -= excess / slope
    raise ValueError("no convergence to the crossing of the stress limit")


def gross_tightening(
    model: StockModel, path: list[PathPoint], stress_limit: float
) -> tuple[np.ndarray, float] | None:
    """First portfolio on the gross-tightening path that meets the stress limit.

    The exact constraint is imposed on each affine segment in turn, so neither a
    grid nor monotonicity of the stress is needed (Section 3.4).

    Returns:
        The portfolio and its gross limit, or None if no point of the path meets it.
    """
    unit = _scaled(model, stress_limit)
    for upper, lower in zip(path[:-1], path[1:]):
        t = _segment_crossing(upper.x, lower.x, unit)
        if t is not None:
            x = upper.x + t * (lower.x - upper.x)
            _check_limit(x, model, stress_limit)
            return x, upper.gross + t * (lower.gross - upper.gross)
    return None


def smallest_worst_case(
    model: StockModel, mandate: Mandate, level: float
) -> tuple[np.ndarray, float]:
    """The portfolio of the mandate with the smallest exact worst-case variance."""
    unit = _scaled(model, level)
    x, y = cp.Variable(model.a.size), cp.Variable(model.a.size)
    constraints = [mandate.E @ x == mandate.e, cp.norm1(x) <= mandate.gross_limit,
                   residual_constraint(x, y, unit)]
    problem = cp.Problem(cp.Minimize(cp.square(unit.c @ x) + cp.sum(y)), constraints)
    if not solve(problem):
        raise ValueError("the mandate is empty")
    return x.value, worst_case_variance(x.value, model)


def smallest_stress_on_path(
    model: StockModel, path: list[PathPoint]
) -> tuple[np.ndarray, float, float]:
    """Portfolio, gross limit and W where the gross-tightening path has its lowest stress."""
    level = worst_case_variance(path[0].x, model)
    unit = _scaled(model, level)
    best = (path[0].x, path[0].gross, level)
    for upper, lower in zip(path[:-1], path[1:]):
        t, y = cp.Variable(), cp.Variable(model.a.size)
        x = upper.x + t * (lower.x - upper.x)
        problem = cp.Problem(cp.Minimize(cp.square(unit.c @ x) + cp.sum(y)),
                             [t >= 0, t <= 1, residual_constraint(x, y, unit)])
        solve(problem)
        share = float(np.clip(t.value, 0.0, 1.0))
        candidate = upper.x + share * (lower.x - upper.x)
        value = worst_case_variance(candidate, model)
        if value < best[2]:
            best = (candidate, upper.gross + share * (lower.gross - upper.gross), value)
    return best


def move_to_index(
    model: StockModel, x0: np.ndarray, stress_limit: float, H0: float | None = None
) -> tuple[np.ndarray, float] | None:
    """First point of x_t = (1-t) x0 + t a that meets the limit (eq. 15).

    W(x_t) = [(1-t) c'x0 + t sigma_I]^2 + (1-t)^2 H(x0).

    Returns:
        The portfolio and t, or None if the limit cannot be met on [0, 1].
    """
    if H0 is None:
        H0 = residual_worst_case(x0, model)[0]
    exposure = float(model.c @ x0)
    if exposure**2 + H0 <= stress_limit:
        return x0, 0.0
    slope = model.sigma_index - exposure
    quadratic = slope**2 + H0
    linear = 2.0 * exposure * slope - 2.0 * H0
    constant = exposure**2 + H0 - stress_limit
    discriminant = linear**2 - 4.0 * quadratic * constant
    if discriminant < 0:
        return None
    t = 2.0 * constant / (-linear + np.sqrt(discriminant)) if linear < 0 else -1.0
    if not 0.0 <= t <= 1.0:
        return None
    return (1.0 - t) * x0 + t * model.a, float(t)


def local_coefficients(
    model: StockModel, mandate: Mandate, solution: QPSolution, path: list[PathPoint]
) -> LocalCoefficients:
    """M, mu and chi of Section 4 at the minimum-variance portfolio (eq. 34)."""
    x0 = solution.x
    _, K = residual_worst_case(x0, model)
    psi = 2.0 * model.c * float(model.c @ x0) + 2.0 * model.d * (K @ (model.d * x0))
    Q = critical_basis(mandate, solution)
    projected = Q.T @ psi
    step = Q @ np.linalg.solve(Q.T @ model.V @ Q, projected)
    M = float(psi @ step)
    u_R = -step / M if M > 0 else np.full_like(psi, np.nan)
    if len(path) < 2:
        raise ValueError("the gross-tightening path is empty")
    u_G = (path[1].x - path[0].x) / (path[0].gross - path[1].gross)
    mu = solution.gross_multiplier if solution.binding else 0.0
    return LocalCoefficients(M, float(mu), float(-psi @ u_G), u_G, u_R, psi)


def largest_stress_multiplier(
    model: StockModel, mandate: Mandate, x0: np.ndarray, psi: np.ndarray
) -> float:
    """Largest nu >= 0 with 0 in grad B(x0) + nu psi + N_X(x0) (Proposition 3).

    Solved as a linear programme for a portfolio without zero positions, where the
    normal cone is E' lam + tau sgn(x0), tau >= 0.

    Args:
        psi: gradient of W at x0.
    """
    if np.abs(x0).min() <= config.ZERO_WEIGHT_TOL:
        raise ValueError("a zero position: the normal cone is not covered")
    m = mandate.e.size
    binding = np.abs(x0).sum() >= mandate.gross_limit - config.ZERO_WEIGHT_TOL
    A = np.column_stack([mandate.E.T, psi, np.sign(x0)])
    bounds = [(None, None)] * m + [(0.0, None), (0.0, None if binding else 0.0)]
    objective = np.zeros(m + 2)
    objective[m] = -1.0
    result = linprog(objective, A_eq=A, b_eq=-2.0 * model.V @ x0, bounds=bounds,
                     method="highs")
    if not result.success:
        raise ValueError(f"multiplier programme failed: {result.message}")
    return float(result.x[m])


def _bound_variables(
    model: StockModel, mandate: Mandate
) -> tuple[cp.Variable, cp.Variable, list[cp.Constraint]]:
    """Variables x, v with v_i >= |d_i (x_i - z a_i)|, so that L(x) = min 1'v."""
    n = model.a.size
    x, z, v = cp.Variable(n), cp.Variable(), cp.Variable(n)
    difference = cp.multiply(model.d, x - z * model.a)
    constraints = [mandate.E @ x == mandate.e, cp.norm1(x) <= mandate.gross_limit,
                   v >= difference, v >= -difference]
    return x, v, constraints


def minimum_of_bound(model: StockModel, mandate: Mandate, eta: float, level: float) -> float:
    """min over the mandate of (c'x)^2 + eta L(x)^2, a second-order cone problem.

    eta = 1 gives min U and eta = eta_0 gives min J (eq. 23). ``level`` is a
    variance of the size of the answer and only scales the problem.
    """
    unit = _scaled(model, level)
    x, v, constraints = _bound_variables(unit, mandate)
    norm = cp.norm(cp.hstack([unit.c @ x, np.sqrt(eta) * cp.sum(v)]), 2)
    problem = cp.Problem(cp.Minimize(norm), constraints)
    if not solve(problem):
        raise ValueError("the mandate is empty")
    return float(problem.value) ** 2 * level


def bound_reallocation(
    model: StockModel, mandate: Mandate, stress_limit: float
) -> np.ndarray | None:
    """argmin B over the mandate subject to U(x) <= limit (second-order cone)."""
    scale = float(np.mean(np.diag(model.V)))
    unit = _scaled(model, stress_limit)
    x, v, constraints = _bound_variables(unit, mandate)
    constraints.append(cp.norm(cp.hstack([unit.c @ x, cp.sum(v)]), 2) <= 1.0)
    problem = cp.Problem(cp.Minimize(cp.quad_form(x, cp.psd_wrap(model.V / scale))), constraints)
    if not solve(problem):
        return None
    return x.value
