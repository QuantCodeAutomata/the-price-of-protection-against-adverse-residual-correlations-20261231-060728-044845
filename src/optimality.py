"""Optimality condition under which the bound U gives the exact optimum (Theorem 2, S4.4)."""

from typing import NamedTuple

import cvxpy as cp
import numpy as np
from scipy.optimize import brentq, linprog

from src import config
from src.mandate import Mandate
from src.model import StockModel
from src.solver import solve
from src.worst_case import bound_U, distance_L, fitted_variance, null_basis, residual_constraint


class Face(NamedTuple):
    """Ties at the weighted median, side of the other positions and zero positions."""

    tied: np.ndarray
    signs: np.ndarray
    zero: np.ndarray
    gross_signs: np.ndarray
    binding: bool


class Certificate(NamedTuple):
    """Outcome of the optimality test at one solution of the bound problem.

    Attributes:
        verified: all conditions of S4.4 hold.
        x: solution refined on its face.
        s: sign coefficients of condition (24).
        nu: multiplier of the stress limit (relative to B).
        rho: normalised polygon margin.
        ties: number of assets tied at the weighted median.
        stationarity: largest absolute residual of the stationarity equations.
        balance: absolute residual of w's = 0.
        stress_residual: |U(x) / limit - 1|.
    """

    verified: bool
    x: np.ndarray
    s: np.ndarray
    nu: float
    rho: float
    ties: int
    stationarity: float
    balance: float
    stress_residual: float


def identify_face(x: np.ndarray, model: StockModel, mandate: Mandate, tol: float) -> Face:
    """Active set of a solution of the bound problem, with tolerance ``tol``."""
    _, z = distance_L(x, model)
    difference = x - z * model.a
    tied = np.abs(difference) <= tol
    zero = np.abs(x) <= tol
    return Face(
        tied=tied,
        signs=np.where(tied, 0.0, np.sign(difference)),
        zero=zero,
        gross_signs=np.where(zero, 0.0, np.sign(x)),
        binding=bool(np.abs(x).sum() >= mandate.gross_limit - max(tol, 1e-7)),
    )


def _solve_on_face(model: StockModel, mandate: Mandate, face: Face, nu: float) -> np.ndarray:
    """argmin B + nu U on the face, where L is linear in (x, z)."""
    n = model.a.size
    linear = model.d * face.signs
    exposure = np.append(model.c, 0.0)
    distance = np.append(linear, -float(linear @ model.a))
    H = np.zeros((n + 1, n + 1))
    H[:n, :n] = model.V
    H += nu * (np.outer(exposure, exposure) + np.outer(distance, distance))
    scale = float(np.mean(np.diag(model.V)))
    rows = [np.column_stack([mandate.E, np.zeros(mandate.e.size)])]
    rhs = [mandate.e]
    rows.append(np.column_stack([np.eye(n)[face.zero], np.zeros(face.zero.sum())]))
    rhs.append(np.zeros(face.zero.sum()))
    rows.append(np.column_stack([np.eye(n)[face.tied], -model.a[face.tied]]))
    rhs.append(np.zeros(face.tied.sum()))
    if face.binding:
        rows.append(np.append(face.gross_signs, 0.0)[None, :])
        rhs.append(np.array([mandate.gross_limit]))
    A, b = np.vstack(rows), np.concatenate(rhs)
    m = A.shape[0]
    system = np.block([[2.0 * H / scale, A.T], [A, np.zeros((m, m))]])
    right = np.concatenate([np.zeros(n + 1), b])
    # The multipliers may be non-unique (redundant rows); the portfolio is unique.
    solution = np.linalg.lstsq(system, right, rcond=1e-12)[0]
    solution += np.linalg.lstsq(system, right - system @ solution, rcond=1e-12)[0]
    return solution[:n]


def _stress_on_face(x: np.ndarray, model: StockModel, face: Face) -> float:
    linear = model.d * face.signs
    z = x[face.tied][0] / model.a[face.tied][0]
    return float((model.c @ x) ** 2 + (linear @ (x - z * model.a)) ** 2)


def refine_on_face(
    model: StockModel, mandate: Mandate, face: Face, stress_limit: float
) -> tuple[np.ndarray, float] | None:
    """Portfolio and multiplier nu solving U(x(nu)) = limit on the face."""

    def excess(log_nu: float) -> float:
        x = _solve_on_face(model, mandate, face, float(np.exp(log_nu)))
        return _stress_on_face(x, model, face) / stress_limit - 1.0

    low, high = np.log(1e-10), np.log(1e8)
    if excess(low) <= 0 or excess(high) >= 0:
        return None
    root = brentq(excess, low, high, xtol=1e-15, rtol=8.9e-16, maxiter=200)
    nu = float(np.exp(root))
    return _solve_on_face(model, mandate, face, nu), nu


def stationarity_coefficients(
    x: np.ndarray, nu: float, model: StockModel, mandate: Mandate, face: Face
) -> tuple[np.ndarray, float, float]:
    """Sign coefficients s of condition (24) and multipliers solving condition (25).

    0 in 2 V x + nu (2 c c' x + 2 L D s) + normal cone of the mandate at x, with
    w's = 0, s_i = sgn(x_i - z a_i) off the ties and |s_i| <= 1 on them.

    Returns:
        s, the largest absolute stationarity residual and the gross multiplier.
    """
    n = model.a.size
    L, _ = distance_L(x, model)
    scale = float(np.mean(np.diag(model.V)))
    tied = np.flatnonzero(face.tied)
    zero = np.flatnonzero(face.zero) if face.binding else np.array([], dtype=int)
    gain = 2.0 * nu * L * model.d
    fixed = 2.0 * model.V @ x + 2.0 * nu * model.c * float(model.c @ x) + gain * face.signs
    m, k, q = mandate.e.size, tied.size, zero.size
    # unknowns: lam (m), s on ties (k), gross multiplier, subgradient at zeros (q)
    columns = np.zeros((n, m + k + 1 + q))
    columns[:, :m] = mandate.E.T
    columns[tied, m + np.arange(k)] = gain[tied]
    if face.binding:
        columns[:, m + k] = np.where(face.zero, 0.0, face.gross_signs) * scale
        columns[zero, m + k + 1 + np.arange(q)] = scale
    balance_row = np.zeros(m + k + 1 + q)
    balance_row[m:m + k] = model.w[tied] * scale
    A = np.vstack([columns, balance_row]) / scale
    b = -np.append(fixed, float(model.w @ face.signs) * scale) / scale

    def admissible(v: np.ndarray) -> bool:
        gross = v[m + k]
        return bool(np.all(np.abs(v[m:m + k]) <= 1 + 1e-9) and gross >= -1e-9
                    and np.all(np.abs(v[m + k + 1:]) <= gross + 1e-9))

    free = np.ones(m + k + 1 + q, dtype=bool)
    free[m + k] = face.binding
    values = np.zeros(free.size)
    values[free] = np.linalg.lstsq(A[:, free], b, rcond=1e-12)[0]
    values[free] += np.linalg.lstsq(A[:, free], b - A[:, free] @ values[free], rcond=1e-12)[0]
    if not admissible(values) or np.abs(A @ values - b).max() > config.CONDITION_TOL:
        values = _linear_programme(A, b, m, k, q, face.binding)
    s = face.signs.copy()
    s[tied] = values[m:m + k]
    residual = float(np.abs((A @ values - b)[:n]).max() * scale)
    return s, residual, float(values[m + k] * scale)


def _linear_programme(
    A: np.ndarray, b: np.ndarray, m: int, k: int, q: int, binding: bool
) -> np.ndarray:
    """Admissible unknowns with the smallest maximal residual."""
    size = m + k + 1 + q
    cost = np.append(np.zeros(size), 1.0)
    A_ub = [np.column_stack([A, -np.ones(A.shape[0])]),
            np.column_stack([-A, -np.ones(A.shape[0])])]
    b_ub = [b, -b]
    for j in range(q):
        for sign in (1.0, -1.0):
            row = np.zeros(size + 1)
            row[m + k + 1 + j], row[m + k] = sign, -1.0
            A_ub.append(row[None, :])
            b_ub.append(np.zeros(1))
    bounds = ([(None, None)] * m + [(-1.0, 1.0)] * k
              + [(0.0, None) if binding else (0.0, 0.0)] + [(None, None)] * q + [(0.0, None)])
    result = linprog(cost, A_ub=np.vstack(A_ub), b_ub=np.concatenate(b_ub),
                     bounds=bounds, method="highs")
    if not result.success:
        raise ValueError(f"stationarity programme failed: {result.message}")
    return result.x[:size]


def polygon_margin(s: np.ndarray, w: np.ndarray) -> float:
    """rho = (sum l - 2 max l) / sum w with l_i = w_i sqrt(1 - s_i^2)."""
    lengths = w * np.sqrt(np.clip(1.0 - s**2, 0.0, 1.0))
    return float((lengths.sum() - 2.0 * lengths.max()) / w.sum())


def verify_condition(
    x_bound: np.ndarray, model: StockModel, mandate: Mandate, stress_limit: float
) -> Certificate:
    """Test whether the solution of the bound problem is optimal for the exact W.

    The face of the conic solution is identified, the solution refined on it, and
    conditions (24)-(26) together with rho >= 0 are checked.
    """
    failed = None
    for tol in (1e-8, 1e-7, 1e-6, 1e-5, 1e-4):
        face = identify_face(x_bound, model, mandate, tol)
        refined = refine_on_face(model, mandate, face, stress_limit)
        if refined is None:
            continue
        x, nu = refined
        s, stationarity, gross_multiplier = stationarity_coefficients(x, nu, model, mandate, face)
        difference = x - distance_L(x, model)[1] * model.a
        signs_hold = bool(
            np.all(face.signs[~face.tied] * difference[~face.tied] > -1e-10)
            and np.all(np.abs(difference[face.tied]) <= 1e-9)
            and np.all(np.abs(s) <= 1 + 1e-9)
        )
        scale = float(np.mean(np.diag(model.V)))
        balance = float(abs(model.w @ s))
        stress = abs(bound_U(x, model) / stress_limit - 1.0)
        rho = polygon_margin(s, model.w)
        optimal = bool(
            signs_hold and nu > 0 and mandate.contains(x, 1e-9)
            and np.all(face.gross_signs * x > -1e-10)
            and stationarity <= config.CONDITION_TOL * scale
            and balance <= config.CONDITION_TOL * model.w.sum()
            and stress <= config.STRESS_REL_TOL
            and gross_multiplier >= -1e-9 * scale
            and abs(fitted_variance(x, model) / fitted_variance(x_bound, model) - 1.0) < 1e-5
        )
        certificate = Certificate(
            optimal and rho >= 0.0, x, s, nu, rho, int(face.tied.sum()),
            stationarity, balance, stress,
        )
        if certificate.verified:
            return certificate
        failed = failed or certificate
    if failed is None:
        return Certificate(False, x_bound, np.zeros_like(x_bound), np.nan, np.nan, 0,
                           np.nan, np.nan, np.nan)
    return failed


def penalised_solutions(
    model: StockModel, mandate: Mandate, theta: float
) -> tuple[np.ndarray, np.ndarray]:
    """Minimisers of (1-theta) B + theta U and of (1-theta) B + theta W over the mandate."""
    if not 0.0 < theta < 1.0:
        raise ValueError("theta must lie in (0, 1)")
    n = model.a.size
    scale = float(np.mean(np.diag(model.V)))
    unit = model._replace(V=model.V / scale, c=model.c / np.sqrt(scale),
                          d=model.d / np.sqrt(scale))

    x, z, v = cp.Variable(n), cp.Variable(), cp.Variable(n)
    difference = cp.multiply(unit.d, x - z * unit.a)
    base = [mandate.E @ x == mandate.e, cp.norm1(x) <= mandate.gross_limit]
    fitted = cp.quad_form(x, cp.psd_wrap(unit.V))
    bound = cp.square(unit.c @ x) + cp.square(cp.sum(v))
    problem = cp.Problem(cp.Minimize((1 - theta) * fitted + theta * bound),
                         base + [v >= difference, v >= -difference])
    solve(problem)
    with_bound = x.value.copy()

    y = cp.Variable(n)
    exact = cp.square(unit.c @ x) + cp.sum(y)
    problem = cp.Problem(cp.Minimize((1 - theta) * fitted + theta * exact),
                         base + [residual_constraint(x, y, unit)])
    solve(problem)
    return with_bound, x.value.copy()


def sdp_condition(
    x: np.ndarray, model: StockModel, mandate: Mandate, multiplier: float, tol: float
) -> bool:
    """Feasibility problem (27): s satisfying (24)-(25) and K with [[K, s], [s', 1]] PSD.

    Args:
        x: solution of the bound problem.
        multiplier: nu of the stress limit; theta / (1 - theta) for a penalty theta.
        tol: relative accuracy to which x is stationary and the ties hold.
    """
    n = model.a.size
    face = identify_face(x, model, mandate, tol)
    L, _ = distance_L(x, model)
    scale = float(np.mean(np.diag(model.V)))
    Q = null_basis(model.w)
    # w's = 0 and K w = 0 hold by construction, s = Q t and K = Q Z Q', which keeps the
    # block non-degenerate; the other conditions are met up to the smallest residual r.
    t, r = cp.Variable((Q.shape[1], 1)), cp.Variable()
    Z = cp.Variable((Q.shape[1], Q.shape[1]), symmetric=True)
    s = Q @ t[:, 0]
    lam, gross, tau = cp.Variable(mandate.e.size), cp.Variable(), cp.Variable(n)
    stationarity = (
        2.0 * model.V @ x + 2.0 * multiplier * model.c * float(model.c @ x)
        + 2.0 * multiplier * L * cp.multiply(model.d, s) + mandate.E.T @ lam + tau
    ) / scale
    constraints = [
        cp.abs(stationarity) <= r,
        cp.diag(Q @ Z @ Q.T) == 1,
        cp.bmat([[Z, t], [t.T, np.ones((1, 1))]]) >> 0,
    ]
    constraints += [cp.abs(s[i] - face.signs[i]) <= r for i in np.flatnonzero(~face.tied)]
    if face.binding:
        constraints.append(gross >= 0)
        for i in range(n):
            if face.zero[i]:
                constraints.append(cp.abs(tau[i]) <= gross)
            else:
                constraints.append(tau[i] == gross * face.gross_signs[i])
    else:
        constraints.append(tau == 0)
    if not solve(cp.Problem(cp.Minimize(r), constraints)):
        raise ValueError("the relaxed feasibility problem (27) has no solution")
    return bool(r.value <= tol)
