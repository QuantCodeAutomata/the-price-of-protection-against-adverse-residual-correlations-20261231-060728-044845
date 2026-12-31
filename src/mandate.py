"""Mandates, the minimum-variance portfolio and the path of gross tightening (Section 3.4)."""

from typing import NamedTuple

import cvxpy as cp
import numpy as np
import scipy.linalg

from src import config
from src.model import StockModel
from src.solver import solve


class Mandate(NamedTuple):
    """X(G) = {x : E x = e, ||x||_1 <= G}; the first row of E is full investment."""

    E: np.ndarray
    e: np.ndarray
    gross_limit: float

    def with_gross(self, gross_limit: float) -> "Mandate":
        """The same equalities with another gross limit."""
        return Mandate(self.E, self.e, gross_limit)

    def contains(self, x: np.ndarray, tol: float = 1e-7) -> bool:
        """Primal feasibility of x."""
        return bool(
            np.abs(self.E @ x - self.e).max() <= tol
            and np.abs(x).sum() <= self.gross_limit + tol
        )


class QPSolution(NamedTuple):
    """Minimum-variance portfolio with its multipliers.

    Stationarity reads 2 V x + E' lam + gross_multiplier * g = 0 with g in the
    subdifferential of ||x||_1.
    """

    x: np.ndarray
    lam: np.ndarray
    gross_multiplier: float
    binding: bool


class PathPoint(NamedTuple):
    """Breakpoint of the piecewise-affine path g -> argmin B over X(g)."""

    gross: float
    x: np.ndarray


def full_investment(n: int, gross_limit: float = config.GROSS_LIMIT) -> Mandate:
    """The mandate {x : 1'x = 1, ||x||_1 <= G}."""
    return Mandate(np.ones((1, n)), np.ones(1), gross_limit)


def _kkt_path(
    V: np.ndarray, mandate: Mandate, active: np.ndarray, signs: np.ndarray, binding: bool
) -> tuple[np.ndarray, np.ndarray] | None:
    """Affine solution (constant, slope in g) of the KKT system on one face.

    The unknowns are (x on the active set, lam, nu). Returns None when the face
    constraints are linearly dependent.
    """
    idx = np.flatnonzero(active)
    rows = mandate.E[:, idx]
    rhs0, rhs1 = mandate.e, np.zeros(mandate.e.size)
    if binding:
        rows = np.vstack([rows, signs[idx]])
        rhs0 = np.append(rhs0, 0.0)
        rhs1 = np.append(rhs1, 1.0)
    if np.linalg.matrix_rank(rows, tol=1e-9) < rows.shape[0]:
        return None
    k, m = idx.size, rows.shape[0]
    scale = float(np.mean(np.diag(V)))
    system = np.block([[2.0 * V[np.ix_(idx, idx)] / scale, rows.T], [rows, np.zeros((m, m))]])
    right = np.column_stack([np.concatenate([np.zeros(k), rhs0]),
                             np.concatenate([np.zeros(k), rhs1])])
    solution = np.linalg.solve(system, right)
    solution[k:] *= scale
    n_eq = mandate.e.size
    full = np.zeros((V.shape[0] + n_eq + 1, 2))
    full[idx] = solution[:k]
    full[V.shape[0]:V.shape[0] + n_eq] = solution[k:k + n_eq]
    if binding:
        full[-1] = solution[-1]
    return full[:, 0], full[:, 1]


def _face_violation(
    V: np.ndarray, mandate: Mandate, x: np.ndarray, lam: np.ndarray, nu: float,
    active: np.ndarray, signs: np.ndarray,
) -> float:
    """Largest relative violation of the sign, dual and multiplier conditions."""
    n_eq = mandate.e.size
    grad = 2.0 * V @ x + mandate.E[:n_eq].T @ lam
    scale = float(np.mean(np.diag(V)))
    inactive = ~active
    worst = max(0.0, -nu / scale)
    if active.any():
        worst = max(worst, float(np.max(-signs[active] * x[active])))
    if inactive.any():
        worst = max(worst, float(np.max(np.abs(grad[inactive]) - nu)) / scale)
    return worst


def min_variance(model: StockModel, mandate: Mandate) -> QPSolution:
    """argmin x'Vx over the mandate, refined by solving its KKT system on the face."""
    n = model.a.size
    scale = float(np.mean(np.diag(model.V)))
    x = cp.Variable(n)
    constraints = [mandate.E @ x == mandate.e, cp.norm1(x) <= mandate.gross_limit]
    problem = cp.Problem(cp.Minimize(cp.quad_form(x, cp.psd_wrap(model.V / scale))), constraints)
    if not solve(problem):
        raise ValueError("the mandate is empty")
    approximate = x.value
    for zero_tol in (config.ZERO_WEIGHT_TOL, 1e-6, 1e-5, 1e-4):
        active = np.abs(approximate) > zero_tol
        signs = np.where(active, np.sign(approximate), 0.0)
        binding = np.abs(approximate).sum() >= mandate.gross_limit - 1e-6
        affine = _kkt_path(model.V, mandate, active, signs, binding)
        # A long-only face at G = 1: the gross row repeats full investment.
        repeated = affine is None and binding and bool(np.all(signs[active] > 0))
        if repeated:
            affine = _kkt_path(model.V, mandate, active, signs, False)
        if affine is None:
            continue
        solution = affine[0] + mandate.gross_limit * affine[1]
        refined, lam, nu = solution[:n], solution[n:-1], float(solution[-1])
        if repeated:
            grad = 2.0 * model.V @ refined + mandate.E.T @ lam
            nu = max(0.0, float(np.max(grad[~active], initial=0.0)) / 2.0)
            lam = lam - nu * np.eye(lam.size)[0]
        if _face_violation(model.V, mandate, refined, lam, nu, active, signs) <= 1e-9:
            if binding or np.abs(refined).sum() <= mandate.gross_limit + 1e-9:
                return QPSolution(refined, lam, nu, bool(binding))
    raise ValueError("the active set of the minimum-variance portfolio was not identified")


def gross_path(model: StockModel, mandate: Mandate) -> list[PathPoint]:
    """Breakpoints of x(g) = argmin B over X(g), from the gross of x0 downwards.

    Active-set homotopy: on each face the solution is affine in g; a face changes
    when a position reaches zero or a zero position becomes eligible. The path
    stops where the gross constraint becomes dependent on the equalities.
    """
    V, n = model.V, model.a.size
    start = min_variance(model, mandate)
    x = start.x
    gross = float(np.abs(x).sum())
    active = np.abs(x) > 1e-11
    signs = np.where(active, np.sign(x), 0.0)
    path = [PathPoint(gross, x)]
    n_eq = mandate.e.size
    for _ in range(20 * n):
        affine = _kkt_path(V, mandate, active, signs, True)
        if affine is None:
            return path
        const, slope = affine
        events: list[tuple[float, int, float]] = []
        for i in np.flatnonzero(active):
            if signs[i] * slope[i] > 1e-13:
                events.append((-const[i] / slope[i], int(i), 0.0))
        grad0 = 2.0 * V @ const[:n] + mandate.E.T @ const[n:n + n_eq]
        grad1 = 2.0 * V @ slope[:n] + mandate.E.T @ slope[n:n + n_eq]
        for j in np.flatnonzero(~active):
            for side in (1.0, -1.0):
                # f(g) = nu(g) + side * grad_j(g) stays non-negative
                f0, f1 = const[-1] + side * grad0[j], slope[-1] + side * grad1[j]
                if f1 > 1e-15:
                    events.append((-f0 / f1, int(j), side))
        events = [ev for ev in events if ev[0] <= gross + 1e-9]
        if not events:
            raise ValueError("gross-tightening path: no further event on a regular face")
        level, i, side = max(events)
        level = min(level, gross)
        solution = const + level * slope
        if level < gross - 1e-11:
            middle = const + 0.5 * (level + gross) * slope
            if _face_violation(V, mandate, middle[:n], middle[n:n + n_eq],
                               float(middle[-1]), active, signs) > 1e-7:
                raise ValueError("gross-tightening path: optimality lost on a segment")
            path.append(PathPoint(float(level), solution[:n]))
        gross = float(level)
        if side == 0.0:
            active[i], signs[i] = False, 0.0
        else:
            active[i], signs[i] = True, side
    raise ValueError("gross-tightening path did not terminate")


def critical_basis(mandate: Mandate, solution: QPSolution) -> np.ndarray:
    """Basis of the critical cone of the mandate at the minimum-variance portfolio.

    With a binding gross limit and a positive shadow price the directions keep
    zero positions at zero and do not change the gross exposure; with a slack
    limit only the equalities restrict them (supplementary S2).
    """
    n = solution.x.size
    rows = [mandate.E]
    if solution.binding and solution.gross_multiplier > 0:
        zero = np.abs(solution.x) <= 1e-11
        rows.append(np.eye(n)[zero])
        rows.append(np.where(zero, 0.0, np.sign(solution.x))[None, :])
    return scipy.linalg.null_space(np.vstack(rows))
