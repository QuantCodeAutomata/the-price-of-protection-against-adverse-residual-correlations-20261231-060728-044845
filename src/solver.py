"""Common call to the conic solver with explicit failure classification."""

import warnings

import cvxpy as cp

from src import config


class SolverError(RuntimeError):
    """The solver returned neither a solution nor a certificate of infeasibility."""


def solve(problem: cp.Problem) -> bool:
    """Solve with Clarabel. Returns False when the problem is infeasible.

    The tolerance is set below the accuracy of double precision for some
    problems; Clarabel then reports an inaccurate status with a solution that
    callers verify against the constraint they imposed.
    """
    tol = config.SOLVER_TOL
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Solution may be inaccurate")
        try:
            problem.solve(solver=cp.CLARABEL, tol_gap_abs=tol, tol_gap_rel=tol,
                          tol_feas=tol, max_iter=500)
        except cp.SolverError as exc:
            raise SolverError(f"solver failed: {exc}") from exc
    if problem.status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
        return True
    if problem.status in (cp.INFEASIBLE, cp.INFEASIBLE_INACCURATE):
        return False
    raise SolverError(f"solver status {problem.status}")
