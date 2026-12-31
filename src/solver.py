"""Common call to the conic solver with explicit failure classification."""

import warnings

import cvxpy as cp

from src import config


# Solver settings tried in turn when a solution is not accurate enough.
_TIGHT = {"tol_gap_abs": 1e-13, "tol_gap_rel": 1e-13, "tol_feas": 1e-13}
RETRY_SETTINGS = ({}, {"equilibrate_enable": False}, _TIGHT,
                  _TIGHT | {"equilibrate_enable": False},
                  {"static_regularization_enable": False})
# Order for the stress-constrained SDP of reallocation. Without equilibration and with
# shorter steps its prices agree best with the portfolios certified by Theorem 2.
EXACT_SETTINGS = ({"equilibrate_enable": False, "max_step_fraction": 0.95}, *RETRY_SETTINGS)


class SolverError(RuntimeError):
    """The solver returned neither a solution nor a certificate of infeasibility."""


def solve(problem: cp.Problem, **settings: float | bool) -> bool:
    """Solve with Clarabel. Returns False when the problem is infeasible.

    The tolerance is set below the accuracy of double precision for some
    problems; Clarabel then reports an inaccurate status with a solution that
    callers verify against the constraint they imposed. Keyword arguments
    override Clarabel settings.
    """
    tol = config.SOLVER_TOL
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Solution may be inaccurate")
        try:
            options = {"tol_gap_abs": tol, "tol_gap_rel": tol, "tol_feas": tol,
                       "max_iter": 500} | settings
            problem.solve(solver=cp.CLARABEL, warm_start=False, **options)
        except cp.SolverError as exc:
            raise SolverError(f"solver failed: {exc}") from exc
    if problem.status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
        return True
    if problem.status in (cp.INFEASIBLE, cp.INFEASIBLE_INACCURATE):
        return False
    raise SolverError(f"solver status {problem.status}")


def solve_robust(problem: cp.Problem) -> bool:
    """``solve`` under each of RETRY_SETTINGS in turn until one does not fail."""
    for settings in RETRY_SETTINGS[:-1]:
        try:
            return solve(problem, **settings)
        except SolverError:
            continue
    return solve(problem, **RETRY_SETTINGS[-1])
