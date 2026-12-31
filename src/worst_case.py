"""Worst-case variance, the weighted-median bound and their equality (Sections 2 and 3)."""

import itertools
import math
from typing import NamedTuple

import cvxpy as cp
import numpy as np
import scipy.linalg

from src import config
from src.model import StockModel
from src.solver import solve, solve_robust


class TieTest(NamedTuple):
    """Quantities of Proposition 1 at one portfolio."""

    equal: bool
    z: float
    tied: np.ndarray
    signs: np.ndarray
    imbalance: float
    tied_weight: float
    tied_max: float


def weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    """A weighted median: at most half of the weight lies strictly on either side."""
    if values.size == 0 or values.shape != weights.shape or weights.min() < 0:
        raise ValueError("values and non-negative weights of equal, positive length needed")
    order = np.argsort(values, kind="stable")
    cumulative = np.cumsum(weights[order])
    half = cumulative[-1] / 2.0
    index = int(np.searchsorted(cumulative, half * (1.0 - 1e-12)))
    return float(values[order][index])


def distance_L(x: np.ndarray, model: StockModel) -> tuple[float, float]:
    """L(x) = min_z sum_i w_i |x_i / a_i - z| and a minimiser z (eq. 7)."""
    ratios = x / model.a
    z = weighted_median(ratios, model.w)
    return float(model.w @ np.abs(ratios - z)), z


def fitted_variance(x: np.ndarray, model: StockModel) -> float:
    """B(x) = x' V x."""
    return float(x @ model.V @ x)


def bound_U(x: np.ndarray, model: StockModel) -> float:
    """U(x) = (c'x)^2 + L(x)^2 (eq. 9)."""
    return float((model.c @ x) ** 2 + distance_L(x, model)[0] ** 2)


def lower_J(x: np.ndarray, model: StockModel, eta_0: float) -> float:
    """J(x) = (c'x)^2 + eta_0 L(x)^2, a lower bound on W(x)."""
    return float((model.c @ x) ** 2 + eta_0 * distance_L(x, model)[0] ** 2)


def null_basis(w: np.ndarray) -> np.ndarray:
    """Orthonormal basis Q of the orthogonal complement of the residual weights."""
    return scipy.linalg.null_space(w[None, :])


def residual_constraint(x: cp.Expression, y: cp.Variable, model: StockModel) -> cp.Constraint:
    """Block constraint of the dual (28): [[Q' diag(y) Q, u], [u', 1]] is PSD."""
    Q = null_basis(model.w)
    u = cp.reshape(Q.T @ cp.multiply(model.d, x), (Q.shape[1], 1), order="C")
    return cp.bmat([[Q.T @ cp.diag(y) @ Q, u], [u.T, np.ones((1, 1))]]) >> 0


def residual_worst_case(x: np.ndarray, model: StockModel) -> tuple[float, np.ndarray]:
    """H(x) from the semidefinite dual (28) and an adverse matrix K* attaining it.

    Returns:
        H(x) and K* = Q Z Q', where Z is the dual variable of the block constraint.
    """
    norm = float(np.linalg.norm(model.d * x))
    if norm == 0.0:
        raise ValueError("the zero portfolio has no residual worst case")
    y = cp.Variable(x.size)
    constraint = residual_constraint(x / norm, y, model)
    problem = cp.Problem(cp.Minimize(cp.sum(y)), [constraint])
    solve_robust(problem)
    Q = null_basis(model.w)
    Z = constraint.dual_value[: Q.shape[1], : Q.shape[1]]
    K = Q @ ((Z + Z.T) / 2.0) @ Q.T
    return float(problem.value) * norm**2, K


def certified_upper_bound(x: np.ndarray, model: StockModel) -> float:
    """An upper bound on H(x) from a point of the dual (28) that is exactly feasible.

    The solver's y is shifted by the most negative eigenvalue of
    Q' diag(y) Q - u u', so the bound holds up to rounding whatever the accuracy
    of the solution.
    """
    norm = float(np.linalg.norm(model.d * x))
    y = cp.Variable(x.size)
    solve_robust(cp.Problem(cp.Minimize(cp.sum(y)), [residual_constraint(x / norm, y, model)]))
    Q = null_basis(model.w)
    u = Q.T @ (model.d * x / norm)
    smallest = float(np.linalg.eigvalsh(Q.T @ np.diag(y.value) @ Q - np.outer(u, u)).min())
    return float(y.value.sum() + x.size * max(-smallest, 0.0)) * norm**2


def worst_case_variance(x: np.ndarray, model: StockModel) -> float:
    """W(x) = (c'x)^2 + H(x)."""
    return float((model.c @ x) ** 2 + residual_worst_case(x, model)[0])


def partition_discrepancy(weights: np.ndarray) -> float:
    """min over signs of |sum eps_i w_i|, by meet-in-the-middle enumeration."""
    if weights.size == 0:
        return 0.0
    if weights.size > 44:
        raise ValueError("too many weights for exact enumeration")

    def signed_sums(part: np.ndarray) -> np.ndarray:
        sums = np.zeros(1)
        for value in part:
            sums = np.concatenate([sums + value, sums - value])
        return sums

    half = weights.size // 2
    left = signed_sums(weights[:half])
    right = np.sort(signed_sums(weights[half:]))
    position = np.searchsorted(right, -left)
    best = math.inf
    for shift in (-1, 0):
        neighbour = right[np.clip(position + shift, 0, right.size - 1)]
        best = min(best, float(np.abs(left + neighbour).min()))
    return best


def sharp_constant(w: np.ndarray) -> tuple[float, float, float]:
    """Theorem 1: eta_* = (R^2 - m^2) / (R^2 - Delta^2) and eta_0 = 1 - (m/R)^2.

    Returns:
        eta_*, eta_0 and the partition discrepancy Delta of the other weights.
    """
    largest = int(np.argmax(w))
    m = float(w[largest])
    others = np.delete(w, largest)
    R = float(others.sum())
    if not m < R:
        raise ValueError("residual weights are not strictly balanced")
    delta = partition_discrepancy(others)
    return (R**2 - m**2) / (R**2 - delta**2), 1.0 - (m / R) ** 2, delta


def tie_test(x: np.ndarray, model: StockModel, tol: float = config.TIE_TOL) -> TieTest:
    """Proposition 1: W(x) = U(x) if and only if [2 m_Z - w_Z]_+ <= I_z <= w_Z."""
    _, z = distance_L(x, model)
    difference = x - z * model.a
    tied = np.abs(difference) <= tol
    signs = np.where(tied, 0.0, np.sign(difference))
    w = model.w
    imbalance = float(abs(w @ signs))
    tied_weight = float(w[tied].sum())
    tied_max = float(w[tied].max()) if tied.any() else 0.0
    slack = 1e-12 * w.sum()
    equal = max(2.0 * tied_max - tied_weight, 0.0) - slack <= imbalance <= tied_weight + slack
    return TieTest(bool(equal), z, tied, signs, imbalance, tied_weight, tied_max)


def unrestricted_maximum_attainable(x: np.ndarray, w: np.ndarray) -> bool:
    """Condition (11): the index identity leaves the maximum A_d(x)^2 attainable."""
    w_plus, w_minus = w[x > 0].sum(), w[x < 0].sum()
    absent = w[x == 0]
    w_0 = absent.sum()
    m_0 = absent.max() if absent.size else 0.0
    slack = 1e-12 * w.sum()
    return bool(max(2 * m_0 - w_0, 0) - slack <= abs(w_plus - w_minus) <= w_0 + slack)


def closing_polygon(lengths: np.ndarray) -> np.ndarray:
    """Angles theta with sum_i l_i exp(i theta_i) = 0, when 2 max l <= sum l (eq. 3).

    The sides are collected into three groups of which none exceeds half of the
    perimeter, and the three groups are the sides of a triangle.
    """
    total = float(lengths.sum())
    if lengths.size and 2.0 * lengths.max() > total * (1.0 + 1e-9):
        raise ValueError("the sides cannot form a closed polygon")
    angles = np.zeros(lengths.size)
    if total == 0.0:
        return angles
    group = np.zeros(lengths.size, dtype=int)
    sums = np.zeros(3)
    for index in np.argsort(-lengths, kind="stable"):
        group[index] = int(np.argmin(sums))
        sums[group[index]] += lengths[index]
    a, b, c = sums
    if c <= 1e-15 * total:
        directions = np.array([0.0, math.pi, 0.0])
    else:
        def interior(opposite: float, side1: float, side2: float) -> float:
            cosine = (side1**2 + side2**2 - opposite**2) / (2 * side1 * side2)
            return math.acos(min(1.0, max(-1.0, cosine)))

        # Walk round the triangle: turn by the exterior angle at each vertex.
        second = math.pi - interior(c, a, b)
        third = second + math.pi - interior(a, b, c)
        directions = np.array([0.0, second, third])
    return directions[group]


def adverse_matrix_from_signs(s: np.ndarray, w: np.ndarray) -> np.ndarray:
    """K* = s s' + Phi with Phi the Gram matrix of a planar closing configuration.

    Args:
        s: sign coefficients with w's = 0 and |s_i| <= 1.
        w: residual weights.
    """
    s = np.clip(s, -1.0, 1.0)
    radius = np.sqrt(np.maximum(0.0, 1.0 - s**2))
    angles = closing_polygon(w * radius)
    planar = radius[:, None] * np.column_stack([np.cos(angles), np.sin(angles)])
    return np.outer(s, s) + planar @ planar.T


def adverse_matrix(x: np.ndarray, model: StockModel) -> np.ndarray:
    """Admissible matrix attaining L(x)^2 when the condition of Proposition 1 holds.

    Assets above the median share one unit vector, assets below it the opposite one,
    and the tied assets form a planar polygon that balances the imbalance.
    """
    test = tie_test(x, model)
    if not test.equal:
        raise ValueError("Proposition 1: the bound is not attained at this portfolio")
    w = model.w
    signed = float(w @ test.signs)
    lengths = np.append(w[test.tied], abs(signed))
    if 2.0 * lengths.max() > lengths.sum():
        lengths[-1] = min(lengths[-1], lengths[:-1].sum())
    angles = closing_polygon(lengths)
    angles = angles - angles[-1] + (0.0 if signed >= 0 else math.pi)
    vectors = np.zeros((x.size, 2))
    vectors[:, 0] = test.signs
    vectors[test.tied] = np.column_stack([np.cos(angles[:-1]), np.sin(angles[:-1])])
    return vectors @ vectors.T


def is_admissible(K: np.ndarray, w: np.ndarray, tol: float = 1e-8) -> bool:
    """Whether K is a correlation matrix with K w = 0."""
    return bool(
        np.abs(np.diag(K) - 1.0).max() <= tol
        and np.linalg.eigvalsh((K + K.T) / 2.0).min() >= -tol
        and np.abs(K @ w).max() <= tol * np.abs(w).sum()
    )


def brute_force_discrepancy(weights: np.ndarray) -> float:
    """Partition discrepancy by full enumeration, a reference for small inputs."""
    return min(
        abs(float(np.dot(signs, weights)))
        for signs in itertools.product((-1.0, 1.0), repeat=weights.size)
    )


def extremal_portfolio(model: StockModel) -> tuple[np.ndarray, float]:
    """A fully invested portfolio attaining the infimum of H/L^2 (Theorem 1, Appendix A).

    All exposures but that of the asset with the largest residual weight are aligned
    with the signs of the best partition of the other weights; H is then minimised,
    a convex problem, over the portfolios with L(x) = 1 on that face.

    Returns:
        The portfolio and H(x) / L(x)^2.
    """
    w = model.w
    largest = int(np.argmax(w))
    others = np.delete(np.arange(w.size), largest)
    if others.size > 20:
        raise ValueError("sign enumeration is limited to 21 assets")
    signs = np.array([[1.0 if (code >> k) & 1 else -1.0 for k in range(others.size)]
                      for code in range(2 ** others.size)])
    s = np.zeros(w.size)
    s[others] = signs[np.argmin(np.abs(signs @ w[others]))]
    s[largest] = -float(s @ w) / w[largest]
    x, y, z = cp.Variable(w.size), cp.Variable(w.size), cp.Variable()
    constraints = [
        cp.multiply(s[others], x[others] - z * model.a[others]) >= 0,
        x[largest] == z * model.a[largest],
        (s * model.d) @ x == float(np.linalg.norm(w)),
        cp.sum(x) == 1,
        residual_constraint(x, y, model),
    ]
    solve(cp.Problem(cp.Minimize(cp.sum(y)), constraints))
    ratio = residual_worst_case(x.value, model)[0] / distance_L(x.value, model)[0] ** 2
    return x.value, float(ratio)
