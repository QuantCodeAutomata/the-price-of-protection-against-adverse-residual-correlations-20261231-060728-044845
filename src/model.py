"""Single-index covariance models that satisfy the index identity (Sections 2 and S4.3)."""

from typing import NamedTuple

import numpy as np


class StockModel(NamedTuple):
    """Fitted covariance matrix and the quantities that define the worst case.

    Attributes:
        V: fitted covariance matrix of daily returns.
        c: index exposures, sigma_I * beta.
        d: residual volatilities (diagonal of D).
        a: index weights.
        sigma_index: index volatility sigma_I.
    """

    V: np.ndarray
    c: np.ndarray
    d: np.ndarray
    a: np.ndarray
    sigma_index: float

    @property
    def w(self) -> np.ndarray:
        """Residual weights w = D a."""
        return self.d * self.a

    @property
    def beta(self) -> np.ndarray:
        """Betas b = c / sigma_I."""
        return self.c / self.sigma_index


class SingleIndexFit(NamedTuple):
    """Moments of the single-index regression on centred returns (Section S4.3)."""

    X: np.ndarray
    f: np.ndarray
    a: np.ndarray
    S_T: np.ndarray
    v: float
    b: np.ndarray
    S_e: np.ndarray
    d_T: np.ndarray
    P: np.ndarray


def identity_closest_correlation(w_hat: np.ndarray) -> np.ndarray:
    """Unit-diagonal matrix closest to the identity that annihilates w_hat (eq. S3).

    Args:
        w_hat: residual weight vector scaled to unit length, all entries positive.
    """
    system = np.diag(1.0 - 2.0 * w_hat**2) + np.outer(w_hat, w_hat)
    q = np.linalg.solve(system, w_hat)
    target = (
        np.eye(w_hat.size)
        - np.outer(w_hat, q)
        - np.outer(q, w_hat)
        + 2.0 * np.diag(w_hat * q)
    )
    if np.abs(target @ w_hat).max() > 1e-10 or np.linalg.eigvalsh(target).min() < -1e-10:
        raise ValueError("target correlation matrix is not admissible")
    return target


def fit_single_index(returns: np.ndarray, a: np.ndarray) -> SingleIndexFit:
    """Regression of a T x N return matrix on the internal index with weights a."""
    if returns.ndim != 2 or returns.shape[1] != a.size or returns.shape[0] < 3:
        raise ValueError(f"returns must be T x {a.size} with T >= 3, got {returns.shape}")
    if not np.isfinite(returns).all():
        raise ValueError("returns contain non-finite values")
    T = returns.shape[0]
    X = returns - returns.mean(axis=0)
    S_T = X.T @ X / T
    f = X @ a
    v = float(f @ f / T)
    b = X.T @ f / (T * v)
    S_e = S_T - v * np.outer(b, b)
    d_T = np.sqrt(np.diag(S_e))
    w_hat = d_T * a / np.linalg.norm(d_T * a)
    return SingleIndexFit(X, f, a, S_T, v, b, S_e, d_T, identity_closest_correlation(w_hat))


def shrinkage_intensity(fit: SingleIndexFit) -> float:
    """Single-index shrinkage intensity of Ledoit and Wolf (Section S4.3)."""
    T = fit.X.shape[0]
    E = fit.X**2
    Z = fit.X * fit.f[:, None]
    Psi = (E.T @ Z / T) @ np.diag(fit.b)
    Pi = (
        E.T @ E / T
        - fit.S_T * fit.S_T
        - Psi
        - Psi.T
        + (Z.T @ Z / T) * np.outer(fit.b, fit.b)
        + (fit.v * np.outer(fit.b, fit.b)) * fit.S_T
    )
    off = ~np.eye(fit.b.size, dtype=bool)
    intensity = Pi[off].sum() / (T * (fit.S_e[off] ** 2).sum())
    return float(np.clip(intensity, 0.0, 1.0))


def covariance_model(fit: SingleIndexFit, shrinkage: float) -> StockModel:
    """V = T/(T-1) {v b b' + (1 - lambda) S_e + lambda D_T P D_T} (Section S4.3).

    The residual volatilities and index exposures do not depend on lambda, so all
    models of one fit share the admissible set and the worst-case variance.
    """
    if not 0.0 <= shrinkage <= 1.0:
        raise ValueError("shrinkage intensity must lie in [0, 1]")
    T = fit.X.shape[0]
    scale = T / (T - 1.0)
    residual = (1.0 - shrinkage) * fit.S_e + shrinkage * np.outer(fit.d_T, fit.d_T) * fit.P
    V = scale * (fit.v * np.outer(fit.b, fit.b) + residual)
    sigma_index = float(np.sqrt(scale * fit.v))
    return StockModel(
        V=(V + V.T) / 2.0,
        c=sigma_index * fit.b,
        d=np.sqrt(scale) * fit.d_T,
        a=fit.a,
        sigma_index=sigma_index,
    )


def model_from_covariance(Sigma: np.ndarray, a: np.ndarray) -> StockModel:
    """Index decomposition of a positive definite covariance matrix Sigma (Section 2).

    b = Sigma a / sigma_I^2, c = sigma_I b and d_i^2 = Sigma_ii - c_i^2; the returned
    model keeps V = Sigma.
    """
    variance = float(a @ Sigma @ a)
    sigma_index = float(np.sqrt(variance))
    c = Sigma @ a / sigma_index
    residual_variance = np.diag(Sigma) - c**2
    if residual_variance.min() <= 0.0:
        raise ValueError("a residual variance is not positive")
    return StockModel(Sigma, c, np.sqrt(residual_variance), a, sigma_index)


def is_strictly_balanced(w: np.ndarray) -> bool:
    """Condition 2 max w_i < sum w_i under which admissible matrices are not degenerate."""
    return bool(2.0 * w.max() < w.sum())
