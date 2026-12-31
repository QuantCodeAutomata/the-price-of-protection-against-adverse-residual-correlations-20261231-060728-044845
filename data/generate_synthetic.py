"""Synthetic covariance matrices, index weights and portfolios for the numerical checks."""

from typing import NamedTuple

import numpy as np


class Instance(NamedTuple):
    """A positive definite covariance matrix and positive index weights summing to one."""

    Sigma: np.ndarray
    a: np.ndarray


def residual_weights(Sigma: np.ndarray, a: np.ndarray) -> np.ndarray:
    """w = D a with d_i^2 = Sigma_ii - (Sigma a)_i^2 / a'Sigma a."""
    residual_variance = np.diag(Sigma) - (Sigma @ a) ** 2 / (a @ Sigma @ a)
    return np.sqrt(np.maximum(residual_variance, 0.0)) * a


def random_instance(n: int, rng: np.random.Generator, max_draws: int = 1000) -> Instance:
    """A two-factor covariance plus diagonal, redrawn until w is strictly balanced."""
    if n < 3:
        raise ValueError("at least three assets are needed")
    for _ in range(max_draws):
        loadings = np.column_stack([rng.normal(1.0, 0.4, n), rng.normal(0.0, 0.5, n)])
        Sigma = loadings @ loadings.T + np.diag(rng.uniform(0.3, 1.5, n))
        a = rng.dirichlet(np.full(n, 20.0))
        w = residual_weights(Sigma, a)
        if w.min() > 0 and 2.0 * w.max() < 0.98 * w.sum():
            return Instance(Sigma, a)
    raise RuntimeError("no strictly balanced instance drawn")


def random_portfolio(n: int, gross_limit: float, rng: np.random.Generator) -> np.ndarray:
    """A fully invested portfolio with gross exposure at most ``gross_limit``."""
    long_part = rng.dirichlet(np.ones(n))
    short_part = rng.dirichlet(np.full(n, 0.5))
    short = rng.uniform(0.0, (gross_limit - 1.0) / 2.0)
    return (1.0 + short) * long_part - short * short_part


def tied_portfolio(
    a: np.ndarray, rng: np.random.Generator, gross_limit: float
) -> np.ndarray:
    """A fully invested portfolio with several ratios x_i / a_i tied at one level.

    Ties are the situation in which the bound can be attained, so these portfolios
    exercise both sides of the equality condition.
    """
    n = a.size
    for _ in range(1000):
        ratio = 1.0 + rng.normal(0.0, 0.35, n)
        tied = rng.choice(n, size=rng.integers(2, n + 1), replace=False)
        ratio[tied] = 1.0
        x = a * ratio
        x = x + (1.0 - x.sum()) * a
        if np.abs(x).sum() <= gross_limit:
            return x
    raise RuntimeError("no tied portfolio within the gross limit")
