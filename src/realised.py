"""Realised variance and circular block bootstrap intervals (Section S4.5)."""

import numpy as np

from src import config


def realised_variance(weights: np.ndarray, returns: np.ndarray) -> float:
    """Sample variance (divisor T-1) of the portfolio return with fixed weights."""
    if returns.ndim != 2 or returns.shape[1] != weights.size or returns.shape[0] < 2:
        raise ValueError("returns must be T x N with T >= 2 matching the weights")
    return float(np.var(returns @ weights, ddof=1))


def annualised_volatility(variances: np.ndarray) -> float:
    """100 sqrt(252 v) with v the mean daily variance over the decisions, in per cent."""
    return float(100.0 * np.sqrt(config.ANNUALISATION_DAYS * np.mean(variances)))


def variance_change(after: np.ndarray, before: np.ndarray) -> float:
    """100 (mean after / mean before - 1), in per cent."""
    return float(100.0 * (np.mean(after) / np.mean(before) - 1.0))


def circular_block_indices(
    n: int, block: int, draws: int, seed: int = config.BOOTSTRAP_SEED
) -> np.ndarray:
    """draws x n resampled positions built from circularly wrapped blocks."""
    if n < 1 or block < 1:
        raise ValueError("n and block must be positive")
    rng = np.random.default_rng(seed)
    n_blocks = -(-n // block)
    starts = rng.integers(0, n, size=(draws, n_blocks))
    return ((starts[:, :, None] + np.arange(block)) % n).reshape(draws, -1)[:, :n]


def change_interval(
    after: np.ndarray,
    before: np.ndarray,
    block: int = config.BOOTSTRAP_BLOCK,
    draws: int = config.BOOTSTRAP_DRAWS,
    seed: int = config.BOOTSTRAP_SEED,
) -> tuple[float, float]:
    """Percentile interval of the change in mean variance, resampled jointly."""
    if after.shape != before.shape:
        raise ValueError("the two series must be paired by decision")
    index = circular_block_indices(after.size, block, draws, seed)
    change = 100.0 * (after[index].mean(axis=1) / before[index].mean(axis=1) - 1.0)
    low, high = np.percentile(change, config.BOOTSTRAP_PERCENTILES)
    return float(low), float(high)
