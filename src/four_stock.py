"""The four-stock example with fixed signal exposure (Section 5, supplementary S3)."""

import numpy as np

from src import config
from src.mandate import Mandate
from src.model import StockModel


def four_stock_model() -> StockModel:
    """V = sigma_I^2 b b' + K0 with D = I and K0 = 4/3 (I - 11'/4)."""
    n = config.FOUR_STOCK_N
    a = np.full(n, config.FOUR_STOCK_INDEX_WEIGHT)
    b = np.array(config.FOUR_STOCK_BETAS)
    K0 = n / (n - 1.0) * (np.eye(n) - np.ones((n, n)) / n)
    d = np.full(n, config.FOUR_STOCK_RESIDUAL_VOL)
    variance = config.FOUR_STOCK_INDEX_VARIANCE
    V = variance * np.outer(b, b) + np.outer(d, d) * K0
    if abs(a @ b - 1.0) > 1e-12 or np.abs(K0 @ (d * a)).max() > 1e-12:
        raise ValueError("the four-stock model violates the index identity")
    sigma_index = float(np.sqrt(variance))
    return StockModel(V, sigma_index * b, d, a, sigma_index)


def signal_mandate(combined_position: float | None = None) -> Mandate:
    """Full investment, x1 - x2 fixed and the gross limit; optionally x1 + x2 fixed too."""
    rows = [np.ones(config.FOUR_STOCK_N), np.array(config.FOUR_STOCK_SIGNAL)]
    values = [1.0, config.FOUR_STOCK_SIGNAL_EXPOSURE]
    if combined_position is not None:
        rows.append(np.array([1.0, 1.0, 0.0, 0.0]))
        values.append(combined_position)
    return Mandate(np.vstack(rows), np.array(values), config.FOUR_STOCK_GROSS_LIMIT)


def fitted_optimal_t(gross: float) -> float:
    """t0(g) = [4.5 (1.5 - 0.75 g) + 4/3 (1 + g)] / 5.125, the fitted optimum of x1 + x2."""
    return (4.5 * (1.5 - 0.75 * gross) + 4.0 / 3.0 * (1.0 + gross)) / 5.125


def portfolio_from_t_g(t: float, gross: float) -> np.ndarray:
    """x = ((t + 0.7)/2, (t - 0.7)/2, (1 + g)/2 - t, (1 - g)/2)."""
    h = config.FOUR_STOCK_SIGNAL_EXPOSURE
    return np.array([(t + h) / 2, (t - h) / 2, (1 + gross) / 2 - t, (1 - gross) / 2])
