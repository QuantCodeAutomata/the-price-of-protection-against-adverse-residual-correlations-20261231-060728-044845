"""Per-decision set-up shared by the equity experiments (Section 6.1)."""

from typing import Iterator, NamedTuple

import numpy as np
import pandas as pd

from src import config
from src.mandate import Mandate, PathPoint, QPSolution, full_investment, gross_path, min_variance
from src.model import (
    SingleIndexFit,
    StockModel,
    covariance_model,
    fit_single_index,
    is_strictly_balanced,
)
from src.universe import Decision, decisions, training_returns
from src.worst_case import residual_worst_case


class Setup(NamedTuple):
    """Reference model, mandate and starting portfolio of one decision.

    Attributes:
        W0: exact worst-case variance of the starting portfolio.
        H0: its residual part, so that W0 = (c'x0)^2 + H0.
    """

    decision: Decision
    fit: SingleIndexFit
    model: StockModel
    mandate: Mandate
    solution: QPSolution
    W0: float
    H0: float


def check_calendar(chosen: list[Decision], sessions: int) -> None:
    """Raise unless the calendar reproduces the paper's decision dates."""
    expected = (
        config.PAPER_DECISIONS,
        pd.Timestamp(config.PAPER_FIRST_DECISION),
        pd.Timestamp(config.PAPER_LAST_DECISION),
    )
    realised = (len(chosen), chosen[0].date, chosen[-1].date)
    if realised != expected or sessions != config.PAPER_SESSIONS:
        raise ValueError(f"calendar {realised}, {sessions} sessions; expected {expected}")


def prepare(returns: pd.DataFrame, decision: Decision) -> Setup:
    """Fit the reference model at a decision and form the minimum-variance portfolio."""
    fit = fit_single_index(training_returns(returns, decision), _equal_weights(decision))
    model = covariance_model(fit, config.REFERENCE_SHRINKAGE)
    if not is_strictly_balanced(model.w):
        raise ValueError(f"{decision.date:%Y-%m-%d}: residual weights not strictly balanced")
    mandate = full_investment(model.a.size)
    solution = min_variance(model, mandate)
    H0 = residual_worst_case(solution.x, model)[0]
    W0 = float((model.c @ solution.x) ** 2 + H0)
    return Setup(decision, fit, model, mandate, solution, W0, H0)


def _equal_weights(decision: Decision) -> np.ndarray:
    return np.full(decision.selected.size, 1.0 / decision.selected.size)


def setups(returns: pd.DataFrame, member: pd.DataFrame,
           limit: int | None = None) -> Iterator[Setup]:
    """Set-ups of all decisions in date order.

    Args:
        returns: sessions x securities daily returns.
        member: point-in-time index membership with the same layout.
        limit: keep only the first ``limit`` decisions (for timing and tests).
    """
    for decision in decisions(returns, member)[:limit]:
        yield prepare(returns, decision)


def path_of(setup: Setup) -> list[PathPoint]:
    """The gross-tightening path of a decision."""
    return gross_path(setup.model, setup.mandate)
