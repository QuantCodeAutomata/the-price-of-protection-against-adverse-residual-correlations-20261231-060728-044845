"""Decision calendar, eligibility and the two-group stock selection (Sections 6.1, S4.1, S4.2)."""

from typing import NamedTuple

import numpy as np
import pandas as pd

from src import config


class Decision(NamedTuple):
    """One decision: the date and the twenty selected securities (column indices)."""

    position: int
    date: pd.Timestamp
    selected: np.ndarray
    eligible: int


def decision_positions(
    n_sessions: int,
    window: int = config.SELECTION_WINDOW,
    step: int = config.DECISION_STEP,
) -> np.ndarray:
    """Row positions of the decisions: the first with a full window, then every ``step``.

    A decision needs at least one later session, so the last row is not used when it
    falls exactly on the grid.
    """
    if n_sessions < window:
        raise ValueError("fewer sessions than one selection window")
    return np.arange(window - 1, n_sessions - step, step)


def valid_returns(returns: np.ndarray, limit: float = config.MAX_ABS_RETURN) -> np.ndarray:
    """A return is valid if it is finite and at most ``limit`` in absolute value."""
    return np.isfinite(returns) & (np.abs(np.nan_to_num(returns, nan=np.inf)) <= limit)


def eligible_stocks(
    returns: np.ndarray,
    member: np.ndarray,
    position: int,
    window: int = config.SELECTION_WINDOW,
) -> np.ndarray:
    """Members at the close with ``window`` valid returns ending there and positive variance."""
    past = returns[position - window + 1: position + 1]
    complete = valid_returns(past).all(axis=0) & member[position]
    recent = np.where(complete, np.nan_to_num(past[-config.VARIANCE_SCREEN_WINDOW:]), 0.0)
    moving = recent.var(axis=0) > config.VARIANCE_SCREEN_MIN
    return np.flatnonzero(complete & moving)


def residual_correlations(returns: np.ndarray) -> np.ndarray:
    """Correlations of the residuals from regressing each stock on the equal-weighted return."""
    centred = returns - returns.mean(axis=0)
    market = centred.mean(axis=1)
    beta = market @ centred / (market @ market)
    residual = centred - np.outer(market, beta)
    residual /= np.linalg.norm(residual, axis=0)
    return residual.T @ residual


def tightest_group(correlation: np.ndarray, size: int = config.GROUP_SIZE) -> np.ndarray:
    """The stock with the highest mean of its size-1 highest correlations, and those peers.

    Ties are broken by the order of the stocks (stable sorting).
    """
    if correlation.shape[0] < size:
        raise ValueError("not enough stocks for a group")
    other = correlation.copy()
    np.fill_diagonal(other, -np.inf)
    peers = np.argsort(-other, axis=1, kind="stable")[:, : size - 1]
    averages = np.take_along_axis(other, peers, axis=1).mean(axis=1)
    centre = int(np.argmax(averages))
    return np.concatenate([[centre], peers[centre]])


def select_groups(correlation: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """First group, then the tightest group among the ceil(n/5) stocks least related to it."""
    n = correlation.shape[0]
    first = tightest_group(correlation)
    remaining = np.setdiff1d(np.arange(n), first)
    affinity = correlation[np.ix_(remaining, first)].mean(axis=1)
    keep = -(-n // config.SECOND_GROUP_DIVISOR)
    candidates = np.sort(remaining[np.argsort(affinity, kind="stable")[:keep]])
    second = candidates[tightest_group(correlation[np.ix_(candidates, candidates)])]
    return first, second


def decisions(returns: pd.DataFrame, member: pd.DataFrame) -> list[Decision]:
    """Selection at every decision, using returns up to and including the decision date."""
    values = returns.to_numpy()
    flags = member.to_numpy()
    result = []
    for position in decision_positions(len(returns)):
        eligible = eligible_stocks(values, flags, position)
        window = values[position - config.SELECTION_WINDOW + 1: position + 1][:, eligible]
        first, second = select_groups(residual_correlations(window))
        selected = eligible[np.concatenate([first, second])]
        result.append(Decision(int(position), returns.index[position], selected, eligible.size))
    return result


def training_returns(returns: pd.DataFrame, decision: Decision) -> np.ndarray:
    """The last TRAINING_WINDOW returns of the selected stocks, ending at the decision."""
    start = decision.position - config.TRAINING_WINDOW + 1
    return returns.to_numpy()[start: decision.position + 1][:, decision.selected]


def following_returns(returns: pd.DataFrame, decision: Decision) -> np.ndarray | None:
    """The REALISED_WINDOW returns after the decision, or None when the record is incomplete."""
    start = decision.position + 1
    block = returns.to_numpy()[start: start + config.REALISED_WINDOW][:, decision.selected]
    if block.shape[0] < config.REALISED_WINDOW or not valid_returns(block).all():
        return None
    return block
