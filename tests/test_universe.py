import numpy as np
import pandas as pd
import pytest

from src import config
from src.universe import (decision_positions, decisions, eligible_stocks, following_returns,
                          residual_correlations, select_groups, tightest_group, valid_returns)


def synthetic_panel(sessions: int = 545, stocks: int = 60):
    rng = np.random.default_rng(5)
    market = rng.normal(0.0, 0.01, (sessions, 1))
    values = market + rng.normal(0.0, 0.01, (sessions, stocks))
    index = pd.bdate_range("2001-01-01", periods=sessions)
    returns = pd.DataFrame(values, index=index)
    member = pd.DataFrame(True, index=index, columns=returns.columns)
    return returns, member


def test_calendar_of_the_paper_has_263_decisions():
    positions = decision_positions(config.PAPER_SESSIONS)
    assert positions.size == config.PAPER_DECISIONS
    assert positions[0] == config.SELECTION_WINDOW - 1
    assert np.all(np.diff(positions) == config.DECISION_STEP)


def test_return_screen():
    values = np.array([0.0, -10.0, 10.5, np.nan, np.inf])
    assert valid_returns(values).tolist() == [True, True, False, False, False]


def test_eligibility_screens():
    returns = np.random.default_rng(0).normal(0, 0.01, (30, 4))
    returns[0, 1] = np.nan
    returns[-config.VARIANCE_SCREEN_WINDOW:, 2] = 0.0
    member = np.ones((30, 4), dtype=bool)
    member[-1, 3] = False
    assert eligible_stocks(returns, member, 29, window=30).tolist() == [0]


def test_groups_are_disjoint_and_follow_the_blocks():
    rng = np.random.default_rng(1)
    factors = rng.normal(size=(500, 2))
    returns = rng.normal(size=(500, 60))
    returns[:, :10] += 2 * factors[:, [0]]
    returns[:, 10:20] += 1.5 * factors[:, [1]]
    first, second = select_groups(residual_correlations(returns))
    assert sorted([sorted(first), sorted(second)]) == [list(range(10)), list(range(10, 20))]


def test_ties_follow_the_order_of_the_stocks():
    correlation = np.full((12, 12), 0.5)
    assert tightest_group(correlation).tolist() == list(range(10))
    with pytest.raises(ValueError):
        tightest_group(np.eye(5))


def test_selection_does_not_look_ahead():
    returns, member = synthetic_panel()
    first = decisions(returns, member)[0]
    changed = returns.copy()
    changed.iloc[first.position + 1:] *= -3.0
    again = decisions(changed, member)[0]
    assert np.array_equal(first.selected, again.selected)
    assert first.selected.size == 2 * config.GROUP_SIZE
    assert first.date == returns.index[config.SELECTION_WINDOW - 1]


def test_following_returns_start_after_the_decision():
    returns, member = synthetic_panel()
    decision = decisions(returns, member)[0]
    block = following_returns(returns, decision)
    assert block.shape == (config.REALISED_WINDOW, 20)
    assert np.array_equal(block[0], returns.to_numpy()[decision.position + 1, decision.selected])
    returns.iloc[decision.position + 3, decision.selected[0]] = np.nan
    assert following_returns(returns, decision) is None
