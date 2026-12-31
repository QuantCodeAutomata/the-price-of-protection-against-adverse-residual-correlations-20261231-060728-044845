"""Properties of the pipeline on a slice of the paper's universe."""

import numpy as np
import pytest

from src import config
from src.mandate import full_investment, gross_path, min_variance
from src.model import covariance_model, fit_single_index, is_strictly_balanced
from src.policies import gross_tightening, price, reallocation
from src.universe import eligible_stocks, residual_correlations, select_groups
from src.worst_case import bound_U, fitted_variance, sharp_constant, worst_case_variance

pytestmark = pytest.mark.market_data

WINDOW = 250


def test_panel_covers_the_slice(market_panel):
    returns, member = market_panel.returns, market_panel.member
    assert returns.shape == member.shape
    assert returns.shape[1] >= 50 and returns.shape[0] >= 500
    assert returns.index.is_monotonic_increasing
    assert np.nanmax(np.abs(returns.to_numpy())) < 1.0


def test_one_decision_of_the_application(market_panel):
    values, member = market_panel.returns.to_numpy(), market_panel.member.to_numpy()
    position = WINDOW + 100
    eligible = eligible_stocks(values, member, position, window=WINDOW)
    window = values[position - WINDOW + 1: position + 1][:, eligible]
    first, second = select_groups(residual_correlations(window))
    selected = eligible[np.concatenate([first, second])]
    assert len(set(selected)) == 2 * config.GROUP_SIZE

    training = values[position - config.TRAINING_WINDOW + 1: position + 1][:, selected]
    model = covariance_model(fit_single_index(training, np.full(20, 0.05)), 1.0)
    assert is_strictly_balanced(model.w)
    mandate = full_investment(20)
    x0 = min_variance(model, mandate).x
    W0 = worst_case_variance(x0, model)
    assert fitted_variance(x0, model) <= W0 <= bound_U(x0, model) * (1 + 1e-6)
    assert W0 / bound_U(x0, model) >= sharp_constant(model.w)[0] - 1e-6

    x = reallocation(model, mandate, 0.9 * W0)
    tightened = gross_tightening(model, gross_path(model, mandate), 0.9 * W0)
    assert x is not None and price(x, x0, model) >= 0
    if tightened is not None:
        assert price(tightened[0], x0, model) >= price(x, x0, model) - 1e-6
