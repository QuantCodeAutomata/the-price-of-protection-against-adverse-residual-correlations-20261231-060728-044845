"""Shared fixtures: synthetic instances and one cached slice of market data."""

import os

import numpy as np
import pytest
from dotenv import load_dotenv

from data.data_loader import load_market_panel, load_membership
from data.generate_synthetic import random_instance
from src.model import covariance_model, fit_single_index, model_from_covariance

SLICE_START = "2014-12-31"
SLICE_END = "2016-12-30"
SLICE_TICKERS = 60


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "market_data: needs the market-data API keys")


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(7)


@pytest.fixture(scope="session")
def instance_model():
    """Index decomposition of one synthetic covariance matrix with eight assets."""
    instance = random_instance(8, np.random.default_rng(3))
    return model_from_covariance(instance.Sigma, instance.a)


@pytest.fixture(scope="session")
def fitted_model():
    """Reference model fitted to 120 synthetic one-factor returns of ten stocks."""
    rng = np.random.default_rng(11)
    market = rng.normal(0.0, 0.01, (120, 1))
    returns = market * rng.uniform(0.2, 1.8, 10) + rng.normal(0.0, 0.012, (120, 10))
    return covariance_model(fit_single_index(returns, np.full(10, 0.1)), 1.0)


@pytest.fixture(scope="session")
def market_panel(request: pytest.FixtureRequest):
    """Two years of the first constituents (alphabetically) that stayed in the index."""
    load_dotenv()
    if not (os.environ.get("DATALOADER_API_KEY") and os.environ.get("MASSIVE_API_KEY")):
        pytest.skip("DATALOADER_API_KEY and MASSIVE_API_KEY are not set")
    cache_dir = request.config.cache.mkdir("panel")
    members = load_membership(cache_dir)
    throughout = members[(members["start_date"] <= SLICE_START)
                         & (members["end_date"].isna() | (members["end_date"] > SLICE_END))]
    tickers = sorted(throughout["ticker"])[:SLICE_TICKERS]
    return load_market_panel(SLICE_START, SLICE_END, tickers=tickers, cache_dir=cache_dir)
