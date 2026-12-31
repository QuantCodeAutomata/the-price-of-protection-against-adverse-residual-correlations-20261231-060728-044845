"""Realised variance and price of one stress limit under three fitted models (Section 6.6)."""

import numpy as np
import pandas as pd

from src import config
from src import policies as P
from src.application import Setup
from src.equity_accuracy import REFERENCE, fitted_models
from src.mandate import min_variance
from src.realised import annualised_volatility, change_interval, realised_variance, variance_change
from src.worst_case import fitted_variance, worst_case_variance


def realised_rows(setup: Setup, following: np.ndarray | None) -> tuple[list[dict], list[dict]]:
    """Realised variance of the portfolios chosen at one decision.

    Args:
        following: returns of the selected stocks over the next sessions, or None.

    Returns:
        Rows of the reference model by required reduction, and rows of the three
        fitted models at the headline reduction.
    """
    model, mandate, x0 = setup.model, setup.mandate, setup.solution.x

    def realised(x: np.ndarray) -> float:
        return np.nan if following is None else realised_variance(x, following)

    by_size, by_model = [], []
    for reduction in config.REQUIRED_REDUCTIONS:
        allocated = P.reallocation(model, mandate, (1.0 - reduction) * setup.W0)
        by_size.append({
            "position": setup.decision.position,
            "requirement": reduction,
            "complete": following is not None,
            "met": allocated is not None,
            "before": realised(x0),
            "after": np.nan if allocated is None else realised(allocated),
        })
    limit = (1.0 - config.HEADLINE_REDUCTION) * setup.W0
    for name, fitted in fitted_models(setup).items():
        start = x0 if name == REFERENCE else min_variance(fitted, mandate).x
        allocated = P.reallocation(fitted, mandate, limit)
        if allocated is None:
            continue
        by_model.append({
            "position": setup.decision.position,
            "model": name,
            "complete": following is not None,
            "price": P.price(allocated, start, fitted),
            "before": realised(start),
            "after": realised(allocated),
            "stress_ratio_unconstrained": worst_case_variance(start, fitted) / limit,
            "fitted_start": fitted_variance(start, fitted),
            "worst_case_start": setup.W0,
        })
    return by_size, by_model


def starting_metrics(by_model: pd.DataFrame) -> dict:
    """Fitted, worst-case and realised risk of the reference starting portfolios."""
    group = by_model[(by_model["model"] == REFERENCE) & by_model["complete"]]
    ratio_fitted = np.sqrt(group["before"] / group["fitted_start"])
    ratio_worst = np.sqrt(group["before"] / group["worst_case_start"])
    return {
        "decisions": int(len(group)),
        "fitted_volatility_pct": annualised_volatility(group["fitted_start"]),
        "worst_case_volatility_pct": annualised_volatility(group["worst_case_start"]),
        "realised_volatility_pct": annualised_volatility(group["before"]),
        "decisions_realised_above_fitted": int((group["before"] > group["fitted_start"]).sum()),
        "median_realised_to_fitted_volatility": float(ratio_fitted.median()),
        "median_realised_to_worst_case_volatility": float(ratio_worst.median()),
    }


def reference_metrics(by_size: pd.DataFrame) -> dict:
    """Effect of the headline requirement on the reference model's realised variance."""
    group = by_size[(by_size["requirement"] == config.HEADLINE_REDUCTION) & by_size["complete"]]
    met = group[group["met"]]
    retained = group["after"].where(group["met"], group["before"])
    low, high = change_interval(met["after"].to_numpy(), met["before"].to_numpy())
    return {
        "decisions": int(len(met)),
        "complete_decisions": int(len(group)),
        "volatility_before_pct": annualised_volatility(met["before"]),
        "volatility_at_limit_pct": annualised_volatility(met["after"]),
        "variance_change_pct": variance_change(met["after"], met["before"]),
        "interval_low_pct": low,
        "interval_high_pct": high,
        "decisions_lower_variance": int((met["after"] < met["before"]).sum()),
        "median_reduction_pct": float((100.0 * (1.0 - met["after"] / met["before"])).median()),
        "variance_change_all_complete_pct": variance_change(retained, group["before"]),
    }


def size_table(by_size: pd.DataFrame) -> pd.DataFrame:
    """Reduction in realised variance by size of required reduction (Table S7)."""
    complete = by_size[by_size["complete"]].copy()
    all_met = complete.groupby("position")["met"].all()
    common = complete["position"].isin(all_met.index[all_met])
    table = []
    for reduction, group in complete.groupby("requirement"):
        met = group[group["met"]]
        same = group[common.loc[group.index]]
        retained = group["after"].where(group["met"], group["before"])
        table.append({
            "requirement": reduction,
            "decisions_met": int(len(met)),
            "decisions_lower_variance": int((met["after"] < met["before"]).sum()),
            "reduction_where_met_pct": -variance_change(met["after"], met["before"]),
            "common_decisions": int(len(same)),
            "reduction_common_pct": -variance_change(same["after"], same["before"]),
            "reduction_all_complete_pct": -variance_change(retained, group["before"]),
        })
    return pd.DataFrame(table)


def model_table(by_model: pd.DataFrame) -> pd.DataFrame:
    """Price and realised risk under one stress limit and three fitted models (Table 4)."""
    table = []
    for name, group in by_model[by_model["complete"]].groupby("model", sort=False):
        low, high = change_interval(group["after"].to_numpy(), group["before"].to_numpy())
        table.append({
            "model": name,
            "decisions": int(len(group)),
            "median_price_pct": float(group["price"].median()),
            "volatility_before_pct": annualised_volatility(group["before"]),
            "volatility_at_limit_pct": annualised_volatility(group["after"]),
            "variance_change_pct": variance_change(group["after"], group["before"]),
            "interval_low_pct": low,
            "interval_high_pct": high,
            "median_unconstrained_stress_to_limit": float(
                group["stress_ratio_unconstrained"].median()),
            "decisions_unconstrained_above_limit": int(
                (group["stress_ratio_unconstrained"] > 1.0).sum()),
        })
    return pd.DataFrame(table)


def compliant_comparison(by_model: pd.DataFrame) -> dict:
    """Realised variance of the estimated-shrinkage against the reference compliant portfolio."""
    wide = by_model[by_model["complete"]].pivot(index="position", columns="model", values="after")
    reference = wide[REFERENCE].to_numpy()
    estimated = wide["estimated_shrinkage"].to_numpy()
    low, high = change_interval(estimated, reference)
    return {
        "decisions": int(len(wide)),
        "variance_reduction_pct": -variance_change(estimated, reference),
        "interval_low_pct": -high,
        "interval_high_pct": -low,
    }
