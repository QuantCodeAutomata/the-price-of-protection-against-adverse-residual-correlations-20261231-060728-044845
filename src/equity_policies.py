"""What reallocation, gross tightening and the move towards the index deliver (Sections 6.2-6.3)."""

import numpy as np
import pandas as pd

from src import config
from src import policies as P
from src.application import Setup, path_of
from src.universe import decision_positions, eligible_stocks, valid_returns
from src.worst_case import residual_worst_case

PRICE_COLUMNS = {
    "reallocation": "price_reallocation",
    "towards_index": "price_index",
    "gross_tightening": "price_tightening",
}


def policy_rows(setup: Setup) -> list[dict]:
    """Prices of the three policies at one decision, one row per required reduction.

    A price is NaN when the policy cannot meet the requirement. At the headline
    reduction the row also holds the decomposition of the worst case before and
    after reallocation.
    """
    model, mandate, x0 = setup.model, setup.mandate, setup.solution.x
    path = path_of(setup)
    rows = []
    for reduction in config.REQUIRED_REDUCTIONS:
        limit = (1.0 - reduction) * setup.W0
        reallocated = P.reallocation(model, mandate, limit)
        tightened = P.gross_tightening(model, path, limit)
        moved = P.move_to_index(model, x0, limit, setup.H0)
        row = {
            "requirement": reduction,
            "price_reallocation": np.nan if reallocated is None
            else P.price(reallocated, x0, model),
            "price_tightening": np.nan if tightened is None
            else P.price(tightened[0], x0, model),
            "price_index": np.nan if moved is None else P.price(moved[0], x0, model),
        }
        if reduction == config.HEADLINE_REDUCTION and reallocated is not None:
            H_after = residual_worst_case(reallocated, model)[0]
            row.update(
                index_term_before=float(model.c @ x0) ** 2,
                index_term_after=float(model.c @ reallocated) ** 2,
                beta_before=float(model.beta @ x0),
                beta_after=float(model.beta @ reallocated),
                H_fall=1.0 - H_after / setup.H0,
                stress_error=((model.c @ reallocated) ** 2 + H_after) / limit - 1.0,
            )
        rows.append(row)
    return rows


def counts_table(rows: pd.DataFrame) -> pd.DataFrame:
    """Decisions at which each policy meets each requirement (Figure 1)."""
    grouped = rows.groupby("requirement")
    table = pd.DataFrame({name: grouped[column].count() for name, column in PRICE_COLUMNS.items()})
    table["median_price_reallocation"] = grouped["price_reallocation"].median()
    return table


def routes_table(rows: pd.DataFrame) -> pd.DataFrame:
    """Availability of the two simpler routes and the saving of reallocation (Table S4)."""
    table = []
    for reduction, group in rows.groupby("requirement"):
        index, tightening = group["price_index"].notna(), group["price_tightening"].notna()
        either = index | tightening
        cheaper = group[["price_index", "price_tightening"]].min(axis=1)
        saving = 100.0 * (1.0 - group["price_reallocation"] / cheaper)
        table.append({
            "requirement": reduction,
            "both_routes": int((index & tightening).sum()),
            "only_index": int((index & ~tightening).sum()),
            "only_tightening": int((tightening & ~index).sum()),
            "at_least_one": int(either.sum()),
            "reallocation_alone": int((group["price_reallocation"].notna() & ~either).sum()),
            "route_without_reallocation": int((either & group["price_reallocation"].isna()).sum()),
            "median_saving_pct": float(saving[either].median()),
        })
    return pd.DataFrame(table)


def price_table(rows: pd.DataFrame) -> pd.DataFrame:
    """Median prices at the headline reduction on common decisions (Table 2)."""
    group = rows[rows["requirement"] == config.HEADLINE_REDUCTION]
    alternatives = {
        "towards_index": group["price_index"],
        "gross_tightening": group["price_tightening"],
        "cheaper_of_two": group[["price_index", "price_tightening"]].min(axis=1),
    }
    table = []
    for name, alternative in alternatives.items():
        both = group["price_reallocation"].notna() & alternative.notna()
        own, other = group.loc[both, "price_reallocation"], alternative[both]
        table.append({
            "alternative": name,
            "decisions": int(both.sum()),
            "median_price_reallocation": float(own.median()),
            "median_price_alternative": float(other.median()),
            "median_saving_pct": float((100.0 * (1.0 - own / other)).median()),
            "median_difference_pp": float((other - own).median()),
            "min_difference_pp": float((other - own).min()),
        })
    table.append({
        "alternative": "all_reallocation_successes",
        "decisions": int(group["price_reallocation"].notna().sum()),
        "median_price_reallocation": float(group["price_reallocation"].median()),
    })
    return pd.DataFrame(table)


def decomposition_metrics(rows: pd.DataFrame) -> dict:
    """Where the stress reduction under reallocation comes from (Section 6.3)."""
    group = rows[(rows["requirement"] == config.HEADLINE_REDUCTION)
                 & rows["price_reallocation"].notna()]
    return {
        "decisions": int(len(group)),
        "decisions_index_term_higher": int(
            (group["index_term_after"] > group["index_term_before"]).sum()),
        "median_beta_before": float(group["beta_before"].median()),
        "median_beta_after": float(group["beta_after"].median()),
        "median_H_fall_pct": float(100.0 * group["H_fall"].median()),
        "min_H_fall_pct": float(100.0 * group["H_fall"].min()),
        "max_abs_relative_stress_error": float(group["stress_error"].abs().max()),
    }


def screen_counts(returns: pd.DataFrame, member: pd.DataFrame) -> dict:
    """Securities passing the screens at any decision (Section S4.1)."""
    values, flags = returns.to_numpy(), member.to_numpy()
    everyone = np.ones_like(flags)
    passing = np.zeros(values.shape[1], dtype=bool)
    eligible = np.zeros(values.shape[1], dtype=bool)
    for position in decision_positions(len(returns)):
        passing[eligible_stocks(values, everyone, position)] = True
        eligible[eligible_stocks(values, flags, position)] = True
    return {
        "securities_in_panel": int(values.shape[1]),
        "securities_with_a_valid_return": int(valid_returns(values).any(axis=0).sum()),
        "pass_return_screen": int(passing.sum()),
        "pass_return_and_membership_screens": int(eligible.sum()),
    }
