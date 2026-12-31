"""How much protection reallocation, gross tightening and a move towards the index deliver,
and what each costs (Sections 6.1-6.3, Figure 1, Table 2, Tables S2 and S4)."""

import argparse
import logging

import numpy as np
import pandas as pd

from data.data_loader import MarketPanel
from src import config
from src import equity_policies as A
from src.application import Setup, load_study, map_decisions
from src.reporting import plot_counts, save_metrics, save_table
from src.universe import Decision, decisions

LOGGER = logging.getLogger("exp3")


def _task(setup: Setup, following: np.ndarray | None) -> list[dict]:
    return A.policy_rows(setup)


def data_metrics(panel: MarketPanel, chosen: list[Decision]) -> dict:
    """Realised sample: sessions, securities, coverage of the members and data sources."""
    eligible = [decision.eligible for decision in chosen]
    values = panel.returns.notna().to_numpy()
    members = panel.member.to_numpy()
    coverage = [float((values[d.position] & members[d.position]).sum()
                      / members[d.position].sum()) for d in chosen]
    return {
        "first_return": f"{panel.returns.index[0]:%Y-%m-%d}",
        "last_return": f"{panel.returns.index[-1]:%Y-%m-%d}",
        "sessions": int(len(panel.returns)),
        "decisions": len(chosen),
        "first_decision": f"{chosen[0].date:%Y-%m-%d}",
        "last_decision": f"{chosen[-1].date:%Y-%m-%d}",
        "eligible_first_decision": int(eligible[0]),
        "eligible_median": float(np.median(eligible)),
        "eligible_min": int(min(eligible)),
        "eligible_max": int(max(eligible)),
        "members_with_return_first_decision_pct": 100.0 * coverage[0],
        "members_with_return_median_pct": 100.0 * float(np.median(coverage)),
        "distinct_selected_securities": int(np.unique(
            np.concatenate([d.selected for d in chosen])).size),
        **A.screen_counts(panel.returns, panel.member),
        "securities_by_source": {
            str(k): int(v) for k, v in panel.securities["data_source"].value_counts().items()},
        "membership_intervals_without_data": int(len(panel.skipped)),
    }


def coverage_row(label: str, sample: pd.DataFrame, chosen: list[Decision],
                 eligible_share: dict) -> pd.DataFrame:
    """Successes and median prices of the three policies over one set of decisions."""
    counts = A.counts_table(sample).drop(columns="median_price_reallocation")
    medians = sample.groupby("requirement")[list(A.PRICE_COLUMNS.values())].median()
    table = counts.join(medians.add_prefix("median_")).reset_index()
    table.insert(0, "decisions", len(chosen))
    table.insert(0, "sample", label)
    table["median_eligible_share_pct"] = 100.0 * float(
        np.median([eligible_share[d.date] for d in chosen]))
    return table


def coverage_check(panel: MarketPanel) -> pd.DataFrame:
    """Sensitivity of the results to the coverage of the index members.

    Compares the decisions before and after COVERAGE_SPLIT_DATE, and repeats the later
    ones with the universe restricted to securities still quoted on the last session.
    """
    split = pd.Timestamp(config.COVERAGE_SPLIT_DATE)
    listed = panel.returns.iloc[-1].notna().to_numpy()
    members = panel.member.to_numpy()
    tables = []
    for universe, member in (("all members", panel.member),
                             ("listed at panel end", panel.member & listed)):
        chosen = decisions(panel.returns, member)
        if universe != "all members":
            chosen = [d for d in chosen if d.date >= split]
        rows = map_decisions(_task, panel.returns, chosen)
        eligible_share = {d.date: d.eligible / members[d.position].sum() for d in chosen}
        for period in ("before", "from"):
            keep = [(d.date < split) == (period == "before") for d in chosen]
            picked = [d for d, k in zip(chosen, keep) if k]
            if picked:
                sample = pd.DataFrame([row for block, k in zip(rows, keep) if k for row in block])
                tables.append(coverage_row(f"{universe}, {period} {split.year}", sample,
                                           picked, eligible_share))
    return pd.concat(tables, ignore_index=True)


def main() -> None:
    """Run the three policies at every decision and save the aggregate results."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coverage-check", action="store_true",
                        help="only run the sensitivity to the coverage of the index members")
    arguments = parser.parse_args()
    panel, chosen = load_study()
    if arguments.coverage_check:
        table = coverage_check(panel)
        save_table(table, "exp3_coverage_check")
        LOGGER.info("coverage check\n%s", table.to_string())
        return
    save_metrics(data_metrics(panel, chosen), "data_summary")
    save_table(panel.securities[["security", "tickers", "data_source", "note"]],
               "data_securities")
    save_table(panel.skipped[["ticker", "reason"]].drop_duplicates(), "data_skipped")

    rows = pd.DataFrame([row for block in map_decisions(_task, panel.returns, chosen)
                         for row in block])
    counts = A.counts_table(rows)
    plot_counts(counts, len(chosen), "exp3_figure1_counts")
    save_table(counts.reset_index(), "exp3_counts")
    save_table(A.routes_table(rows), "exp3_routes")
    save_table(A.price_table(rows), "exp3_table2_prices")
    metrics = A.decomposition_metrics(rows)
    headline = rows[rows["requirement"] == config.HEADLINE_REDUCTION]
    both = headline["price_reallocation"].notna()
    for column in ("price_index", "price_tightening"):
        common = both & headline[column].notna()
        metrics[f"decisions_reallocation_cheaper_than_{column[6:]}"] = int(
            (headline.loc[common, "price_reallocation"] < headline.loc[common, column]).sum())
    metrics["decisions_reallocation_not_cheaper_any_requirement"] = int(
        ((rows["price_reallocation"] >= rows[["price_index", "price_tightening"]].min(axis=1))
         ).sum())
    save_metrics(metrics, "exp3_decomposition")
    LOGGER.info("counts\n%s", counts.to_string())


if __name__ == "__main__":
    main()
