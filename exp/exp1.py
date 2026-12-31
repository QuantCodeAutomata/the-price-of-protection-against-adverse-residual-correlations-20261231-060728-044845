"""Numerical validation of the worst-case variance bound, sharp constant, equality condition
and optimality condition on synthetic portfolios (Proposition 1, Theorems 1 and 2).
"""

import logging

import numpy as np
import pandas as pd

from src import config
from src.reporting import plot_sharp_constant, save_metrics, save_table
from src.synthetic_checks import check_instance

LOGGER = logging.getLogger("exp1")

SUMS = ("portfolios", "condition_holds", "condition_disagreements", "adverse_admissible",
        "unrestricted_holds", "unrestricted_disagreements", "theorem2_passed",
        "theorem2_failed")


def summarise(rows: pd.DataFrame) -> pd.DataFrame:
    """One line per number of assets: totals of the counts and extremes of the errors."""
    rules = {name: "sum" for name in SUMS}
    rules.update({name: "max" for name in rows.columns if name.startswith(("max_", "theorem2_max"))
                  or name in ("delta_error", "adverse_max_rank", "adverse_max_attainment_error")})
    rules["min_gap_condition_fails"] = "min"
    rows = rows.assign(
        eta_star_minus_eta_0=rows["eta_star"] - rows["eta_0"],
        sampled_ratio_minus_eta_star=rows["min_ratio_sampled"] - rows["eta_star"],
        extremal_ratio_error=(rows["extremal_ratio"] - rows["eta_star"]).abs(),
    )
    rules.update({"eta_star": "median", "eta_star_minus_eta_0": "min",
                  "sampled_ratio_minus_eta_star": "min", "extremal_ratio_error": "max"})
    table = rows.groupby("n").agg(rules)
    table.insert(0, "instances", rows.groupby("n").size())
    return table.reset_index()


def main() -> None:
    """Run the checks on all synthetic instances and save the aggregate results."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    rng = np.random.default_rng(config.SYNTHETIC_SEED)
    records = []
    for n in config.SYNTHETIC_SIZES:
        records += [check_instance(n, rng, config.SYNTHETIC_PORTFOLIOS)
                    for _ in range(config.SYNTHETIC_INSTANCES)]
        LOGGER.info("finished %d assets", n)
    rows = pd.DataFrame(records)
    table = summarise(rows)
    save_table(table, "exp1_checks_by_size")
    excess = [name for name in rows.columns if name.startswith("max_excess_")]
    save_metrics({
        "instances": int(len(rows)),
        "portfolios": int(rows["portfolios"].sum()),
        "seed": config.SYNTHETIC_SEED,
        **{name: float(rows[name].max()) for name in excess},
        "inequalities_violated": int((rows[excess] > config.INEQUALITY_TOL).sum().sum()),
        "min_eta_star_minus_eta_0": float((rows["eta_star"] - rows["eta_0"]).min()),
        "min_sampled_ratio_minus_eta_star": float(
            (rows["min_ratio_sampled"] - rows["eta_star"]).min()),
        "max_extremal_ratio_error": float((rows["extremal_ratio"] - rows["eta_star"]).abs().max()),
        "max_partition_error": float(rows["delta_error"].max()),
        "condition_holds": int(rows["condition_holds"].sum()),
        "condition_disagreements": int(rows["condition_disagreements"].sum()),
        "max_gap_condition_holds": float(rows["max_gap_condition_holds"].max()),
        "min_gap_condition_fails": float(rows["min_gap_condition_fails"].min()),
        "adverse_matrices": int(rows["condition_holds"].sum()),
        "adverse_admissible": int(rows["adverse_admissible"].sum()),
        "adverse_max_rank": int(rows["adverse_max_rank"].max()),
        "adverse_max_attainment_error": float(rows["adverse_max_attainment_error"].max()),
        "unrestricted_portfolios": int(len(rows) * config.SYNTHETIC_PORTFOLIOS),
        "unrestricted_holds": int(rows["unrestricted_holds"].sum()),
        "unrestricted_disagreements": int(rows["unrestricted_disagreements"].sum()),
        "theorem2_passed": int(rows["theorem2_passed"].sum()),
        "theorem2_failed": int(rows["theorem2_failed"].sum()),
        "theorem2_max_gap_passed": float(rows["theorem2_max_gap_passed"].max()),
        "theorem2_max_gap_failed": float(rows["theorem2_max_gap_failed"].max()),
    }, "exp1_metrics")
    plot_sharp_constant(rows, "exp1_sharp_constant")
    LOGGER.info("saved exp1 results")


if __name__ == "__main__":
    main()
