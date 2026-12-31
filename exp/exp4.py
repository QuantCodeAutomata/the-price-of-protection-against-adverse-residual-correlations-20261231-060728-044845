"""Accuracy of the weighted-median bound, feasibility screening, verification of the
optimality condition and leading-term predictions of small-reduction prices
(Sections 6.4-6.5, Table 3, Tables S2, S3, S5 and S6)."""

import logging

import numpy as np
import pandas as pd

from src import equity_accuracy as A
from src.application import Setup, load_study, map_decisions
from src.reporting import save_metrics, save_table

LOGGER = logging.getLogger("exp4")


def _task(setup: Setup, following: np.ndarray | None) -> tuple[dict, list, list, list]:
    return (A.bound_accuracy(setup), A.screening_rows(setup), A.optimality_rows(setup),
            A.small_reduction_rows(setup))


def main() -> None:
    """Run the four analyses at every decision and save the aggregate results."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    panel, chosen = load_study()
    blocks = map_decisions(_task, panel.returns, chosen)
    accuracy = pd.DataFrame([block[0] for block in blocks])
    screening, optimality, small = (
        pd.DataFrame([row for block in blocks for row in block[k]]) for k in (1, 2, 3))

    save_metrics(A.accuracy_metrics(accuracy), "exp4_bound_accuracy")
    save_table(A.screening_table(screening), "exp4_table_s3_screening")
    conditions = A.optimality_table(optimality)
    save_table(conditions, "exp4_table_s5_optimality")
    save_table(A.small_reduction_table(small), "exp4_table3_small_reductions")
    save_metrics(A.small_reduction_metrics(small), "exp4_small_reduction_metrics")
    LOGGER.info("optimality\n%s", conditions.to_string())


if __name__ == "__main__":
    main()
