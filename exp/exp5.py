"""Realised risk after protection and the price of the stress limit under three fitted
models (Section 6.6, Table 4, Table S7)."""

import logging

import numpy as np
import pandas as pd

from src import equity_realised as A
from src.application import Setup, load_study, map_decisions
from src.reporting import save_metrics, save_table

LOGGER = logging.getLogger("exp5")


def _task(setup: Setup, following: np.ndarray | None) -> tuple[list[dict], list[dict]]:
    return A.realised_rows(setup, following)


def main() -> None:
    """Measure realised variance at every decision and save the aggregate results."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    panel, chosen = load_study()
    blocks = map_decisions(_task, panel.returns, chosen)
    by_size = pd.DataFrame([row for block in blocks for row in block[0]])
    by_model = pd.DataFrame([row for block in blocks for row in block[1]])

    models = A.model_table(by_model)
    save_table(models, "exp5_table4_models")
    save_table(A.size_table(by_size), "exp5_table_s7_by_size")
    save_metrics(A.starting_metrics(by_model), "exp5_starting_portfolios")
    save_metrics(A.reference_metrics(by_size), "exp5_reference_model")
    save_metrics(A.compliant_comparison(by_model), "exp5_compliant_comparison")
    LOGGER.info("models\n%s", models.to_string())


if __name__ == "__main__":
    main()
