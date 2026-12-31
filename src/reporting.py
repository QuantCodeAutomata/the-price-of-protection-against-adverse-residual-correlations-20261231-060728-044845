"""Aggregate tables, metrics and figures written to results/."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def save_table(table: pd.DataFrame, name: str) -> Path:
    """Write an aggregate table to results/<name>.csv."""
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / f"{name}.csv"
    table.to_csv(path, index=False, float_format="%.10g")
    return path


def save_metrics(metrics: dict, name: str) -> Path:
    """Write aggregate metrics to results/<name>.json."""
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / f"{name}.json"
    text = json.dumps(metrics, indent=2, allow_nan=False,
                      default=lambda value: value.item())
    path.write_text(text + "\n")
    return path


def plot_counts(counts: pd.DataFrame, decisions: int, name: str) -> Path:
    """Bar chart of the decisions at which each policy meets each requirement (Figure 1).

    Args:
        counts: indexed by required reduction, with one count column per policy.
    """
    labels = {"reallocation": "Reallocation", "towards_index": "Towards the index",
              "gross_tightening": "Gross tightening"}
    positions = np.arange(len(counts))
    width = 0.27
    figure, axis = plt.subplots(figsize=(8, 4.5))
    for k, (column, label) in enumerate(labels.items()):
        bars = axis.bar(positions + (k - 1) * width, counts[column], width, label=label)
        axis.bar_label(bars, fontsize=8)
    axis.set_xticks(positions, [f"{100 * r:.0f}%" for r in counts.index])
    axis.set_xlabel("Required reduction in worst-case variance")
    axis.set_ylabel(f"Decisions meeting it (of {decisions})")
    axis.set_title("How often each policy meets the stress requirement")
    axis.set_ylim(0, decisions * 1.22)
    axis.legend(ncol=3, loc="upper center", frameon=False)
    figure.tight_layout()
    path = RESULTS_DIR / f"{name}.png"
    RESULTS_DIR.mkdir(exist_ok=True)
    figure.savefig(path, dpi=config.FIGURE_DPI)
    plt.close(figure)
    return path
