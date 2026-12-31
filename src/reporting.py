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


def plot_sharp_constant(rows: pd.DataFrame, name: str) -> Path:
    """Infimum of H/L^2 attained and sampled against eta_* on the synthetic instances.

    Args:
        rows: one row per instance with eta_0, eta_star, extremal_ratio and
            min_ratio_sampled.
    """
    order = rows.sort_values("eta_star").reset_index(drop=True)
    positions = np.arange(len(order))
    figure, axis = plt.subplots(figsize=(8, 4.5))
    axis.plot(positions, order["eta_star"], color="black", label=r"$\eta_*$")
    axis.plot(positions, order["eta_0"], "--", color="grey", label=r"$\eta_0$")
    axis.scatter(positions, order["extremal_ratio"], s=14, label="H/L² at the extremal portfolio")
    axis.scatter(positions, order["min_ratio_sampled"], s=14, marker="x",
                 label="smallest H/L² sampled")
    axis.set_xlabel("Synthetic instance, ordered by the sharp constant")
    axis.set_ylabel("H(x) / L(x)²")
    axis.set_title("Sharp constant of the lower bound (Theorem 1)")
    axis.legend(frameon=False)
    figure.tight_layout()
    path = RESULTS_DIR / f"{name}.png"
    RESULTS_DIR.mkdir(exist_ok=True)
    figure.savefig(path, dpi=config.FIGURE_DPI)
    plt.close(figure)
    return path


def plot_price_curves(curves: pd.DataFrame, name: str) -> Path:
    """Price of each policy against the required reduction of worst-case variance.

    Args:
        curves: one row per required reduction with reduction_pct,
            reallocation_price_pct and tightening_price_pct.
    """
    figure, axis = plt.subplots(figsize=(7, 4.5))
    axis.semilogy(curves["reduction_pct"], curves["reallocation_price_pct"],
                  label="reallocation")
    axis.semilogy(curves["reduction_pct"], curves["tightening_price_pct"], "--",
                  label="gross tightening")
    axis.set_xlabel("Required reduction of worst-case variance, %")
    axis.set_ylabel("Price, % of fitted variance (log scale)")
    axis.set_title("Four-stock example: price of protection (Section 5)")
    axis.legend(frameon=False)
    figure.tight_layout()
    path = RESULTS_DIR / f"{name}.png"
    RESULTS_DIR.mkdir(exist_ok=True)
    figure.savefig(path, dpi=config.FIGURE_DPI)
    plt.close(figure)
    return path
