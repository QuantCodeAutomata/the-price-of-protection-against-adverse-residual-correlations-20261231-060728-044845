"""Four-stock example with fixed signal exposure: comparing the price of protection under
reallocation and gross tightening (Section 5, supplementary S3, Table 1).
"""

import logging

import numpy as np
import pandas as pd

from src import config
from src import policies as P
from src.four_stock import fitted_optimal_t, four_stock_model, portfolio_from_t_g, signal_mandate
from src.mandate import Mandate, critical_basis, gross_path, min_variance
from src.model import StockModel
from src.optimality import verify_condition
from src.reporting import plot_price_curves, save_metrics, save_table
from src.worst_case import distance_L, fitted_variance, worst_case_variance

LOGGER = logging.getLogger("exp2")


def table_row(name: str, x: np.ndarray, x0: np.ndarray, model: StockModel) -> dict:
    """Holdings, gross exposure, both variances and the price of one portfolio."""
    row = {"portfolio": name}
    row.update({f"x{i + 1}": float(value) for i, value in enumerate(x)})
    row.update(gross=float(np.abs(x).sum()), B=fitted_variance(x, model),
               W=worst_case_variance(x, model), price_pct=P.price(x, x0, model))
    return row


def protect(model: StockModel, mandate: Mandate, limit: float) -> tuple[np.ndarray, np.ndarray]:
    """Reallocation and gross-tightening portfolios that meet the stress limit."""
    reallocated = P.reallocation(model, mandate, limit)
    tightened = P.gross_tightening(model, gross_path(model, mandate), limit)
    if reallocated is None or tightened is None:
        raise ValueError("a policy cannot meet the stress limit")
    return reallocated, tightened[0]


def headline(model: StockModel, mandate: Mandate) -> tuple[pd.DataFrame, dict]:
    """Table 1 and the local coefficients and predictions for the 1% reduction."""
    solution = min_variance(model, mandate)
    x0 = solution.x
    W0 = worst_case_variance(x0, model)
    delta = config.FOUR_STOCK_REDUCTION * W0
    limit = W0 - delta
    reallocated, tightened = protect(model, mandate, limit)
    table = pd.DataFrame([table_row("start", x0, x0, model),
                          table_row("reallocation", reallocated, x0, model),
                          table_row("gross_tightening", tightened, x0, model)])
    local = P.local_coefficients(model, mandate, solution, gross_path(model, mandate))
    certificate = verify_condition(reallocated, model, mandate, limit)
    B0 = fitted_variance(x0, model)
    prices = table.set_index("portfolio")["price_pct"]
    metrics = {
        "B_start": B0, "W_start": W0, "stress_limit": limit,
        "price_ratio": float(prices["gross_tightening"] / prices["reallocation"]),
        "M": local.M, "mu": local.mu, "chi": local.chi,
        "predicted_reallocation_price_pct": 100.0 * delta**2 / local.M / B0,
        "predicted_tightening_price_pct": 100.0 * local.mu / local.chi * delta / B0,
        "predicted_multiplier": 2.0 * delta / local.M,
        "computed_multiplier": certificate.nu,
        "optimality_condition_verified": certificate.verified,
        "largest_multiplier_at_start": P.largest_stress_multiplier(model, mandate, x0, local.psi),
    }
    return table, metrics


def largest_reductions(model: StockModel, mandate: Mandate) -> dict:
    """Largest reduction of each policy and the price of each at those levels."""
    x0 = min_variance(model, mandate).x
    W0 = worst_case_variance(x0, model)
    x_path, gross, W_path = P.smallest_stress_on_path(model, gross_path(model, mandate))
    x_same = P.reallocation(model, mandate, W_path)
    x_min, W_min = P.smallest_worst_case(model, mandate, W0)
    t, g = float(x_min[0] + x_min[1]), float(np.abs(x_min).sum())
    beta = float(model.beta @ x_min)
    L, _ = distance_L(x_min, model)
    return {
        "tightening_largest_reduction_pct": 100.0 * (1.0 - W_path / W0),
        "tightening_price_at_largest_pct": P.price(x_path, x0, model),
        "tightening_gross_at_largest": gross,
        "tightening_W_at_largest": W_path,
        "tightening_B_at_largest": fitted_variance(x_path, model),
        "reallocation_price_at_same_reduction_pct": P.price(x_same, x0, model),
        "reallocation_largest_reduction_pct": 100.0 * (1.0 - W_min / W0),
        "reallocation_price_at_largest_pct": P.price(x_min, x0, model),
        "reallocation_t_at_largest": t,
        "reallocation_gross_at_largest": g,
        # Section 5: negative derivative in g along t = (g + 1.7)/3 proves global optimality.
        "g_derivative_at_largest": -15.0 * beta + 4.0 / 3.0 * L,
    }


def added_constraint(model: StockModel) -> tuple[pd.DataFrame, dict]:
    """The variant with x1 + x2 = t0(1.50) added to the mandate."""
    g = config.FOUR_STOCK_GROSS_LIMIT
    t = fitted_optimal_t(g)
    mandate = signal_mandate(t)
    solution = min_variance(model, mandate)
    x0 = solution.x
    W0, B0 = worst_case_variance(x0, model), fitted_variance(x0, model)
    local = P.local_coefficients(model, mandate, solution, gross_path(model, mandate))
    x = portfolio_from_t_g(t, g)
    beta = float(model.beta @ x)
    B_g = -13.5 * beta + 4.0 / 3.0 * float(x[2] - x[3])
    W_g = -13.5 * beta + 2.0 * (g - t + config.FOUR_STOCK_SIGNAL_EXPOSURE)
    rows, slopes = [], {}
    for name, reduction in (("small", config.FOUR_STOCK_SLOPE_REDUCTION),
                            ("headline", config.FOUR_STOCK_REDUCTION)):
        delta = reduction * W0
        for policy, portfolio in zip(("reallocation", "gross_tightening"),
                                     protect(model, mandate, W0 - delta)):
            rows.append(table_row(f"{policy}_{name}", portfolio, x0, model)
                        | {"reduction_pct": 100.0 * reduction})
            slopes[f"{policy}_slope_{name}"] = (fitted_variance(portfolio, model) - B0) / delta
    metrics = {
        "critical_cone_dimension": int(critical_basis(mandate, solution).shape[1]),
        "M": local.M, "B_g": B_g, "W_g": W_g, "linear_price_coefficient": B_g / -W_g,
        "largest_multiplier": P.largest_stress_multiplier(model, mandate, x0, local.psi),
        "max_holding_difference_between_policies": float(max(
            np.abs(np.array([rows[i][f"x{k}"] - rows[i + 1][f"x{k}"] for k in range(1, 5)])).max()
            for i in (0, 2))),
    } | slopes
    return pd.DataFrame(rows), metrics


def price_curves(model: StockModel, mandate: Mandate, largest: float) -> pd.DataFrame:
    """Prices of both policies for reductions up to the largest one of gross tightening."""
    x0 = min_variance(model, mandate).x
    W0 = worst_case_variance(x0, model)
    rows = []
    for reduction in np.linspace(0.0025, largest * 0.999, config.FOUR_STOCK_CURVE_POINTS):
        reallocated, tightened = protect(model, mandate, W0 * (1.0 - reduction))
        rows.append({"reduction_pct": 100.0 * reduction,
                     "reallocation_price_pct": P.price(reallocated, x0, model),
                     "tightening_price_pct": P.price(tightened, x0, model)})
    return pd.DataFrame(rows)


def main() -> None:
    """Run the four-stock example and save its tables, metrics and figure."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    model, mandate = four_stock_model(), signal_mandate()
    table, metrics = headline(model, mandate)
    save_table(table, "exp2_table1")
    metrics.update(largest_reductions(model, mandate))
    save_metrics(metrics, "exp2_metrics")
    variant_table, variant = added_constraint(model)
    save_table(variant_table, "exp2_added_constraint")
    save_metrics(variant, "exp2_added_constraint_metrics")
    curves = price_curves(model, mandate, metrics["tightening_largest_reduction_pct"] / 100.0)
    plot_price_curves(curves, "exp2_price_curves")
    LOGGER.info("\n%s\n%s\n%s", table.to_string(), metrics, variant)


if __name__ == "__main__":
    main()
