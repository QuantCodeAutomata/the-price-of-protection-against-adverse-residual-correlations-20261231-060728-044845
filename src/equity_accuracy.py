"""Accuracy of the bound, screening, optimality and small reductions (Sections 6.4-6.5)."""

import numpy as np
import pandas as pd

from src import config
from src import policies as P
from src.application import Setup, path_of
from src.mandate import PathPoint, min_variance
from src.model import StockModel, covariance_model, shrinkage_intensity
from src.optimality import verify_condition
from src.worst_case import bound_U, sharp_constant, tie_test, worst_case_variance

REFERENCE = "reference"


def fitted_models(setup: Setup) -> dict[str, StockModel]:
    """The reference, estimated-shrinkage and sample models of a decision (Section S4.3)."""
    return {
        REFERENCE: setup.model,
        "estimated_shrinkage": covariance_model(setup.fit, shrinkage_intensity(setup.fit)),
        "sample": covariance_model(setup.fit, 0.0),
    }


def bound_accuracy(setup: Setup) -> dict:
    """eta_*, the excess of U over W at x0 and the test of Proposition 1."""
    x0 = setup.solution.x
    eta_star, eta_0, _ = sharp_constant(setup.model.w)
    excess = bound_U(x0, setup.model) / setup.W0 - 1.0
    return {
        "eta_star": eta_star,
        "eta_0": eta_0,
        "excess_U_pct": 100.0 * excess,
        "proposition_1_equal": tie_test(x0, setup.model).equal,
    }


def screening_rows(setup: Setup) -> list[dict]:
    """Which of min U and min J (eq. 23) decides each requirement."""
    model, mandate = setup.model, setup.mandate
    eta_0 = sharp_constant(model.w)[1]
    min_U = P.minimum_of_bound(model, mandate, 1.0, setup.W0)
    min_J = P.minimum_of_bound(model, mandate, eta_0, setup.W0)
    min_W = P.smallest_worst_case(model, mandate, setup.W0)[1]
    rows = []
    for reduction in config.REQUIRED_REDUCTIONS:
        limit = (1.0 - reduction) * setup.W0
        can_meet = limit * (1.0 + config.STRESS_REL_TOL) >= min_U
        cannot_meet = limit * (1.0 + config.STRESS_REL_TOL) < min_J
        rows.append({
            "requirement": reduction,
            "met_by_min_U": can_meet,
            "excluded_by_min_J": cannot_meet,
            "undecided": not (can_meet or cannot_meet),
            "met_by_exact_minimum": limit * (1.0 + config.STRESS_REL_TOL) >= min_W,
        })
    return rows


def _verify(setup: Setup, name: str, model: StockModel, reduction: float) -> dict | None:
    """Theorem 2 test of one model and requirement; None when the limit cannot be met.

    The stress limit is that of the reference starting portfolio; each price is
    measured against the model's own starting portfolio.
    """
    limit = (1.0 - reduction) * setup.W0
    exact = P.reallocation(model, setup.mandate, limit)
    if exact is None:
        return None
    start = setup.solution.x if name == REFERENCE else min_variance(model, setup.mandate).x
    bound = P.bound_reallocation(model, setup.mandate, limit)
    if bound is None:
        return {"model": name, "requirement": reduction, "verified": False}
    certificate = verify_condition(bound, model, setup.mandate, limit)
    return {
        "model": name,
        "requirement": reduction,
        "verified": certificate.verified,
        "price_difference_pp": abs(
            P.price(certificate.x, start, model) - P.price(exact, start, model)),
        "ties": certificate.ties,
        "rho": certificate.rho,
        "stationarity": certificate.stationarity,
        "balance": certificate.balance,
        "stress_residual": certificate.stress_residual,
    }


def optimality_rows(setup: Setup) -> list[dict]:
    """The test at the headline reduction under the three fitted models (Table S5), and
    at the other required reductions under the reference model (Table S2)."""
    cases = [(name, model, config.HEADLINE_REDUCTION)
             for name, model in fitted_models(setup).items()]
    cases += [(REFERENCE, setup.model, reduction) for reduction in config.REQUIRED_REDUCTIONS
              if reduction != config.HEADLINE_REDUCTION]
    rows = [_verify(setup, *case) for case in cases]
    return [row for row in rows if row is not None]


def _predicted_ratio(setup: Setup, coefficients: P.LocalCoefficients, reduction: float,
                     binding: bool) -> float:
    """kappa / r0 with a binding limit, the constant of eq. 33 with a slack one."""
    if binding:
        return coefficients.mu * coefficients.M / (coefficients.chi * setup.W0 * reduction)
    u_G = coefficients.u_G
    return float(coefficients.M * (u_G @ setup.model.V @ u_G) / coefficients.chi**2)


def small_reduction_rows(setup: Setup) -> list[dict]:
    """Leading-term predictions against solved prices for small reductions (Table 3)."""
    model, mandate, x0 = setup.model, setup.mandate, setup.solution.x
    path: list[PathPoint] = path_of(setup)
    coefficients = P.local_coefficients(model, mandate, setup.solution, path)
    binding = setup.solution.binding and coefficients.mu > 0
    step = config.SLOPE_STEP
    stepped = worst_case_variance(x0 + step * coefficients.u_G, model)
    slope = (setup.W0 - stepped) / step
    rows = []
    for reduction in config.SMALL_REDUCTIONS:
        limit = (1.0 - reduction) * setup.W0
        reallocated = P.reallocation(model, mandate, limit)
        tightened = P.gross_tightening(model, path, limit)
        if reallocated is None or tightened is None:
            raise ValueError(f"{setup.decision.date:%Y-%m-%d}: small reduction not attainable")
        price_R = P.price(reallocated, x0, model)
        price_G = P.price(tightened[0], x0, model)
        solved = price_G / price_R
        predicted = _predicted_ratio(setup, coefficients, reduction, binding)
        errors = [abs(worst_case_variance(x, model) / limit - 1.0)
                  for x in (reallocated, tightened[0])]
        rows.append({
            "gross_limit": "binding" if binding else "slack",
            "reduction": reduction,
            "price_reallocation": price_R,
            "price_tightening": price_G,
            "predicted_ratio": predicted,
            "solved_ratio": solved,
            "error_pct": 100.0 * abs(predicted / solved - 1.0),
            "kappa": predicted * reduction if binding else np.nan,
            "slope_check": slope / coefficients.chi,
            "stress_error": max(errors),
        })
    return rows


def accuracy_metrics(accuracy: pd.DataFrame) -> dict:
    """Summary of the bound at the starting portfolios (Section 6.4)."""
    return {
        "decisions": int(len(accuracy)),
        "median_eta_star": float(accuracy["eta_star"].median()),
        "min_eta_star": float(accuracy["eta_star"].min()),
        "median_excess_U_pct": float(accuracy["excess_U_pct"].median()),
        "max_excess_U_pct": float(accuracy["excess_U_pct"].max()),
        "coincidences_proposition_1": int(accuracy["proposition_1_equal"].sum()),
        "coincidences_numerical": int(
            (accuracy["excess_U_pct"].abs() <= 100.0 * config.STRESS_REL_TOL).sum()),
        "disagreements_proposition_1_numerical": int(
            (accuracy["proposition_1_equal"]
             != (accuracy["excess_U_pct"].abs() <= 100.0 * config.STRESS_REL_TOL)).sum()),
    }


def screening_table(rows: pd.DataFrame) -> pd.DataFrame:
    """Decisions settled by each bound (Table S3)."""
    grouped = rows.groupby("requirement")
    table = grouped[["met_by_min_U", "excluded_by_min_J", "undecided",
                     "met_by_exact_minimum"]].sum()
    table["bound_contradicts_exact"] = grouped.apply(
        lambda g: ((g["met_by_min_U"] & ~g["met_by_exact_minimum"])
                   | (g["excluded_by_min_J"] & g["met_by_exact_minimum"])).sum(),
        include_groups=False)
    return table.reset_index()


def optimality_table(rows: pd.DataFrame) -> pd.DataFrame:
    """Verification of the optimality condition by fitted model and requirement."""
    table = []
    for (name, reduction), group in rows.groupby(["model", "requirement"], sort=False):
        certified = group[group["verified"]]
        table.append({
            "model": name,
            "requirement": reduction,
            "requirement_met": int(len(group)),
            "condition_verified": int(group["verified"].sum()),
            "max_price_difference_pp": float(certified["price_difference_pp"].max()),
            "min_ties": int(certified["ties"].min()),
            "median_ties": float(certified["ties"].median()),
            "max_ties": int(certified["ties"].max()),
            "min_rho": float(certified["rho"].min()),
            "max_stationarity_residual": float(certified["stationarity"].max()),
            "max_balance_residual": float(certified["balance"].max()),
            "max_stress_residual": float(certified["stress_residual"].max()),
        })
    return pd.DataFrame(table)


def small_reduction_table(rows: pd.DataFrame) -> pd.DataFrame:
    """Median prices, ratios and errors by gross-limit case and reduction (Tables 3, S6)."""
    table = []
    for (case, reduction), group in rows.groupby(["gross_limit", "reduction"], sort=False):
        table.append({
            "gross_limit": case,
            "reduction": reduction,
            "decisions": int(len(group)),
            "median_price_reallocation_pct": float(group["price_reallocation"].median()),
            "median_price_tightening_pct": float(group["price_tightening"].median()),
            "median_predicted_ratio": float(group["predicted_ratio"].median()),
            "median_solved_ratio": float(group["solved_ratio"].median()),
            "median_error_pct": float(group["error_pct"].median()),
            "p90_error_pct": float(group["error_pct"].quantile(0.9)),
            "error_below_1pct": int((group["error_pct"] < 1.0).sum()),
            "error_above_10pct": int((group["error_pct"] > 10.0).sum()),
        })
    return pd.DataFrame(table)


def small_reduction_metrics(rows: pd.DataFrame) -> dict:
    """kappa, the slack constant, price scaling between the reductions and accuracy."""
    large, small = config.SMALL_REDUCTIONS
    first = rows[rows["reduction"] == large].reset_index(drop=True)
    second = rows[rows["reduction"] == small].reset_index(drop=True)
    metrics = {
        "binding_decisions": int((first["gross_limit"] == "binding").sum()),
        "slack_decisions": int((first["gross_limit"] == "slack").sum()),
        "median_kappa_binding": float(first["kappa"].median()),
        "median_slope_check": float(rows["slope_check"].median()),
        "max_abs_slope_check_error": float((rows["slope_check"] - 1.0).abs().max()),
        "max_relative_stress_error": float(rows["stress_error"].max()),
    }
    for case in ("binding", "slack"):
        mask = first["gross_limit"] == case
        for policy in ("tightening", "reallocation"):
            column = f"price_{policy}"
            metrics[f"median_{policy}_price_scaling_{case}"] = float(
                (second.loc[mask, column] / first.loc[mask, column]).median())
    return metrics
