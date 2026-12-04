"""Core analysis and verification routines for the Pasta & Co. Draft 2 appendix."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import poisson


BREADS = ("Rustic", "Demi", "Como")
WEEKDAYS = (
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
)
SERVICE_TARGETS = (0.80, 0.90, 0.95)
REQUIRED_COLUMNS = {
    "date",
    "weekday",
    "bread",
    "current_order",
    "waste",
    "estimated_sales",
    "wholesale_cost",
}


@dataclass(frozen=True)
class ModelFits:
    pooled: dict[str, float]
    weekday: dict[tuple[str, str], float]
    weekday_fallback: dict[tuple[str, str], bool]


def load_and_validate_dataset(path: Path | str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the historical CSV, enforce its accounting rules, and return an audit."""
    path = Path(path)
    df = pd.read_csv(path, parse_dates=["date"])
    missing = REQUIRED_COLUMNS.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if df[list(REQUIRED_COLUMNS)].isna().any().any():
        raise ValueError("Required fields contain missing values")
    if set(df["bread"]) != set(BREADS):
        raise ValueError(f"Expected breads {BREADS}; found {sorted(df['bread'].unique())}")
    if df.duplicated(["date", "bread"]).any():
        raise ValueError("Duplicate date/bread rows found")
    if (df["date"].dt.day_name() != df["weekday"]).any():
        raise ValueError("At least one weekday label does not match its date")
    if (df[["current_order", "waste", "estimated_sales", "wholesale_cost"]] < 0).any().any():
        raise ValueError("Orders, sales, waste, and costs must be nonnegative")
    if not (df["estimated_sales"] + df["waste"] == df["current_order"]).all():
        raise ValueError("The identity sales + waste = current order does not hold")

    dates = pd.Index(sorted(df["date"].unique()))
    expected_rows = len(dates) * len(BREADS)
    if len(df) != expected_rows:
        raise ValueError("The dataset is not a complete date-by-bread panel")
    expected_dates = pd.date_range(dates.min(), dates.max(), freq="D")
    if not dates.equals(pd.Index(expected_dates)):
        raise ValueError("The dates are not a continuous daily sequence")

    for bread, group in df.groupby("bread"):
        if group["current_order"].nunique() != 1:
            raise ValueError(f"Current order is not constant for {bread}")
        if group["wholesale_cost"].nunique() != 1:
            raise ValueError(f"Wholesale cost is not constant for {bread}")

    audit_values = [
        ("source_file", path.name),
        ("first_date", pd.Timestamp(dates.min()).date().isoformat()),
        ("last_date", pd.Timestamp(dates.max()).date().isoformat()),
        ("unique_dates", len(dates)),
        ("bread_day_rows", len(df)),
        ("bread_types", df["bread"].nunique()),
        ("duplicate_date_bread_rows", int(df.duplicated(["date", "bread"]).sum())),
        ("missing_required_values", int(df[list(REQUIRED_COLUMNS)].isna().sum().sum())),
        ("accounting_identity_violations", int((df["estimated_sales"] + df["waste"] != df["current_order"]).sum())),
        ("weekday_label_violations", int((df["date"].dt.day_name() != df["weekday"]).sum())),
        ("total_recorded_waste", int(df["waste"].sum())),
    ]
    audit = pd.DataFrame(audit_values, columns=["metric", "value"])
    return df.sort_values(["date", "bread"]).reset_index(drop=True), audit


def chronological_split(
    df: pd.DataFrame, train_fraction: float = 0.70
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    """Split whole dates chronologically so no future record enters training."""
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be strictly between zero and one")
    dates = np.sort(df["date"].unique())
    cutoff = pd.Timestamp(dates[int(train_fraction * len(dates))])
    train = df[df["date"] < cutoff].copy()
    test = df[df["date"] >= cutoff].copy()
    if train.empty or test.empty or train["date"].max() >= test["date"].min():
        raise ValueError("Invalid chronological split")
    return train, test, cutoff


def fit_censored_poisson(group: pd.DataFrame) -> float:
    """Estimate a Poisson mean from exact sales and right-censored sellouts."""
    if group.empty:
        return np.nan
    q = group["current_order"].to_numpy(dtype=int)
    sales = group["estimated_sales"].to_numpy(dtype=int)
    exact = group["waste"].to_numpy(dtype=int) > 0
    if not exact.any():
        return np.nan
    if exact.all():
        return float(sales.mean())

    def negative_log_likelihood(lam: float) -> float:
        exact_part = poisson.logpmf(sales[exact], mu=lam).sum()
        censored_part = poisson.logsf(q[~exact] - 1, mu=lam).sum()
        return -float(exact_part + censored_part)

    upper = max(25.0, 5.0 * float(q.max()))
    for _ in range(8):
        result = minimize_scalar(
            negative_log_likelihood,
            bounds=(1e-8, upper),
            method="bounded",
            options={"xatol": 1e-11},
        )
        if not result.success:
            return np.nan
        if result.x < 0.90 * upper:
            return float(result.x)
        upper *= 2.0
    return np.nan


def fit_models(train: pd.DataFrame) -> ModelFits:
    """Fit three pooled and twenty-one weekday censored-Poisson models."""
    pooled = {
        bread: fit_censored_poisson(train[train["bread"] == bread])
        for bread in BREADS
    }
    if not all(np.isfinite(value) for value in pooled.values()):
        raise ValueError("At least one pooled demand model is not identified")

    weekday: dict[tuple[str, str], float] = {}
    fallback: dict[tuple[str, str], bool] = {}
    for bread in BREADS:
        for day in WEEKDAYS:
            group = train[(train["bread"] == bread) & (train["weekday"] == day)]
            estimate = fit_censored_poisson(group)
            used_fallback = not np.isfinite(estimate)
            weekday[(bread, day)] = pooled[bread] if used_fallback else estimate
            fallback[(bread, day)] = used_fallback
    return ModelFits(pooled=pooled, weekday=weekday, weekday_fallback=fallback)


def fitted_lambdas_table(train: pd.DataFrame, fits: ModelFits) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for bread in BREADS:
        rows.append(
            {
                "model": "pooled",
                "bread": bread,
                "weekday": "All",
                "n_training_rows": int((train["bread"] == bread).sum()),
                "lambda_hat": fits.pooled[bread],
                "used_pooled_fallback": False,
            }
        )
        for day in WEEKDAYS:
            rows.append(
                {
                    "model": "weekday",
                    "bread": bread,
                    "weekday": day,
                    "n_training_rows": int(
                        ((train["bread"] == bread) & (train["weekday"] == day)).sum()
                    ),
                    "lambda_hat": fits.weekday[(bread, day)],
                    "used_pooled_fallback": fits.weekday_fallback[(bread, day)],
                }
            )
    return pd.DataFrame(rows)


def score_observations(group: pd.DataFrame, lambdas: np.ndarray | float) -> np.ndarray:
    """Return observed-data log scores for exact and censored records."""
    q = group["current_order"].to_numpy(dtype=int)
    sales = group["estimated_sales"].to_numpy(dtype=int)
    exact = group["waste"].to_numpy(dtype=int) > 0
    return np.where(
        exact,
        poisson.logpmf(sales, mu=lambdas),
        poisson.logsf(q - 1, mu=lambdas),
    )


def validation_table(test: pd.DataFrame, fits: ModelFits) -> pd.DataFrame:
    rows = []
    for bread in BREADS:
        group = test[test["bread"] == bread].copy()
        pooled_lambda = fits.pooled[bread]
        weekday_lambdas = np.array(
            [fits.weekday[(bread, day)] for day in group["weekday"]], dtype=float
        )
        q = group["current_order"].to_numpy(dtype=int)
        rows.append(
            {
                "bread": bread,
                "test_days": len(group),
                "pooled_lambda": pooled_lambda,
                "mean_log_score_pooled": float(score_observations(group, pooled_lambda).mean()),
                "mean_log_score_weekday": float(score_observations(group, weekday_lambdas).mean()),
                "observed_sellout_fraction": float(group["waste"].eq(0).mean()),
                "predicted_sellout_pooled": float(poisson.sf(q - 1, pooled_lambda).mean()),
                "predicted_sellout_weekday": float(poisson.sf(q - 1, weekday_lambdas).mean()),
            }
        )
    return pd.DataFrame(rows)


def minimum_service_order(lam: float, target: float) -> int:
    """Smallest integer q satisfying P(Poisson(lam) <= q) >= target."""
    q = int(poisson.ppf(target, mu=lam))
    if poisson.cdf(q, mu=lam) + 1e-12 < target:
        raise ArithmeticError("Poisson quantile failed the service constraint")
    if q > 0 and poisson.cdf(q - 1, mu=lam) >= target + 1e-12:
        raise ArithmeticError("Poisson quantile is not the smallest feasible order")
    return q


def order_schedules(fits: ModelFits) -> pd.DataFrame:
    rows = []
    for target in SERVICE_TARGETS:
        for bread in BREADS:
            fixed_order = minimum_service_order(fits.pooled[bread], target)
            for day in WEEKDAYS:
                weekday_lambda = fits.weekday[(bread, day)]
                rows.append(
                    {
                        "service_target": target,
                        "bread": bread,
                        "weekday": day,
                        "fixed_order": fixed_order,
                        "weekday_order": minimum_service_order(weekday_lambda, target),
                        "pooled_lambda": fits.pooled[bread],
                        "weekday_lambda": weekday_lambda,
                        "used_pooled_fallback": fits.weekday_fallback[(bread, day)],
                    }
                )
    return pd.DataFrame(rows)


def expected_waste_unmet(
    order: np.ndarray | int, lam: np.ndarray | float
) -> tuple[np.ndarray, np.ndarray]:
    """Closed-form E[(Q-D)+] and E[(D-Q)+] for Poisson demand."""
    q = np.asarray(order, dtype=int)
    mean = np.asarray(lam, dtype=float)
    waste = q * poisson.cdf(q - 1, mean) - mean * poisson.cdf(q - 2, mean)
    unmet = mean * poisson.sf(q - 1, mean) - q * poisson.sf(q, mean)
    return np.asarray(waste), np.asarray(unmet)


def _policy_order_matrix(
    policy: str,
    target: float,
    schedules: pd.DataFrame,
    current_orders: dict[str, int],
) -> np.ndarray:
    matrix = np.zeros((len(BREADS), len(WEEKDAYS)), dtype=int)
    selected = schedules[schedules["service_target"] == target]
    for bread_index, bread in enumerate(BREADS):
        for day_index, day in enumerate(WEEKDAYS):
            if policy == "Current":
                q = current_orders[bread]
            else:
                row = selected[(selected["bread"] == bread) & (selected["weekday"] == day)].iloc[0]
                q = row["fixed_order"] if policy == "Fixed" else row["weekday_order"]
            matrix[bread_index, day_index] = int(q)
    return matrix


def analytic_policy_comparison(
    fits: ModelFits,
    schedules: pd.DataFrame,
    current_orders: dict[str, int],
    costs: dict[str, float],
) -> pd.DataFrame:
    """Compute exact expectations under the fitted weekday distributions."""
    lambdas = np.array(
        [[fits.weekday[(bread, day)] for day in WEEKDAYS] for bread in BREADS]
    )
    cost_matrix = np.array([[costs[bread]] * len(WEEKDAYS) for bread in BREADS])
    total_expected_demand = float(lambdas.sum())
    rows = []
    for target in SERVICE_TARGETS:
        for policy in ("Current", "Fixed", "Weekday"):
            q = _policy_order_matrix(policy, target, schedules, current_orders)
            waste, unmet = expected_waste_unmet(q, lambdas)
            rows.append(
                {
                    "service_target": target,
                    "policy": policy,
                    "avg_weekly_waste": float(waste.sum()),
                    "avg_weekly_unmet": float(unmet.sum()),
                    "full_demand_service_pct": float(poisson.cdf(q, lambdas).mean() * 100),
                    "fill_rate_pct": float((total_expected_demand - unmet.sum()) / total_expected_demand * 100),
                    "avg_weekly_waste_cost": float((waste * cost_matrix).sum()),
                    "evaluation": "analytic expectation under training weekday fits",
                }
            )
    return pd.DataFrame(rows)


def monte_carlo_policy_comparison(
    fits: ModelFits,
    schedules: pd.DataFrame,
    current_orders: dict[str, int],
    costs: dict[str, float],
    n_weeks: int = 20_000,
    seed: int = 3812026,
) -> pd.DataFrame:
    """Compare all policies on shared simulated weeks from weekday demand fits."""
    if n_weeks < 1:
        raise ValueError("n_weeks must be positive")
    rng = np.random.default_rng(seed)
    lambdas = np.array(
        [[fits.weekday[(bread, day)] for day in WEEKDAYS] for bread in BREADS]
    )
    demand = rng.poisson(lam=lambdas, size=(n_weeks,) + lambdas.shape)
    cost_matrix = np.array([[costs[bread]] * len(WEEKDAYS) for bread in BREADS])
    rows = []
    for target in SERVICE_TARGETS:
        for policy in ("Current", "Fixed", "Weekday"):
            q = _policy_order_matrix(policy, target, schedules, current_orders)
            waste = np.maximum(q - demand, 0)
            unmet = np.maximum(demand - q, 0)
            weekly_waste = waste.sum(axis=(1, 2))
            weekly_unmet = unmet.sum(axis=(1, 2))
            weekly_cost = (waste * cost_matrix).sum(axis=(1, 2))
            weekly_service = (demand <= q).mean(axis=(1, 2)) * 100
            weekly_fill = np.divide(
                demand.sum(axis=(1, 2)) - weekly_unmet,
                demand.sum(axis=(1, 2)),
                out=np.ones(n_weeks, dtype=float),
                where=demand.sum(axis=(1, 2)) > 0,
            ) * 100
            rows.append(
                {
                    "service_target": target,
                    "policy": policy,
                    "simulated_weeks": n_weeks,
                    "seed": seed,
                    "avg_weekly_waste": float(weekly_waste.mean()),
                    "avg_weekly_waste_se": float(weekly_waste.std(ddof=1) / np.sqrt(n_weeks)),
                    "avg_weekly_unmet": float(weekly_unmet.mean()),
                    "avg_weekly_unmet_se": float(weekly_unmet.std(ddof=1) / np.sqrt(n_weeks)),
                    "full_demand_service_pct": float((demand <= q).mean() * 100),
                    "full_demand_service_pct_se": float(weekly_service.std(ddof=1) / np.sqrt(n_weeks)),
                    "fill_rate_pct": float((demand.sum() - unmet.sum()) / demand.sum() * 100),
                    "fill_rate_pct_se": float(weekly_fill.std(ddof=1) / np.sqrt(n_weeks)),
                    "avg_weekly_waste_cost": float(weekly_cost.mean()),
                    "avg_weekly_waste_cost_se": float(weekly_cost.std(ddof=1) / np.sqrt(n_weeks)),
                    "evaluation": "Monte Carlo under training weekday fits",
                }
            )
    return pd.DataFrame(rows)


def bootstrap_sensitivity(
    train: pd.DataFrame,
    fits: ModelFits,
    n_resamples: int = 200,
    seed: int = 3812026,
) -> pd.DataFrame:
    """Bootstrap pooled demand means and implied service-level orders."""
    if n_resamples < 2:
        raise ValueError("n_resamples must be at least two")
    rng = np.random.default_rng(seed)
    rows = []
    for bread in BREADS:
        group = train[train["bread"] == bread].reset_index(drop=True)
        estimates = []
        for _ in range(n_resamples):
            indices = rng.integers(0, len(group), len(group))
            estimate = fit_censored_poisson(group.iloc[indices])
            if np.isfinite(estimate):
                estimates.append(estimate)
        if len(estimates) < 2:
            raise ValueError(f"Too few finite bootstrap estimates for {bread}")
        low, high = np.percentile(estimates, [2.5, 97.5])
        for target in SERVICE_TARGETS:
            rows.append(
                {
                    "bread": bread,
                    "service_target": target,
                    "bootstrap_resamples_requested": n_resamples,
                    "bootstrap_resamples_finite": len(estimates),
                    "lambda_hat": fits.pooled[bread],
                    "lambda_ci_low": float(low),
                    "lambda_ci_high": float(high),
                    "order_at_low_lambda": minimum_service_order(float(low), target),
                    "order_at_estimated_lambda": minimum_service_order(fits.pooled[bread], target),
                    "order_at_high_lambda": minimum_service_order(float(high), target),
                }
            )
    return pd.DataFrame(rows)


def paper_claim_verification(
    audit: pd.DataFrame,
    train: pd.DataFrame,
    test: pd.DataFrame,
    fits: ModelFits,
    validation: pd.DataFrame,
    schedules: pd.DataFrame,
    simulation: pd.DataFrame,
    sensitivity: pd.DataFrame,
    df: pd.DataFrame,
) -> pd.DataFrame:
    """Compare the December PDF's numeric claims with the current CSV analysis."""
    rows: list[dict[str, object]] = []

    def add(
        section: str,
        claim: str,
        paper_value: float,
        computed_value: float,
        tolerance: float = 0.0,
        note: str = "",
    ) -> None:
        difference = float(computed_value - paper_value)
        rows.append(
            {
                "paper_section": section,
                "claim": claim,
                "paper_value": paper_value,
                "computed_value": computed_value,
                "difference": difference,
                "tolerance": tolerance,
                "status": "PASS" if abs(difference) <= tolerance else "FAIL",
                "note": note,
            }
        )

    actual_dates = int(df["date"].nunique())
    add("2.2", "date count", 245, actual_dates)
    add("5.1", "total waste", 472, int(df["waste"].sum()))
    for bread, paper_value in {"Rustic": 153, "Demi": 239, "Como": 80}.items():
        add("5.1", f"{bread} waste", paper_value, int(df.loc[df["bread"] == bread, "waste"].sum()))

    add("4.2", "training dates", 128, train["date"].nunique())
    add("4.2", "test dates", 55, test["date"].nunique())
    add("4.2", "test bread-day observations", 165, len(test))

    paper_lambdas = {"Rustic": 3.106, "Demi": 8.348, "Como": 1.002}
    paper_fixed = {"Rustic": 5, "Demi": 11, "Como": 2}
    selected_80 = schedules[schedules["service_target"] == 0.80]
    for bread in BREADS:
        add("Table 3", f"{bread} pooled lambda", paper_lambdas[bread], fits.pooled[bread], tolerance=0.0005)
        computed_order = int(selected_80.loc[selected_80["bread"] == bread, "fixed_order"].iloc[0])
        add("Table 3", f"{bread} fixed 80% order", paper_fixed[bread], computed_order)

    paper_validation = {
        "Rustic": (69.1, 60.0, -0.997, -0.910),
        "Demi": (65.5, 59.4, -1.199, -1.160),
        "Como": (72.7, 63.3, -0.606, -0.559),
    }
    for bread, expected in paper_validation.items():
        row = validation[validation["bread"] == bread].iloc[0]
        computed = (
            row["observed_sellout_fraction"] * 100,
            row["predicted_sellout_pooled"] * 100,
            row["mean_log_score_pooled"],
            row["mean_log_score_weekday"],
        )
        labels = ("observed sellouts pct", "fixed prediction pct", "fixed log score", "weekday log score")
        tolerances = (0.05, 0.05, 0.0005, 0.0005)
        for label, paper_value, computed_value, tolerance in zip(labels, expected, computed, tolerances):
            add("Table 4", f"{bread} {label}", paper_value, computed_value, tolerance)

    paper_schedule = {
        "Rustic": dict(zip(WEEKDAYS, (5, 5, 3, 6, 5, 4, 5))),
        "Demi": dict(zip(WEEKDAYS, (10, 11, 11, 12, 11, 12, 9))),
        "Como": dict(zip(WEEKDAYS, (1, 1, 2, 2, 3, 2, 1))),
    }
    for bread in BREADS:
        for day in WEEKDAYS:
            computed_order = int(
                selected_80.loc[
                    (selected_80["bread"] == bread) & (selected_80["weekday"] == day),
                    "weekday_order",
                ].iloc[0]
            )
            add("Table 5", f"{bread} {day} 80% order", paper_schedule[bread][day], computed_order)

    paper_simulation = {
        (0.80, "Current"): (13.86, 19.20, 61.1, 78.5, 26.54),
        (0.80, "Fixed"): (41.98, 5.32, 86.9, 94.0, 80.46),
        (0.80, "Weekday"): (37.08, 5.42, 85.8, 93.9, 68.08),
        (0.90, "Current"): (13.86, 19.20, 61.1, 78.5, 26.54),
        (0.90, "Fixed"): (47.90, 4.24, 88.8, 95.3, 86.20),
        (0.90, "Weekday"): (55.98, 2.32, 93.7, 97.4, 108.36),
        (0.95, "Current"): (13.86, 19.20, 61.1, 78.5, 26.54),
        (0.95, "Fixed"): (66.56, 1.90, 94.9, 97.9, 129.00),
        (0.95, "Weekday"): (70.81, 1.15, 96.6, 98.7, 132.10),
    }
    metric_specs = (
        ("avg_weekly_waste", "waste/wk"),
        ("avg_weekly_unmet", "unmet/wk"),
        ("full_demand_service_pct", "service pct"),
        ("fill_rate_pct", "fill rate pct"),
        ("avg_weekly_waste_cost", "waste cost/wk"),
    )
    for key, paper_values in paper_simulation.items():
        target, policy = key
        row = simulation[
            np.isclose(simulation["service_target"], target) & (simulation["policy"] == policy)
        ].iloc[0]
        for (metric, label), paper_value in zip(metric_specs, paper_values):
            se_column = f"{metric}_se"
            tolerance = max(0.05, 3.0 * float(row[se_column]))
            add("Table 6", f"{target:.0%} {policy} {label}", paper_value, float(row[metric]), tolerance,
                note="Tolerance is the larger of rounding allowance and three Monte Carlo standard errors.")

    paper_sensitivity = {
        "Rustic": (3.106, 2.836, 3.512, 4, 5),
        "Demi": (8.348, 7.794, 8.884, 10, 11),
        "Como": (1.002, 0.774, 1.241, 1, 2),
    }
    for bread, expected in paper_sensitivity.items():
        row = sensitivity[(sensitivity["bread"] == bread) & np.isclose(sensitivity["service_target"], 0.80)].iloc[0]
        metrics = (
            ("lambda estimate", expected[0], row["lambda_hat"], 0.0005),
            ("lambda CI low", expected[1], row["lambda_ci_low"], 0.0005),
            ("lambda CI high", expected[2], row["lambda_ci_high"], 0.0005),
            ("80% order range low", expected[3], row["order_at_low_lambda"], 0.0),
            ("80% order range high", expected[4], row["order_at_high_lambda"], 0.0),
        )
        for label, paper_value, computed_value, tolerance in metrics:
            add("Table 7", f"{bread} {label}", paper_value, float(computed_value), tolerance)

    return pd.DataFrame(rows)


def current_orders_and_costs(df: pd.DataFrame) -> tuple[dict[str, int], dict[str, float]]:
    current_orders = {
        bread: int(df.loc[df["bread"] == bread, "current_order"].iloc[0])
        for bread in BREADS
    }
    costs = {
        bread: float(df.loc[df["bread"] == bread, "wholesale_cost"].iloc[0])
        for bread in BREADS
    }
    return current_orders, costs


def waste_summary_tables(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    by_bread = (
        df.groupby("bread", sort=False)
        .agg(
            days=("date", "nunique"),
            total_ordered=("current_order", "sum"),
            estimated_sales=("estimated_sales", "sum"),
            recorded_waste=("waste", "sum"),
            zero_waste_days=("waste", lambda values: int((values == 0).sum())),
        )
        .reindex(BREADS)
        .reset_index()
    )
    by_weekday = (
        df.groupby("weekday")
        .agg(dates=("date", "nunique"), recorded_waste=("waste", "sum"))
        .reindex(WEEKDAYS)
        .reset_index()
    )
    by_weekday["waste_per_date"] = by_weekday["recorded_waste"] / by_weekday["dates"]
    return by_bread, by_weekday
