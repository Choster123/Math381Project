"""Run the complete model, validation, simulation, and paper audit."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from pasta_analysis import (  # noqa: E402
    analytic_policy_comparison,
    bootstrap_sensitivity,
    chronological_split,
    current_orders_and_costs,
    fit_models,
    fitted_lambdas_table,
    load_and_validate_dataset,
    monte_carlo_policy_comparison,
    order_schedules,
    paper_claim_verification,
    validation_table,
    waste_summary_tables,
)


def run(n_weeks: int = 20_000, seed: int = 3812026) -> None:
    data_path = ROOT / "data" / "pasta_eight_months.csv"
    results_dir = ROOT / "results"
    results_dir.mkdir(exist_ok=True)

    df, audit = load_and_validate_dataset(data_path)
    train, test, cutoff = chronological_split(df)
    fits = fit_models(train)
    lambdas = fitted_lambdas_table(train, fits)
    validation = validation_table(test, fits)
    schedules = order_schedules(fits)
    current_orders, costs = current_orders_and_costs(df)
    analytic = analytic_policy_comparison(fits, schedules, current_orders, costs)
    simulation = monte_carlo_policy_comparison(
        fits, schedules, current_orders, costs, n_weeks=n_weeks, seed=seed
    )
    sensitivity = bootstrap_sensitivity(train, fits, n_resamples=200, seed=seed)
    by_bread, by_weekday = waste_summary_tables(df)
    paper_audit = paper_claim_verification(
        audit, train, test, fits, validation, schedules, simulation, sensitivity, df
    )
    outputs = {
        "dataset_audit.csv": audit,
        "waste_by_bread.csv": by_bread,
        "waste_by_weekday.csv": by_weekday,
        "fitted_lambdas.csv": lambdas,
        "validation.csv": validation,
        "order_schedules.csv": schedules,
        "analytic_policy_comparison.csv": analytic,
        "monte_carlo_policy_comparison.csv": simulation,
        "bootstrap_sensitivity.csv": sensitivity,
        "paper_claims_audit.csv": paper_audit,
    }
    for filename, table in outputs.items():
        table.to_csv(results_dir / filename, index=False)

    metadata = {
        "data_file": str(data_path.relative_to(ROOT)),
        "unique_dates": int(df["date"].nunique()),
        "bread_day_rows": len(df),
        "first_date": df["date"].min().date().isoformat(),
        "last_date": df["date"].max().date().isoformat(),
        "train_dates": int(train["date"].nunique()),
        "test_dates": int(test["date"].nunique()),
        "test_start": cutoff.date().isoformat(),
        "simulation_weeks": n_weeks,
        "random_seed": seed,
        "bootstrap_resamples": 200,
    }
    (results_dir / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )

    print("Verification complete")
    print(json.dumps(metadata, indent=2))
    print("\nPooled demand estimates:")
    print(
        lambdas[lambdas["model"] == "pooled"][["bread", "lambda_hat"]]
        .round(4)
        .to_string(index=False)
    )
    print("\n80% order schedules:")
    schedule_80 = schedules[schedules["service_target"] == 0.80]
    print(
        schedule_80.pivot(index="weekday", columns="bread", values="weekday_order")
        .reindex(["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"])
        .to_string()
    )
    print("\nMonte Carlo policy comparison:")
    print(
        simulation[
            [
                "service_target",
                "policy",
                "avg_weekly_waste",
                "avg_weekly_unmet",
                "full_demand_service_pct",
                "fill_rate_pct",
                "avg_weekly_waste_cost",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )
def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weeks", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=3812026)
    args = parser.parse_args()
    run(n_weeks=args.weeks, seed=args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
