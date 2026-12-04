"""Independent checks for the Draft 2 Pasta & Co. analysis."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.stats import poisson


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pasta_analysis import (  # noqa: E402
    BREADS,
    SERVICE_TARGETS,
    analytic_policy_comparison,
    chronological_split,
    current_orders_and_costs,
    expected_waste_unmet,
    fit_models,
    load_and_validate_dataset,
    minimum_service_order,
    monte_carlo_policy_comparison,
    order_schedules,
    validation_table,
)


class PastaAnalysisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.df, cls.audit = load_and_validate_dataset(ROOT / "data" / "pasta_eight_months.csv")
        cls.train, cls.test, cls.cutoff = chronological_split(cls.df)
        cls.fits = fit_models(cls.train)
        cls.schedules = order_schedules(cls.fits)
        cls.validation = validation_table(cls.test, cls.fits)
        cls.current_orders, cls.costs = current_orders_and_costs(cls.df)

    def test_dataset_is_complete_and_accounting_balances(self) -> None:
        self.assertEqual(self.df["date"].nunique(), 245)
        self.assertEqual(len(self.df), 735)
        self.assertEqual(int(self.df["waste"].sum()), 472)
        self.assertTrue(
            (self.df["estimated_sales"] + self.df["waste"] == self.df["current_order"]).all()
        )

    def test_chronological_split_has_no_leakage(self) -> None:
        self.assertEqual(self.train["date"].nunique(), 171)
        self.assertEqual(self.test["date"].nunique(), 74)
        self.assertLess(self.train["date"].max(), self.test["date"].min())
        self.assertEqual(self.cutoff, self.test["date"].min())

    def test_all_fitted_means_are_finite_and_positive(self) -> None:
        estimates = list(self.fits.pooled.values()) + list(self.fits.weekday.values())
        self.assertTrue(all(np.isfinite(value) and value > 0 for value in estimates))

    def test_each_order_is_the_smallest_service_feasible_integer(self) -> None:
        for target in SERVICE_TARGETS:
            for lam in list(self.fits.pooled.values()) + list(self.fits.weekday.values()):
                q = minimum_service_order(lam, target)
                self.assertGreaterEqual(poisson.cdf(q, lam) + 1e-12, target)
                if q > 0:
                    self.assertLess(poisson.cdf(q - 1, lam), target + 1e-12)

    def test_closed_form_expectations_match_direct_summation(self) -> None:
        for lam in (0.7, 3.1, 8.4):
            for q in (0, 1, 4, 11):
                waste, unmet = expected_waste_unmet(q, lam)
                values = np.arange(0, int(poisson.ppf(0.999999999, lam)) + 2)
                probabilities = poisson.pmf(values, lam)
                direct_waste = np.sum(np.maximum(q - values, 0) * probabilities)
                direct_unmet = np.sum(np.maximum(values - q, 0) * probabilities)
                self.assertAlmostEqual(float(waste), float(direct_waste), places=7)
                self.assertAlmostEqual(float(unmet), float(direct_unmet), places=7)

    def test_monte_carlo_agrees_with_independent_analytic_expectations(self) -> None:
        analytic = analytic_policy_comparison(
            self.fits, self.schedules, self.current_orders, self.costs
        )
        simulation = monte_carlo_policy_comparison(
            self.fits,
            self.schedules,
            self.current_orders,
            self.costs,
            n_weeks=20_000,
            seed=3812026,
        )
        metrics = (
            "avg_weekly_waste",
            "avg_weekly_unmet",
            "full_demand_service_pct",
            "fill_rate_pct",
            "avg_weekly_waste_cost",
        )
        for _, simulated in simulation.iterrows():
            exact = analytic[
                np.isclose(analytic["service_target"], simulated["service_target"])
                & (analytic["policy"] == simulated["policy"])
            ].iloc[0]
            for metric in metrics:
                tolerance = max(0.05, 4 * simulated[f"{metric}_se"])
                self.assertLessEqual(abs(simulated[metric] - exact[metric]), tolerance)

    def test_reported_historical_totals_match_the_input(self) -> None:
        expected_waste = {"Rustic": 153, "Demi": 239, "Como": 80}
        observed = self.df.groupby("bread")["waste"].sum().to_dict()
        self.assertEqual(observed, expected_waste)
        self.assertEqual(sum(observed.values()), 472)


if __name__ == "__main__":
    unittest.main()
