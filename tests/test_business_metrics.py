"""
tests/test_business_metrics.py - unit tests for src/business_metrics.py
"""

import numpy as np
import pytest

from src.business_metrics import (
    gains_table,
    profit_by_threshold,
    simulate_budget_sweep,
    simulate_policy_topN,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def binary_data():
    """Small synthetic binary classification output for deterministic tests."""
    rng = np.random.default_rng(42)
    y_true = rng.integers(0, 2, size=200)
    # Make proba correlate with y_true so model is better than random
    noise = rng.uniform(0, 0.3, size=200)
    y_proba = np.clip(y_true * 0.6 + noise, 0, 1)
    return y_true, y_proba


# ---------------------------------------------------------------------------
# gains_table tests
# ---------------------------------------------------------------------------

class TestGainsTable:

    def test_output_shape(self, binary_data):
        """Gains table must have exactly n_bins rows."""
        y_true, y_proba = binary_data
        gt = gains_table(y_true, y_proba, n_bins=10)
        assert len(gt) == 10

    def test_cum_capture_rate_ends_at_one(self, binary_data):
        """Cumulative capture rate of the last bucket must equal 1.0."""
        y_true, y_proba = binary_data
        gt = gains_table(y_true, y_proba, n_bins=10)
        assert gt["cum_capture_rate"].iloc[-1] == pytest.approx(1.0, abs=1e-6)

    def test_cum_population_pct_ends_at_one(self, binary_data):
        """Cumulative population percentage of the last bucket must equal 1.0."""
        y_true, y_proba = binary_data
        gt = gains_table(y_true, y_proba, n_bins=10)
        assert gt["cum_population_pct"].iloc[-1] == pytest.approx(1.0, abs=1e-6)

    def test_lift_first_bucket_above_one(self, binary_data):
        """First decile (highest-risk) lift must be > 1 for a better-than-random model."""
        y_true, y_proba = binary_data
        gt = gains_table(y_true, y_proba, n_bins=10)
        assert gt["lift"].iloc[0] > 1.0

    def test_required_columns(self, binary_data):
        """Gains table must contain all expected columns."""
        y_true, y_proba = binary_data
        gt = gains_table(y_true, y_proba)
        required = {"bucket", "customers", "churners", "churn_rate", "lift",
                    "cum_customers", "cum_churners", "cum_capture_rate",
                    "cum_population_pct"}
        assert required.issubset(set(gt.columns))


# ---------------------------------------------------------------------------
# simulate_policy_topN tests
# ---------------------------------------------------------------------------

class TestSimulatePolicyTopN:

    def test_contacted_equals_N(self, binary_data):
        """Number of customers contacted must equal N (or dataset size if N > len)."""
        y_true, y_proba = binary_data
        result = simulate_policy_topN(y_true, y_proba, N=50)
        assert result["N_contacted"] == 50

    def test_tp_leq_contacted(self, binary_data):
        """True positives contacted cannot exceed total customers contacted."""
        y_true, y_proba = binary_data
        result = simulate_policy_topN(y_true, y_proba, N=100)
        assert result["TP_churners_contacted"] <= result["N_contacted"]

    def test_net_value_is_gross_minus_spend(self, binary_data):
        """Net value must equal gross value minus spend."""
        y_true, y_proba = binary_data
        result = simulate_policy_topN(y_true, y_proba, N=80)
        assert result["Net_value_USD"] == pytest.approx(
            result["Gross_value_USD"] - result["Spend_USD"], abs=0.01
        )

    def test_zero_contacts_zero_value(self, binary_data):
        """Contacting nobody should yield zero gross value and zero spend."""
        y_true, y_proba = binary_data
        result = simulate_policy_topN(y_true, y_proba, N=0)
        assert result["Gross_value_USD"] == 0.0
        assert result["Spend_USD"] == 0.0

    def test_all_contacts_covers_all_churners(self, binary_data):
        """Contacting everyone must find all true churners."""
        y_true, y_proba = binary_data
        result = simulate_policy_topN(y_true, y_proba, N=len(y_true))
        assert result["TP_churners_contacted"] == int(np.asarray(y_true).sum())


# ---------------------------------------------------------------------------
# profit_by_threshold tests
# ---------------------------------------------------------------------------

class TestProfitByThreshold:

    def test_output_shape(self, binary_data):
        """Output DataFrame must have one row per threshold."""
        y_true, y_proba = binary_data
        thresholds = np.linspace(0.1, 0.9, 9)
        df, best = profit_by_threshold(y_true, y_proba, thresholds=thresholds)
        assert len(df) == 9

    def test_best_row_maximizes_net_profit(self, binary_data):
        """best_row must correspond to the threshold with maximum net profit."""
        y_true, y_proba = binary_data
        df, best = profit_by_threshold(y_true, y_proba)
        assert float(best["net_profit"]) == df["net_profit"].max()

    def test_net_profit_equals_gross_minus_spend(self, binary_data):
        """net_profit column must equal gross_value − spend for every row."""
        y_true, y_proba = binary_data
        df, _ = profit_by_threshold(y_true, y_proba)
        diff = (df["gross_value"] - df["spend"] - df["net_profit"]).abs()
        assert (diff < 0.01).all()


# ---------------------------------------------------------------------------
# simulate_budget_sweep tests
# ---------------------------------------------------------------------------

class TestSimulateBudgetSweep:

    def test_output_rows_match_fractions(self, binary_data):
        """Output must have one row per fraction supplied."""
        y_true, y_proba = binary_data
        fractions = np.linspace(0.05, 0.50, 5)
        df = simulate_budget_sweep(y_true, y_proba, fractions=fractions)
        assert len(df) == 5

    def test_targeted_pct_column_present(self, binary_data):
        """Output must include the Targeted_pct column."""
        y_true, y_proba = binary_data
        df = simulate_budget_sweep(y_true, y_proba)
        assert "Targeted_pct" in df.columns
