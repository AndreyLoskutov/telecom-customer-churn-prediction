"""
tests/test_preprocessing.py - unit tests for src/data_preprocessing.py
"""

import pandas as pd
import pytest

from src.config import RAW_DATA_PATH
from src.data_preprocessing import (
    clean_data,
    compute_scale_pos_weight,
    load_raw_data,
    make_train_val_test_split,
    split_features_target,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def raw_df():
    """Minimal synthetic dataframe mirroring the real dataset structure."""
    return pd.DataFrame({
        "customerID":     ["C1", "C2", "C3", "C4"],
        "SeniorCitizen":  [0, 1, 0, 0],
        "tenure":         [12, 0, 24, 6],
        "MonthlyCharges": [50.0, 70.0, 90.0, 45.0],
        "TotalCharges":   ["600.0", " ", "2160.0", "270.0"],  # whitespace = NaN after coerce
        "Churn":          ["No", "Yes", "No", "Yes"],
        "gender":         ["Male", "Female", "Male", "Female"],
        "Partner":        ["Yes", "No", "Yes", "No"],
        "Contract":       ["Month-to-month", "Month-to-month", "Two year", "One year"],
    })


# ---------------------------------------------------------------------------
# clean_data tests
# ---------------------------------------------------------------------------

class TestCleanData:

    def test_drops_null_totalcharges(self, raw_df):
        """Rows where TotalCharges is NaN (whitespace-coerced) must be dropped."""
        raw_df["TotalCharges"] = pd.to_numeric(raw_df["TotalCharges"], errors="coerce")
        cleaned = clean_data(raw_df.copy())
        assert cleaned["TotalCharges"].isna().sum() == 0

    def test_drops_customerid_column(self, raw_df):
        """customerID column must not be present after cleaning."""
        raw_df["TotalCharges"] = pd.to_numeric(raw_df["TotalCharges"], errors="coerce")
        cleaned = clean_data(raw_df.copy())
        assert "customerID" not in cleaned.columns

    def test_churn_is_binary_int(self, raw_df):
        """Churn column must be 0/1 integer after cleaning."""
        raw_df["TotalCharges"] = pd.to_numeric(raw_df["TotalCharges"], errors="coerce")
        cleaned = clean_data(raw_df.copy())
        assert set(cleaned["Churn"].unique()).issubset({0, 1})

    def test_no_null_rows_remain(self, raw_df):
        """No rows with any null should remain after cleaning."""
        raw_df["TotalCharges"] = pd.to_numeric(raw_df["TotalCharges"], errors="coerce")
        cleaned = clean_data(raw_df.copy())
        assert cleaned.isnull().sum().sum() == 0

    def test_shape_reduced(self, raw_df):
        """Output shape must have fewer rows than input when nulls are present."""
        raw_df["TotalCharges"] = pd.to_numeric(raw_df["TotalCharges"], errors="coerce")
        cleaned = clean_data(raw_df.copy())
        # raw_df has 1 NaN row (customerID C2 with TotalCharges=" ")
        assert len(cleaned) < len(raw_df)


# ---------------------------------------------------------------------------
# split_features_target tests
# ---------------------------------------------------------------------------

class TestSplitFeaturesTarget:

    def test_target_not_in_X(self, raw_df):
        """Churn must not appear in the feature matrix X."""
        raw_df["TotalCharges"] = pd.to_numeric(raw_df["TotalCharges"], errors="coerce")
        cleaned = clean_data(raw_df.copy())
        X, y = split_features_target(cleaned)
        assert "Churn" not in X.columns

    def test_y_is_series(self, raw_df):
        """y must be a pandas Series."""
        raw_df["TotalCharges"] = pd.to_numeric(raw_df["TotalCharges"], errors="coerce")
        cleaned = clean_data(raw_df.copy())
        _, y = split_features_target(cleaned)
        assert isinstance(y, pd.Series)

    def test_X_y_aligned(self, raw_df):
        """X and y must have the same number of rows."""
        raw_df["TotalCharges"] = pd.to_numeric(raw_df["TotalCharges"], errors="coerce")
        cleaned = clean_data(raw_df.copy())
        X, y = split_features_target(cleaned)
        assert len(X) == len(y)


class TestTrainValTestSplit:

    def test_three_way_split_preserves_all_rows(self):
        """Train, validation, and test splits should partition the dataset."""
        df = load_raw_data(RAW_DATA_PATH)
        cleaned = clean_data(df)
        X, y = split_features_target(cleaned)

        X_train, X_val, X_test, y_train, y_val, y_test = make_train_val_test_split(X, y)

        assert len(X_train) + len(X_val) + len(X_test) == len(X)
        assert len(y_train) + len(y_val) + len(y_test) == len(y)
        assert len(X_val) == 1125
        assert len(X_test) == 1407

    def test_scale_pos_weight_uses_training_labels_only(self):
        """The tree-model class weight should be computed from y_train."""
        df = load_raw_data(RAW_DATA_PATH)
        cleaned = clean_data(df)
        X, y = split_features_target(cleaned)
        _, _, _, y_train, _, _ = make_train_val_test_split(X, y)

        assert compute_scale_pos_weight(y_train) == pytest.approx(2.76, abs=0.01)
