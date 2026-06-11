"""
tests/test_evaluation.py - unit tests for src/evaluation.py
"""

import numpy as np
import pytest

from src.evaluation import expected_calibration_error, threshold_curves


# ---------------------------------------------------------------------------
# expected_calibration_error tests
# ---------------------------------------------------------------------------

class TestExpectedCalibrationError:

    def test_perfect_calibration_returns_zero(self):
        """A perfectly calibrated model should have ECE ≈ 0."""
        y_true = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
        # Perfectly calibrated: 50 % predicted probability, 50 % actual positives
        y_prob = np.array([0.5] * 10)
        ece = expected_calibration_error(y_true, y_prob, n_bins=1)
        assert ece == pytest.approx(0.0, abs=1e-6)

    def test_ece_between_zero_and_one(self):
        """ECE must always be in [0, 1]."""
        rng = np.random.default_rng(42)
        y_true = rng.integers(0, 2, size=200)
        y_prob = rng.uniform(0, 1, size=200)
        ece = expected_calibration_error(y_true, y_prob)
        assert 0.0 <= ece <= 1.0

    def test_maximally_miscalibrated(self):
        """Predicting 1.0 for all negatives and 0.0 for all positives → large ECE."""
        y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        y_prob = np.array([1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0])
        ece = expected_calibration_error(y_true, y_prob, n_bins=2)
        assert ece > 0.5

    def test_accepts_list_input(self):
        """Should handle plain Python lists as well as numpy arrays."""
        ece = expected_calibration_error([0, 1, 0, 1], [0.3, 0.7, 0.4, 0.6])
        assert isinstance(ece, float)


# ---------------------------------------------------------------------------
# threshold_curves tests
# ---------------------------------------------------------------------------

class TestThresholdCurves:

    def test_output_shape(self):
        """Output DataFrame must have one row per threshold value."""
        rng = np.random.default_rng(0)
        y_true = rng.integers(0, 2, size=100)
        y_proba = rng.uniform(0, 1, size=100)
        thresholds = np.linspace(0.1, 0.9, 9)
        df = threshold_curves(y_true, y_proba, thresholds=thresholds)
        assert len(df) == len(thresholds)

    def test_output_columns(self):
        """Output must contain expected columns."""
        rng = np.random.default_rng(1)
        y_true = rng.integers(0, 2, size=50)
        y_proba = rng.uniform(0, 1, size=50)
        df = threshold_curves(y_true, y_proba)
        for col in ["threshold", "precision", "recall", "f1", "selected_rate"]:
            assert col in df.columns

    def test_metrics_bounded(self):
        """All metric values must be in [0, 1]."""
        rng = np.random.default_rng(2)
        y_true = rng.integers(0, 2, size=200)
        y_proba = rng.uniform(0, 1, size=200)
        df = threshold_curves(y_true, y_proba)
        for col in ["precision", "recall", "f1", "selected_rate"]:
            assert df[col].between(0.0, 1.0).all(), f"{col} out of [0,1] range"

    def test_recall_decreases_with_threshold(self):
        """Recall must be non-increasing as threshold rises (in expectation)."""
        rng = np.random.default_rng(3)
        y_true = rng.integers(0, 2, size=500)
        y_proba = rng.uniform(0, 1, size=500)
        thresholds = np.linspace(0.05, 0.95, 19)
        df = threshold_curves(y_true, y_proba, thresholds=thresholds)
        # Recall at τ=0.05 should be ≥ recall at τ=0.95
        assert df["recall"].iloc[0] >= df["recall"].iloc[-1]
