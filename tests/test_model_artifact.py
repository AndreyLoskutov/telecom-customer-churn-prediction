"""Smoke tests for the saved churn model artifact."""

import joblib

from src.config import MODEL_PATH


def test_model_artifact_exists():
    """The app-required model artifact should be present."""
    assert MODEL_PATH.exists(), f"Missing model artifact: {MODEL_PATH}"
    assert MODEL_PATH.is_file()


def test_model_artifact_loads_and_has_inference_interface():
    """The saved object should load and expose sklearn-style inference methods."""
    model = joblib.load(MODEL_PATH)

    assert hasattr(model, "predict_proba")
    assert callable(model.predict_proba)
