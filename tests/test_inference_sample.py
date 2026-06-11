"""End-to-end inference smoke test using a valid sample customer."""

import joblib
import numpy as np

from app.streamlit_app import sample_dataframe
from src.config import MODEL_PATH


def test_valid_sample_prediction_shape_and_type():
    """A valid sample row should produce one churn probability in [0, 1]."""
    model = joblib.load(MODEL_PATH)
    sample = sample_dataframe().head(1)

    proba = model.predict_proba(sample)

    assert isinstance(proba, np.ndarray)
    assert proba.shape == (1, 2)
    assert 0.0 <= float(proba[0, 1]) <= 1.0
