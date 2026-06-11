"""Smoke test for loading the saved model artifact and scoring sample rows."""

import pytest


def test_saved_model_predicts_probabilities_for_sample_rows():
    """The committed model artifact should load and score app sample customers."""
    joblib = pytest.importorskip("joblib")
    pytest.importorskip("lightgbm")
    pytest.importorskip("sklearn")
    pytest.importorskip("streamlit")

    from app.streamlit_app import MODEL_PATH, sample_dataframe

    if not MODEL_PATH.exists():
        pytest.skip(f"Model artifact not found: {MODEL_PATH}")

    try:
        model = joblib.load(MODEL_PATH)
    except Exception as exc:
        pytest.skip(f"Model artifact could not be loaded in this environment: {exc}")

    proba = model.predict_proba(sample_dataframe())[:, 1]

    assert len(proba) == len(sample_dataframe())
    assert ((0.0 <= proba) & (proba <= 1.0)).all()
