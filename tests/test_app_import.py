"""Smoke tests for the Streamlit app module."""

import importlib

import pytest


def test_streamlit_app_imports_without_rendering():
    """The app module should import without executing Streamlit UI rendering."""
    pytest.importorskip("streamlit")
    app = importlib.import_module("app.streamlit_app")
    assert hasattr(app, "main")
    assert hasattr(app, "validate_batch_input")
    assert hasattr(app, "SAMPLE_CUSTOMERS")


def test_sample_customer_schema_is_valid():
    """Sample customers should contain the exact model feature schema."""
    pytest.importorskip("streamlit")
    app = importlib.import_module("app.streamlit_app")
    df = app.sample_dataframe()
    assert list(df.columns) == app.MODEL_FEATURES
    assert len(df) >= 2


def test_batch_validator_detects_missing_columns():
    """Batch validation should fail gracefully for incomplete uploads."""
    pytest.importorskip("streamlit")
    pd = pytest.importorskip("pandas")
    app = importlib.import_module("app.streamlit_app")

    df = pd.DataFrame({"gender": ["Female"]})
    errors = app.validate_batch_input(df, app.MODEL_FEATURES)

    assert errors
    assert "Missing required columns" in errors[0]
