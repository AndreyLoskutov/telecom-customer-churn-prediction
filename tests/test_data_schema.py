"""Lightweight schema tests for the local raw churn dataset."""

import csv

from src.config import MODEL_FEATURES, RAW_DATA_PATH, TARGET


def test_raw_data_file_exists():
    """The small raw CSV used by the notebook should be available locally."""
    assert RAW_DATA_PATH.exists(), f"Missing raw data file: {RAW_DATA_PATH}"
    assert RAW_DATA_PATH.is_file()


def test_raw_data_schema_has_expected_columns():
    """Raw data should contain model features, target, and customer id."""
    with RAW_DATA_PATH.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        columns = reader.fieldnames or []

    required = set(MODEL_FEATURES + [TARGET, "customerID"])
    assert required.issubset(columns)


def test_raw_data_has_valid_target_values():
    """The raw target should use the expected Yes/No labels."""
    with RAW_DATA_PATH.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        target_values = {row[TARGET] for row in reader}

    assert target_values == {"Yes", "No"}
