"""Smoke tests for project configuration and model metadata."""

import json

from src.config import (
    DEFAULT_DECISION_THRESHOLD,
    MODEL_FEATURES,
    MODEL_METADATA_PATH,
    MODEL_PATH,
    PROJECT_ROOT,
    RAW_DATA_PATH,
)


def test_project_paths_are_relative_to_repo_root():
    """Core project paths should resolve inside the repository."""
    root = PROJECT_ROOT.resolve()
    for path in [RAW_DATA_PATH, MODEL_PATH, MODEL_METADATA_PATH]:
        assert path.resolve().is_relative_to(root)


def test_model_metadata_schema_matches_config_feature_list():
    """Metadata feature names should match the app/config scoring schema."""
    metadata = json.loads(MODEL_METADATA_PATH.read_text(encoding="utf-8"))
    assert metadata["feature_names"] == MODEL_FEATURES


def test_default_threshold_matches_model_metadata():
    """The app fallback threshold should match saved metadata."""
    metadata = json.loads(MODEL_METADATA_PATH.read_text(encoding="utf-8"))
    assert metadata["threshold"] == DEFAULT_DECISION_THRESHOLD
