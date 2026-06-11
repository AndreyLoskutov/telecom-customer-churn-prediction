"""Import smoke tests for critical runtime dependencies."""

import importlib


CRITICAL_PACKAGES = [
    "joblib",
    "lightgbm",
    "matplotlib",
    "numpy",
    "optuna",
    "pandas",
    "plotly",
    "seaborn",
    "shap",
    "sklearn",
    "streamlit",
    "xgboost",
]


def test_critical_packages_import():
    """Critical packages listed in requirements should be importable."""
    for package in CRITICAL_PACKAGES:
        importlib.import_module(package)
