"""
data_preprocessing.py - data loading, cleaning, and splitting utilities.
"""

from pathlib import Path

import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    RANDOM_STATE,
    TARGET,
    TEST_SIZE,
)


def load_raw_data(path: Path) -> pd.DataFrame:
    """Load the raw telecom churn CSV and return a clean copy.

    Parameters
    ----------
    path : Path
        Absolute path to customer_churn_data.csv.

    Returns
    -------
    pd.DataFrame
    """
    df = pd.read_csv(path)
    # TotalCharges is stored as string in some versions of the dataset
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    return df.copy()


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows with nulls in TotalCharges and remove the customerID column.

    Parameters
    ----------
    df : pd.DataFrame
        Raw dataframe as returned by ``load_raw_data``.

    Returns
    -------
    pd.DataFrame
        Cleaned dataframe with binary ``Churn`` column (0/1).
    """
    df = df.dropna(subset=["TotalCharges"]).reset_index(drop=True)

    if "customerID" in df.columns:
        df = df.drop(columns=["customerID"])

    df[TARGET] = df[TARGET].map({"No": 0, "Yes": 1})
    return df


def split_features_target(df: pd.DataFrame):
    """Return X and y arrays from a cleaned dataframe.

    Parameters
    ----------
    df : pd.DataFrame

    Returns
    -------
    X : pd.DataFrame
    y : pd.Series
    """
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    return X, y


def make_train_test_split(X: pd.DataFrame, y: pd.Series):
    """Stratified train / test split.

    Returns
    -------
    X_train, X_test, y_train, y_test
    """
    return train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )


def make_train_val_test_split(
    X: pd.DataFrame,
    y: pd.Series,
    validation_size: float = 0.20,
):
    """Return the train / validation / held-out test split used by the notebook.

    The test set is held out first using ``TEST_SIZE``. The validation set is
    then split from the remaining training data for model-family, calibration,
    and threshold selection.
    """
    X_train_full, X_test, y_train_full, y_test = make_train_test_split(X, y)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full,
        y_train_full,
        test_size=validation_size,
        random_state=RANDOM_STATE,
        stratify=y_train_full,
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def compute_scale_pos_weight(y_train: pd.Series) -> float:
    """Return the negative/positive class ratio computed on the training split."""
    n_positive = int((y_train == 1).sum())
    if n_positive == 0:
        raise ValueError("Cannot compute scale_pos_weight with zero positive labels.")
    return float((y_train == 0).sum() / n_positive)


def build_preprocessor():
    """Return a ColumnTransformer that scales numerics and one-hot encodes categoricals.

    Returns
    -------
    sklearn ColumnTransformer (unfitted)
    """
    return make_column_transformer(
        (StandardScaler(), NUMERIC_FEATURES),
        (OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
    )
