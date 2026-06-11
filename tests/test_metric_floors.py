"""Regression tests for minimum saved-artifact performance."""

import joblib
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.config import DEFAULT_DECISION_THRESHOLD, MODEL_PATH, RAW_DATA_PATH
from src.data_preprocessing import (
    clean_data,
    load_raw_data,
    make_train_val_test_split,
    split_features_target,
)


def test_saved_model_meets_metric_floors_on_held_out_test():
    """The committed artifact should not silently regress below portfolio floors."""
    df = clean_data(load_raw_data(RAW_DATA_PATH))
    X, y = split_features_target(df)
    _, _, X_test, _, _, y_test = make_train_val_test_split(X, y)

    model = joblib.load(MODEL_PATH)
    y_proba = model.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= DEFAULT_DECISION_THRESHOLD).astype(int)

    assert roc_auc_score(y_test, y_proba) >= 0.80
    assert average_precision_score(y_test, y_proba) >= 0.60
    assert brier_score_loss(y_test, y_proba) <= 0.16
    assert recall_score(y_test, y_pred) >= 0.85
    assert precision_score(y_test, y_pred) >= 0.35
    assert f1_score(y_test, y_pred) >= 0.50
