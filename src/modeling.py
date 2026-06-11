"""
modeling.py - pipeline builders and Optuna objective functions.
"""

import numpy as np
import optuna
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
import xgboost as xgb

from src.config import N_FOLDS, RANDOM_STATE
from src.data_preprocessing import build_preprocessor

optuna.logging.set_verbosity(optuna.logging.WARNING)


# ---------------------------------------------------------------------------
# Pipeline builders
# ---------------------------------------------------------------------------

def build_logreg_pipeline() -> Pipeline:
    """Logistic Regression baseline pipeline."""
    return Pipeline([
        ("preprocessor", build_preprocessor()),
        ("model", LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        )),
    ])


def build_rf_pipeline() -> Pipeline:
    """Random Forest baseline pipeline."""
    return Pipeline([
        ("preprocessor", build_preprocessor()),
        ("model", RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )),
    ])


def build_xgb_baseline_pipeline(scale_pos_weight: float = 1.0) -> Pipeline:
    """XGBoost baseline pipeline (untuned)."""
    return Pipeline([
        ("preprocessor", build_preprocessor()),
        ("model", xgb.XGBClassifier(
            scale_pos_weight=scale_pos_weight,
            random_state=RANDOM_STATE,
            eval_metric="logloss",
            n_jobs=-1,
        )),
    ])


def build_xgb_optuna_pipeline(params: dict, scale_pos_weight: float = 1.0) -> Pipeline:
    """XGBoost pipeline with Optuna-tuned parameters."""
    return Pipeline([
        ("preprocessor", build_preprocessor()),
        ("model", xgb.XGBClassifier(
            **params,
            scale_pos_weight=scale_pos_weight,
            random_state=RANDOM_STATE,
            eval_metric="logloss",
            n_jobs=1,
        )),
    ])


def build_lgbm_optuna_pipeline(params: dict, scale_pos_weight: float = 1.0) -> Pipeline:
    """LightGBM pipeline with Optuna-tuned parameters."""
    return Pipeline([
        ("preprocessor", build_preprocessor()),
        ("model", LGBMClassifier(
            **params,
            scale_pos_weight=scale_pos_weight,
            random_state=RANDOM_STATE,
            n_jobs=1,
            verbosity=-1,
        )),
    ])


# ---------------------------------------------------------------------------
# Optuna objectives
# ---------------------------------------------------------------------------

def make_xgb_objective(X_train, y_train, preprocessor, scale_pos_weight):
    """Return an Optuna objective function for XGBoost (optimises F1 on churn class)."""

    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 50, 300, step=50),
            "max_depth": trial.suggest_int("max_depth", 2, 6),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
            "colsample_bylevel": trial.suggest_float("colsample_bylevel", 0.4, 1.0),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 10.0, log=True),
        }
        pipe = build_xgb_optuna_pipeline(params, scale_pos_weight)
        cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
        scores = []
        for tr_idx, val_idx in cv.split(X_train, y_train):
            X_tr, X_val = X_train.iloc[tr_idx], X_train.iloc[val_idx]
            y_tr, y_val = y_train.iloc[tr_idx], y_train.iloc[val_idx]
            pipe.fit(X_tr, y_tr)
            y_pred = pipe.predict(X_val)
            scores.append(f1_score(y_val, y_pred, pos_label=1))
        return float(np.mean(scores))

    return objective


def make_lgbm_objective(X_train, y_train, scale_pos_weight):
    """Return an Optuna objective function for LightGBM (optimises F1 on churn class)."""

    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 200, 1200, step=200),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 16, 128, step=8),
            "max_depth": trial.suggest_int("max_depth", 2, 10),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "subsample_freq": trial.suggest_int("subsample_freq", 0, 5),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
        }
        pipe = build_lgbm_optuna_pipeline(params, scale_pos_weight)
        cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
        scores = []
        for tr_idx, val_idx in cv.split(X_train, y_train):
            X_tr, X_val = X_train.iloc[tr_idx], X_train.iloc[val_idx]
            y_tr, y_val = y_train.iloc[tr_idx], y_train.iloc[val_idx]
            pipe.fit(X_tr, y_tr)
            y_pred = pipe.predict(X_val)
            scores.append(f1_score(y_val, y_pred, pos_label=1))
        return float(np.mean(scores))

    return objective


def cv_f1_scores(model: Pipeline, X_train, y_train) -> list[float]:
    """Return fold-level churn-class F1 scores for the project CV protocol."""
    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    scores = []
    for tr_idx, val_idx in cv.split(X_train, y_train):
        X_tr, X_val = X_train.iloc[tr_idx], X_train.iloc[val_idx]
        y_tr, y_val = y_train.iloc[tr_idx], y_train.iloc[val_idx]
        model.fit(X_tr, y_tr)
        y_pred = model.predict(X_val)
        scores.append(float(f1_score(y_val, y_pred, pos_label=1)))
    return scores


def cv_f1_summary(model: Pipeline, X_train, y_train) -> dict:
    """Return mean, sample standard deviation, and folds for CV F1."""
    scores = cv_f1_scores(model, X_train, y_train)
    return {
        "cv_f1_mean": float(np.mean(scores)),
        "cv_f1_std": float(np.std(scores, ddof=1)),
        "cv_f1_folds": scores,
    }
