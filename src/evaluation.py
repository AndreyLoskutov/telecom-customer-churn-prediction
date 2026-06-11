"""Model evaluation helpers."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


# ---------------------------------------------------------------------------
# Single-model snapshot
# ---------------------------------------------------------------------------

def evaluate_model(
    model,
    X_train,
    y_train,
    X_test,
    y_test,
    name: str = "Model",
    threshold: float = 0.50,
) -> dict:
    """Compute key classification metrics on the test set.

    Returns a dict suitable for appending to a comparison DataFrame.
    """
    y_proba = model.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= threshold).astype(int)

    return {
        "Model": name,
        "F1": round(f1_score(y_test, y_pred), 4),
        "Recall": round(recall_score(y_test, y_pred), 4),
        "Precision": round(precision_score(y_test, y_pred), 4),
        "AUC": round(roc_auc_score(y_test, y_proba), 4),
        "Brier": round(brier_score_loss(y_test, y_proba), 4),
    }


# ---------------------------------------------------------------------------
# Calibration utilities
# ---------------------------------------------------------------------------

def expected_calibration_error(y_true, y_prob, n_bins: int = 10) -> float:
    """Expected Calibration Error (ECE): weighted mean |accuracy - confidence| per bin."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.clip(np.digitize(y_prob, bins) - 1, 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        mask = bin_ids == b
        if not np.any(mask):
            continue
        ece += mask.mean() * abs(y_true[mask].mean() - y_prob[mask].mean())
    return float(ece)


def plot_reliability(y_true, y_prob, title: str = "Reliability Diagram", n_bins: int = 10, ax=None):
    """Plot a calibration / reliability diagram."""
    frac_pos, mean_pred = calibration_curve(y_true, y_prob, n_bins=n_bins, strategy="uniform")
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 5))
    ax.plot(mean_pred, frac_pos, marker="o", label="Model")
    ax.plot([0, 1], [0, 1], linestyle="--", label="Perfect calibration")
    ax.set_title(title)
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Fraction of positives")
    ax.legend()
    ax.grid(True, alpha=0.3)
    return ax


def calibration_summary(y_test, curves: list[tuple]) -> pd.DataFrame:
    """Return a DataFrame comparing Brier score, AUC, and ECE across calibration variants.

    Parameters
    ----------
    y_test  : array-like
    curves  : list of (name, y_proba) tuples
    """
    rows = []
    for name, prob in curves:
        rows.append({
            "Calibration": name,
            "ROC-AUC": round(roc_auc_score(y_test, prob), 4),
            "Brier": round(brier_score_loss(y_test, prob), 4),
            "ECE": round(expected_calibration_error(y_test, prob), 4),
        })
    return pd.DataFrame(rows).sort_values("Brier")


# ---------------------------------------------------------------------------
# Threshold curves
# ---------------------------------------------------------------------------

def threshold_curves(y_true, y_proba, thresholds=None) -> pd.DataFrame:
    """Compute precision, recall, F1 across a range of decision thresholds."""
    if thresholds is None:
        thresholds = np.linspace(0.05, 0.95, 37)
    rows = []
    for t in thresholds:
        y_pred = (y_proba >= t).astype(int)
        rows.append({
            "threshold": round(float(t), 3),
            "precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
            "recall": round(recall_score(y_true, y_pred, zero_division=0), 4),
            "f1": round(f1_score(y_true, y_pred, zero_division=0), 4),
            "selected_rate": round(float(y_pred.mean()), 4),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

def plot_confusion_matrix(y_true, y_pred, labels=("No Churn", "Churn"), title="Confusion Matrix", ax=None):
    """Plot a labelled confusion matrix."""
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=list(labels))
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 5))
    disp.plot(cmap="Blues", ax=ax, values_format="d", colorbar=False)
    ax.set_title(title)
    return ax


def plot_roc_curves(models_proba: list[tuple], y_test, ax=None):
    """Overlay ROC curves for multiple models.

    Parameters
    ----------
    models_proba : list of (label, y_proba) tuples
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 5))
    for label, proba in models_proba:
        RocCurveDisplay.from_predictions(y_test, proba, name=label, ax=ax)
    ax.plot([0, 1], [0, 1], "k--", label="Random baseline")
    ax.set_title("ROC Curves - Model Comparison")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(True, alpha=0.3)
    return ax
