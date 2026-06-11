"""
business_metrics.py - gains/lift analysis, profit simulation, and retention budget simulator.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# Gains & Lift
# ---------------------------------------------------------------------------

def gains_table(y_true, y_proba, n_bins: int = 10) -> pd.DataFrame:
    """Compute a cumulative gains / lift table.

    Parameters
    ----------
    y_true  : array-like of 0/1 labels
    y_proba : array-like of predicted churn probabilities
    n_bins  : number of equal-size deciles

    Returns
    -------
    pd.DataFrame with columns:
        bucket, customers, churners, churn_rate, lift,
        cum_customers, cum_churners, cum_capture_rate, cum_population_pct
    """
    df = (
        pd.DataFrame({"y": y_true, "p": y_proba})
        .sort_values("p", ascending=False)
        .reset_index(drop=True)
    )
    df["bucket"] = pd.qcut(df.index, q=n_bins, labels=False)

    tab = (
        df.groupby("bucket")
        .agg(customers=("y", "size"), churners=("y", "sum"), churn_rate=("y", "mean"))
        .reset_index()
        .sort_values("bucket")
    )
    tab["cum_customers"] = tab["customers"].cumsum()
    tab["cum_churners"] = tab["churners"].cumsum()
    tab["cum_capture_rate"] = tab["cum_churners"] / tab["churners"].sum()
    tab["cum_population_pct"] = tab["cum_customers"] / tab["customers"].sum()
    baseline = df["y"].mean()
    tab["lift"] = tab["churn_rate"] / baseline
    return tab


def plot_gains_curve(gt: pd.DataFrame, ax=None):
    """Plot cumulative gains curve with random baseline."""
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 5))
    ax.plot(gt["cum_population_pct"] * 100, gt["cum_capture_rate"] * 100, marker="o", label="Model")
    ax.plot([0, 100], [0, 100], linestyle="--", color="gray", label="Random baseline")
    ax.set_title("Cumulative Gains - Captured Churn vs Targeted Population")
    ax.set_xlabel("% Customers Targeted (Top Risk)")
    ax.set_ylabel("% Churners Captured")
    ax.legend()
    ax.grid(True, alpha=0.3)
    return ax


def plot_lift_curve(gt: pd.DataFrame, ax=None):
    """Plot lift curve (lift vs decile)."""
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 5))
    ax.plot(gt["bucket"] + 1, gt["lift"], marker="o", color="royalblue", linewidth=2)
    ax.axhline(1.0, color="red", linestyle="--", label="Baseline lift = 1")
    ax.set_title("Lift Chart - Churn Model")
    ax.set_xlabel("Decile (1 = Highest Risk, 10 = Lowest Risk)")
    ax.set_ylabel("Lift vs Baseline")
    ax.legend()
    ax.grid(True, alpha=0.3)
    return ax


# ---------------------------------------------------------------------------
# Profit simulation
# ---------------------------------------------------------------------------

def profit_by_threshold(
    y_true,
    y_proba,
    uplift: float = 0.12,
    margin: float = 35.0,
    months_saved: float = 6.0,
    cost_per_contact: float = 3.0,
    thresholds=None,
) -> tuple[pd.DataFrame, pd.Series]:
    """Compute expected net profit for each decision threshold.

    Business logic
    --------------
    For each threshold τ:
        contacted     = number of customers flagged by model
        true_positives = churners correctly flagged
        gross         = TP * uplift * margin * months_saved
        spend         = contacted * cost_per_contact
        net_profit    = gross - spend

    Parameters
    ----------
    uplift          : incremental save rate among true churners contacted
    margin          : average monthly margin per saved customer ($)
    months_saved    : expected retention duration (months)
    cost_per_contact: cost of one retention outreach ($)

    Returns
    -------
    (df, best_row) where df has per-threshold rows and best_row is the argmax.
    """
    if thresholds is None:
        thresholds = np.linspace(0.05, 0.95, 37)

    rows = []
    y_true = np.asarray(y_true)
    y_proba = np.asarray(y_proba)
    for t in thresholds:
        y_pred = (y_proba >= t).astype(int)
        tp = int(((y_pred == 1) & (y_true == 1)).sum())
        contacted = int((y_pred == 1).sum())
        gross = tp * uplift * margin * months_saved
        spend = contacted * cost_per_contact
        rows.append({
            "threshold": round(float(t), 3),
            "contacted": contacted,
            "true_positives": tp,
            "gross_value": round(gross, 2),
            "spend": round(spend, 2),
            "net_profit": round(gross - spend, 2),
        })

    df = pd.DataFrame(rows)
    best = df.loc[df["net_profit"].idxmax()]
    return df, best


def plot_profit_curve(pf: pd.DataFrame, best_threshold: float, ax=None):
    """Plot net profit vs decision threshold with optimal point highlighted."""
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 5))
    ax.plot(pf["threshold"], pf["net_profit"], marker="o", linewidth=2)
    ax.axvline(best_threshold, color="red", linestyle="--", label=f"Optimal τ = {best_threshold:.2f}")
    ax.set_title("Threshold Optimisation - Expected Net Profit")
    ax.set_xlabel("Decision Threshold")
    ax.set_ylabel("Net Profit (relative units)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    return ax


# ---------------------------------------------------------------------------
# Retention budget simulator
# ---------------------------------------------------------------------------

def simulate_policy_topN(
    y_true,
    y_proba,
    N: int = 300,
    uplift: float = 0.12,
    margin: float = 35.0,
    months_saved: float = 6.0,
    cost_per_contact: float = 3.0,
) -> dict:
    """Simulate contacting the top-N highest-risk customers.

    Returns a dict with business KPIs.
    """
    df = (
        pd.DataFrame({"y": y_true, "p": y_proba})
        .sort_values("p", ascending=False)
        .reset_index(drop=True)
    )
    df["contact"] = 0
    df.loc[: min(N, len(df)) - 1, "contact"] = 1

    contacted = int(df["contact"].sum())
    tp = int(((df["contact"] == 1) & (df["y"] == 1)).sum())
    saved = tp * uplift
    gross = saved * margin * months_saved
    spend = contacted * cost_per_contact

    return {
        "N_contacted": contacted,
        "TP_churners_contacted": tp,
        "Expected_saves": round(saved, 1),
        "Gross_value_USD": round(gross, 2),
        "Spend_USD": round(spend, 2),
        "Net_value_USD": round(gross - spend, 2),
    }


def simulate_budget_sweep(y_true, y_proba, fractions=None, **kwargs) -> pd.DataFrame:
    """Run simulate_policy_topN across a range of targeting fractions.

    Parameters
    ----------
    fractions : iterable of floats in (0, 1], e.g. np.linspace(0.05, 0.5, 10)
    """
    if fractions is None:
        fractions = np.linspace(0.05, 0.50, 10)
    n_total = len(y_true)
    rows = []
    for frac in fractions:
        result = simulate_policy_topN(y_true, y_proba, N=int(frac * n_total), **kwargs)
        result["Targeted_pct"] = round(frac * 100, 1)
        rows.append(result)
    return pd.DataFrame(rows)
