# models

This directory stores the saved model artifact and machine-readable metadata used by the Streamlit app and smoke tests.

## Committed Artifact

The repository intentionally keeps the final model artifact:

| File | Description |
|---|---|
| `churn_lgbm_calibrated.joblib` | LightGBM pipeline tuned with Optuna and wrapped in the validation-selected calibration method. Includes the full preprocessing pipeline. |
| `model_metadata.json` | Feature schema, model summary, selection protocol, selected threshold, and test-set metrics. |

The artifact is required for local app startup and inference tests. If it is regenerated, update `model_metadata.json`, README metrics, and audit notes in the same change.

## Loading the Model

```python
import joblib
import pandas as pd

model = joblib.load("models/churn_lgbm_calibrated.joblib")

customer = pd.DataFrame([{
    "gender": "Male",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 12,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "Yes",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 75.0,
    "TotalCharges": 900.0,
}])

churn_proba = model.predict_proba(customer)[0, 1]
print(f"Churn probability: {churn_proba:.1%}")
```

## Model Summary

| Attribute | Value |
|---|---|
| Algorithm | LightGBM (`LGBMClassifier`) |
| Tuning | Optuna, 50 trials, TPE sampler |
| Calibration | Isotonic regression (`CalibratedClassifierCV`), selected on validation |
| Model selection set | Validation |
| Calibration selection set | Validation |
| Test set usage | Final evaluation and post-final diagnostics only |
| Training rows | 4,500 |
| Validation rows | 1,125 |
| Test rows | 1,407 |
| Final test ROC-AUC at threshold-independent evaluation | 0.8397 |
| Final test PR-AUC at threshold-independent evaluation | 0.6551 |
| F1 at threshold 0.50 | 0.5795 |
| Recall at threshold 0.50 | 0.5214 |
| Precision at threshold 0.50 | 0.6522 |
| Final test Brier score | 0.1378 |
| Final test ECE | 0.0179 |
| Decision threshold | 0.12, selected on validation by minimizing `5*FN + FP` |
| Test recall at threshold 0.12 | 0.9278 |
| Test precision at threshold 0.12 | 0.4111 |
| Test F1 at threshold 0.12 | 0.5698 |

See `model_metadata.json` for the complete machine-readable model card.
