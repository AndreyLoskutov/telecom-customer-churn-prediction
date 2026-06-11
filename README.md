# Telecom Customer Churn Prediction

[![CI](https://github.com/andreyloskutov/telecom-customer-churn-prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/andreyloskutov/telecom-customer-churn-prediction/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.10-blue?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-%3E%3D1.30%2C%20%3C2.0-ff4b4b?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4.2-f7931e)](https://scikit-learn.org/)
[![LightGBM](https://img.shields.io/badge/LightGBM-%3E%3D4.0%2C%20%3C5.0-8bc34a)](https://lightgbm.readthedocs.io/)
[![Optuna](https://img.shields.io/badge/Optuna-%3E%3D3.5%2C%20%3C4.0-4b5cc4)](https://optuna.org/)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-Hugging%20Face%20Spaces-ffcc33)](https://huggingface.co/spaces/andreyloskutov/telecom-churn-predictor)
[![Docker](https://img.shields.io/badge/Docker-ready-2496ed?logo=docker&logoColor=white)](Dockerfile)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Author:** Andrey Loskutov  
**Portfolio Project:** Telecom customer churn prediction with classification modeling, threshold tuning, and business retention analysis
**Target Roles:** Data Scientist · Machine Learning Engineer · Analytics Engineer  
**Live Demo:** [Hugging Face Space](https://huggingface.co/spaces/andreyloskutov/telecom-churn-predictor)

This project scores telecom customers by churn risk and turns calibrated model probabilities into retention targeting, lift analysis, and customer-level explanations.

This is the churn and retention analytics project in a 5-project data science portfolio. Its distinct focus is binary classification under class imbalance, probability calibration, validation-selected threshold analysis, lift/gains analysis, and Streamlit-based retention planning.

Primary app framework: Streamlit. Primary deployment target: Hugging Face Spaces with Docker SDK, using the existing Dockerfile.

Live demo: [Telecom Churn Predictor on Hugging Face Spaces](https://huggingface.co/spaces/andreyloskutov/telecom-churn-predictor)

To inspect the app locally after installing dependencies, run:

```bash
streamlit run app/streamlit_app.py
```

![ROC curve comparison](screenshots/roc_curves_comparison.png)

![Streamlit demo](screenshots/demo.gif)

## Key Results

The notebook uses a three-way split: training for fitting and Optuna tuning, validation for model-family, calibration, and threshold selection, and held-out test for final evaluation after all choices are locked.

Validation model-selection metrics are from the executed notebook output and `reports/model_comparison_validation.csv`. Training-CV F1 stability is summarized in `reports/model_selection_cv_summary.csv`.

| Model / method | ROC-AUC | PR-AUC | F1 at 0.50 | Recall at 0.50 | Precision at 0.50 | Brier |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression baseline | 0.8373 | 0.6484 | 0.6273 | 0.7826 | 0.5235 | 0.1682 |
| LightGBM tuned with Optuna | 0.8339 | 0.6454 | 0.6165 | 0.7258 | 0.5358 | 0.1609 |
| XGBoost tuned with Optuna | 0.8314 | 0.6343 | 0.6158 | 0.7291 | 0.5330 | 0.1611 |
| Random Forest | 0.8122 | 0.6059 | 0.5191 | 0.4548 | 0.6044 | 0.1499 |
| XGBoost baseline | 0.8058 | 0.6007 | 0.5719 | 0.5987 | 0.5474 | 0.1685 |

Training-CV F1 variance check:

| Model / method | CV F1 mean | CV F1 std | Fold F1 scores |
|---|---:|---:|---|
| Logistic Regression baseline | 0.6319 | 0.0212 | 0.6127, 0.6129, 0.6273, 0.6610, 0.6459 |
| LightGBM tuned with Optuna | 0.6482 | 0.0274 | 0.6361, 0.6114, 0.6430, 0.6748, 0.6758 |

Final locked test metrics are from `reports/model_comparison.csv` and `models/model_metadata.json`.

| Final method | Split | Threshold | ROC-AUC | PR-AUC | F1 | Recall | Precision | Brier | ECE |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LightGBM + isotonic calibration | Test | 0.12 | 0.8397 | 0.6551 | 0.5698 | 0.9278 | 0.4111 | 0.1378 | 0.0179 |

Model selection note: Logistic Regression is the strongest validation ranker by PR-AUC and should remain the benchmark to beat. The saved LightGBM artifact is a deployment tradeoff, not a claim of universal superiority: it has higher training-CV F1 mean than the Logistic Regression baseline, and its isotonic-calibrated version has the lowest validation Brier score and ECE in the calibration comparison. In a production setting, calibrated Logistic Regression should be retained as a challenger model.

Threshold note: the notebook selects the operating threshold on validation data, not on the test set. With a validation objective of `5*FN + FP`, the selected threshold is `0.12`. On the untouched test set, that threshold gives precision `0.4111`, recall `0.9278`, F1 `0.5698`, and cost `632` under the notebook's assumed cost function.

## Business Problem

Telecom retention teams need to prioritize outreach because contacting every customer is expensive and unfocused. This project estimates churn probability for each customer, compares models under class imbalance, checks calibration quality, and produces lift/error analysis to guide retention targeting.

The repository does not prove a true next-billing-cycle prediction window because the IBM Telco dataset is cross-sectional and does not include event timestamps. The target should be read as whether the customer churned in the dataset, not as a validated time-window forecast.

## Dataset

| Item | Value |
|---|---|
| Source | [IBM Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) on Kaggle |
| License | CC0 Public Domain, as stated by the dataset source and project audit |
| Raw shape | 7,043 rows, 21 columns |
| Modeling rows | 7,032 rows after dropping 11 rows with blank `TotalCharges` |
| Target | `Churn` (`Yes`/`No`, mapped to 1/0 in the notebook and preprocessing code) |
| Class balance | 26.5% churn in the raw dataset; 26.6% after cleaning |
| Modeling features | 19 features: 4 numeric and 15 categorical |
| Key feature groups | contract, tenure, internet service, payment method, charges, support services |

## Methodology

```text
Raw CSV
-> Data cleaning: convert TotalCharges to numeric and drop 11 missing rows
-> EDA: class balance, categorical churn patterns, numeric distributions
-> Stratified split: train, validation, and held-out test
-> Preprocessing inside sklearn pipelines: StandardScaler + OneHotEncoder
-> Class imbalance handling: scale_pos_weight computed from the training split
-> Baselines: Logistic Regression, Random Forest, XGBoost
-> Tuning: XGBoost and LightGBM with Optuna, 50 trials each
-> Model selection: compare baseline and tuned models on validation data
-> Calibration selection: compare uncalibrated LightGBM, Platt scaling, and isotonic calibration on validation data
-> Threshold selection: choose threshold on validation using 5*FN + FP
-> Final evaluation: evaluate the locked final artifact once on held-out test
-> Post-final diagnostics: lift/gains, profit simulation, false-negative segments
-> Explainability: SHAP global summary and individual waterfall example
-> Streamlit app: single-customer scoring, batch CSV scoring, retention ROI simulator
```

The preprocessing is fit inside sklearn pipelines after splitting, which reduces leakage risk from scaling and encoding. Model family, calibration method, and threshold are selected on the validation split; the test split is reserved for final evaluation and post-final diagnostics.

## Model Evaluation

### Validation Selection and Final Test

| Item | Value | Source |
|---|---:|---|
| Best validation PR-AUC model family | Logistic Regression, PR-AUC 0.6484 | `reports/model_comparison_validation.csv` |
| Deployed base model family | LightGBM tuned with Optuna | `reports/model_selection_cv_summary.csv` and `reports/calibration_comparison.csv` |
| Selected calibration | Isotonic | `models/model_metadata.json` |
| Validation-selected threshold | 0.12 | Notebook cost objective `5*FN + FP` |
| Final test ROC-AUC | 0.8397 | `reports/model_comparison.csv` |
| Final test PR-AUC | 0.6551 | `reports/model_comparison.csv` |
| Final test Brier / ECE | 0.1378 / 0.0179 | `models/model_metadata.json` |

The final artifact is not presented as universally better on every validation metric. Logistic Regression has the highest validation PR-AUC, while tuned LightGBM has higher training-CV F1 mean and the selected isotonic LightGBM artifact has slightly better validation calibration than calibrated Logistic Regression by Brier score and ECE.

### Calibration

The notebook compares calibration methods for the tuned LightGBM model on validation data. The repository also keeps a calibrated Logistic Regression comparison in `reports/calibration_comparison.csv` so the deployment choice can be audited against the strongest validation baseline:

| Model | Calibration | ROC-AUC | PR-AUC | F1 at 0.50 | Brier | ECE |
|---|---|---:|---:|---:|---:|---:|
| Logistic Regression | Uncalibrated | 0.8373 | 0.6484 | 0.6273 | 0.1682 | 0.1486 |
| Logistic Regression | Platt | 0.8372 | 0.6479 | 0.5554 | 0.1394 | 0.0202 |
| Logistic Regression | Isotonic | 0.8384 | 0.6484 | 0.5655 | 0.1387 | 0.0273 |
| LightGBM | Uncalibrated | 0.8339 | 0.6454 | 0.6165 | 0.1609 | 0.1220 |
| LightGBM | Platt | 0.8374 | 0.6487 | 0.5735 | 0.1396 | 0.0320 |
| LightGBM | Isotonic | 0.8372 | 0.6457 | 0.5444 | 0.1385 | 0.0198 |

Isotonic LightGBM has the lowest validation Brier score and ECE in this comparison, so it is used for the saved model artifact. The margin is small, so Logistic Regression remains a credible challenger.

## Error Analysis and Explainability

The notebook evaluates false negatives at the validation-selected threshold `0.12` because missed churners are the primary retention risk in the assumed cost setup. On the test set, the notebook reports:

| Error analysis item | Notebook value |
|---|---:|
| Test customers | 1,407 |
| Actual churners | 374 |
| True positives at threshold 0.12 | 347 |
| False negatives at threshold 0.12 | 27 |
| Recall at threshold 0.12 | 92.8% |
| Precision at threshold 0.12 | 41.1% |
| F1 at threshold 0.12 | 57.0% |

False-negative analysis shows that long-tenure and contract-protected churners are harder for the model to flag at a low outreach threshold. The threshold is still scenario-dependent because the cost function uses assumed campaign economics.

The SHAP analysis uses the tuned LightGBM base model for feature attribution. The main churn drivers shown in the project artifacts are contract type, tenure, monthly charges, internet service, and payment method.

![SHAP beeswarm](screenshots/shap_beeswarm.png)

## Business Recommendations

- Use calibrated churn probabilities to rank customers for retention review rather than relying on a default class prediction alone.
- Treat the top-risk deciles as the first place to focus outreach; the post-final test diagnostics report top-decile lift of 2.828.
- Use the validation-selected threshold `0.12` only under the notebook's documented `5*FN + FP` cost assumption.
- Pair model scores with operational rules for segments with higher false-negative risk, especially long-tenure customers who still churn.
- Use the Streamlit ROI simulator as a planning tool for sensitivity analysis, not as proof of realized financial impact.

## Limitations

- The dataset is cross-sectional and does not include an observation window, prediction window, or event timestamp.
- The validation-selected threshold depends on assumed economics; it is not a universal production policy.
- The hosted demo runs on Hugging Face Spaces CPU hardware, so cold starts or temporary runtime pauses can occur.
- Local Streamlit and Docker checks remain the reproducibility baseline for code and artifact verification.
- Business cost assumptions such as false-negative penalty, outreach cost, monthly margin, and save rate are scenario inputs, not measured outcomes.

## Reproducibility

Relevant files:

| File | Purpose |
|---|---|
| `data/raw/customer_churn_data.csv` | Raw IBM Telco churn dataset used by the notebook |
| `notebooks/churn_prediction.ipynb` | End-to-end analysis, modeling, calibration, diagnostics, and artifact generation |
| `src/config.py` | Project paths, feature lists, split constants, random state, and tuning constants |
| `src/data_preprocessing.py` | Loading, cleaning, splitting, and preprocessing helpers |
| `src/modeling.py` | Baseline and tuned model pipeline builders |
| `src/evaluation.py` | Metrics, threshold curves, calibration helpers, ROC plotting |
| `src/business_metrics.py` | Gains/lift, threshold profit simulation, budget simulator |
| `reports/model_comparison_validation.csv` | Validation model-family comparison used for model selection |
| `reports/model_selection_cv_summary.csv` | Training-CV F1 mean/std comparison for Logistic Regression and tuned LightGBM |
| `reports/calibration_comparison.csv` | Validation calibration comparison including calibrated Logistic Regression |
| `reports/model_comparison.csv` | Locked final test summary for the selected artifact |
| `models/model_metadata.json` | Model metadata, feature list, threshold, and saved metric summary |
| `models/churn_lgbm_calibrated.joblib` | Saved calibrated LightGBM pipeline artifact |

Tests and CI files are present under `tests/` and `.github/workflows/ci.yml`. The saved artifact was created with `scikit-learn==1.4.2`, and `requirements.txt` pins that version to avoid model persistence warnings.

## Repository Structure

```text
telecom-customer-churn-prediction/
|-- README.md
|-- Dockerfile
|-- LICENSE
|-- requirements.txt
|-- .gitignore
|-- .github/
|   `-- workflows/
|       `-- ci.yml
|-- app/
|   `-- streamlit_app.py
|-- data/
|   `-- raw/
|       `-- customer_churn_data.csv
|-- models/
|   |-- churn_lgbm_calibrated.joblib
|   |-- model_metadata.json
|   `-- README.md
|-- notebooks/
|   `-- churn_prediction.ipynb
|-- reports/
|   |-- model_comparison.csv
|   |-- model_comparison_validation.csv
|   |-- model_selection_cv_summary.csv
|   |-- calibration_comparison.csv
|   `-- figures/
|-- screenshots/
|   |-- calibration_curves.png
|   |-- confusion_matrix_final.png
|   |-- gains_lift_curves.png
|   |-- pr_curves_comparison.png
|   |-- roc_curves_comparison.png
|   |-- demo.gif
|   `-- shap_beeswarm.png
|-- src/
|   |-- business_metrics.py
|   |-- config.py
|   |-- data_preprocessing.py
|   |-- evaluation.py
|   |-- modeling.py
|   `-- __init__.py
`-- tests/
    |-- test_app_import.py
    |-- test_business_metrics.py
    |-- test_config_metadata.py
    |-- test_data_schema.py
    |-- test_evaluation.py
    |-- test_inference_sample.py
    |-- test_model_artifact.py
    |-- test_model_inference.py
    |-- test_preprocessing.py
    |-- test_requirements_imports.py
    `-- __init__.py
```

## How to Run Locally

```bash
git clone https://github.com/andreyloskutov/telecom-customer-churn-prediction.git
cd telecom-customer-churn-prediction

python -m venv .venv
source .venv/bin/activate
# Windows PowerShell:
# .venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

Run the notebook:

```bash
jupyter nbconvert --to notebook --execute notebooks/churn_prediction.ipynb
```

Run the Streamlit app:

```bash
streamlit run app/streamlit_app.py
```

Run tests:

```bash
pytest tests/ -v
```

## Deployment to Hugging Face Spaces

Live Space:

```text
https://huggingface.co/spaces/andreyloskutov/telecom-churn-predictor
```

The app is a Streamlit app with this entry point:

```text
app/streamlit_app.py
```

Launch command:

```bash
streamlit run app/streamlit_app.py
```

The app expects the model artifact at `models/churn_lgbm_calibrated.joblib`. The current artifact is small enough for normal repository deployment; if it grows substantially, move it to Git LFS or download it during the Docker build.

The repository keeps `models/churn_lgbm_calibrated.joblib` as the committed deployment artifact because the Streamlit app and model smoke tests require it.


## License and Dataset Attribution

Code license: MIT. See [LICENSE](LICENSE).

Dataset: [IBM Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn), listed as CC0 Public Domain by the dataset source.

## Author and Links

Created by **Andrey Loskutov** as part of a professional Data Science / ML / AI / Analytics portfolio.

- GitHub: [andreyloskutov](https://github.com/andreyloskutov)
- LinkedIn: [Andrey Loskutov](https://www.linkedin.com/in/andreyloskutov/) 
- Website: [Website](https://www.andreyloskutov.com)
- Live Demo: [Telecom Customer Churn Predictor](https://huggingface.co/spaces/andreyloskutov/telecom-churn-predictor)
- Repository: [Telecom Customer Churn Predictor](https://github.com/andreyloskutov/telecom-customer-churn-prediction)
