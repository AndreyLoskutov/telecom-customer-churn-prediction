"""Streamlit app for telecom churn scoring.

Primary launch command:
    streamlit run app/streamlit_app.py

The app loads a pre-trained LightGBM + isotonic-calibrated pipeline from a
relative repository path. It does not train or update the model at startup.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (  # noqa: E402
    CATEGORICAL_VALUE_OPTIONS,
    DEFAULT_DECISION_THRESHOLD,
    MODEL_FEATURES,
    MODEL_METADATA_PATH,
    MODEL_PATH,
)


SAMPLE_CUSTOMERS: dict[str, dict[str, Any]] = {
    "Higher-risk month-to-month fiber customer": {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 3,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "Yes",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 90.0,
        "TotalCharges": 270.0,
    },
    "Lower-risk two-year DSL customer": {
        "gender": "Male",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "Yes",
        "tenure": 60,
        "PhoneService": "Yes",
        "MultipleLines": "Yes",
        "InternetService": "DSL",
        "OnlineSecurity": "Yes",
        "OnlineBackup": "Yes",
        "DeviceProtection": "Yes",
        "TechSupport": "Yes",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Two year",
        "PaperlessBilling": "No",
        "PaymentMethod": "Credit card (automatic)",
        "MonthlyCharges": 65.0,
        "TotalCharges": 3900.0,
    },
}


def _metadata_value(metadata: dict[str, Any], key: str, default: Any) -> Any:
    """Read a model metadata value with a conservative fallback."""
    return metadata.get(key, default) if isinstance(metadata, dict) else default


def _format_metric(value: Any, digits: int = 4) -> str:
    """Format metadata metrics for compact app display."""
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return "n/a"


@st.cache_data(show_spinner=False)
def load_model_metadata() -> dict[str, Any]:
    """Load model metadata if available."""
    if not MODEL_METADATA_PATH.exists():
        return {}
    with MODEL_METADATA_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_resource(show_spinner="Loading model...")
def load_model():
    """Load the saved model artifact without retraining."""
    if not MODEL_PATH.exists():
        st.error(
            f"Model file not found: `{MODEL_PATH}`\n\n"
            "Run `notebooks/churn_prediction.ipynb` end-to-end to generate it, "
            "then restart the app."
        )
        st.stop()
    return joblib.load(MODEL_PATH)


def validate_batch_input(df: pd.DataFrame, feature_cols: list[str]) -> list[str]:
    """Return human-readable validation errors for uploaded batch data."""
    errors: list[str] = []
    missing_cols = [c for c in feature_cols if c not in df.columns]
    if missing_cols:
        errors.append(f"Missing required columns: {', '.join(missing_cols)}")
        return errors

    for col in ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]:
        values = pd.to_numeric(df[col], errors="coerce")
        bad_count = int(values.isna().sum())
        if bad_count:
            errors.append(f"`{col}` has {bad_count} non-numeric or missing value(s).")

    domain_checks = {
        col: allowed
        for col, allowed in CATEGORICAL_VALUE_OPTIONS.items()
        if col in df.columns
    }
    for col, allowed in domain_checks.items():
        invalid = sorted(set(df[col].dropna().astype(str)) - set(allowed))
        if invalid:
            shown = ", ".join(invalid[:5])
            suffix = "..." if len(invalid) > 5 else ""
            errors.append(f"`{col}` has invalid value(s): {shown}{suffix}")

    return errors


def sample_dataframe() -> pd.DataFrame:
    """Return app sample customers in model feature order."""
    return pd.DataFrame(SAMPLE_CUSTOMERS.values())[MODEL_FEATURES]


def risk_message(proba: float, threshold: float) -> tuple[str, str, str]:
    """Translate probability into a business-facing risk tier."""
    if proba >= 0.65:
        return "HIGH RISK", "Prioritize for retention review.", "error"
    if proba >= threshold:
        return "MEDIUM-HIGH RISK", "Consider proactive outreach.", "warning"
    return "LOW RISK", "No immediate outreach required.", "success"


def _select_index(options: list[Any], value: Any) -> int:
    """Return the Streamlit selectbox index for a default value."""
    return options.index(value) if value in options else 0


def main() -> None:
    """Render the Streamlit app."""
    st.set_page_config(
        page_title="Telecom Churn Predictor",
        page_icon="phone",
        layout="wide",
    )

    metadata = load_model_metadata()
    model = load_model()
    feature_cols = list(_metadata_value(metadata, "feature_names", MODEL_FEATURES))
    default_threshold = float(
        _metadata_value(metadata, "threshold", DEFAULT_DECISION_THRESHOLD)
    )
    default_metrics = _metadata_value(metadata, "metrics_at_default_threshold_050", {})
    selected_calibration = _metadata_value(metadata, "selected_calibration", "Isotonic")

    st.title("Telecom Customer Churn Predictor")
    st.caption(
        "Score customer churn probability, inspect risk tiers, and estimate "
        "retention campaign economics. The model is loaded from a saved artifact."
    )

    with st.sidebar:
        st.header("Settings")
        threshold = st.slider(
            "Decision threshold",
            min_value=0.05,
            max_value=0.90,
            value=default_threshold,
            step=0.01,
            help="Lower thresholds flag more customers and usually increase recall.",
        )
        st.caption(
            "The default threshold comes from model metadata. In the current "
            "notebook it is selected on validation data and evaluated once on the "
            "held-out test set."
        )
        st.divider()
        st.markdown("**Model details**")
        st.markdown(
            "- App framework: Streamlit\n"
            f"- Algorithm: LightGBM + {selected_calibration} calibration\n"
            f"- ROC-AUC: {_format_metric(default_metrics.get('roc_auc'))}\n"
            f"- PR-AUC: {_format_metric(default_metrics.get('pr_auc'))}\n"
            f"- Brier score: {_format_metric(default_metrics.get('brier_score'))}\n"
            f"- Validation-selected threshold: {_format_metric(default_threshold, digits=2)}\n"
            "- Features: 19 customer account and service attributes"
        )

    tab1, tab2, tab3 = st.tabs(
        ["Single Customer", "Batch CSV Scoring", "Retention ROI Simulator"]
    )

    with tab1:
        st.subheader("Customer Attributes")
        sample_name = st.selectbox("Sample profile", list(SAMPLE_CUSTOMERS.keys()))
        sample = SAMPLE_CUSTOMERS[sample_name]

        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("**Demographics and account**")
            gender_options = ["Male", "Female"]
            gender = st.selectbox(
                "Gender",
                gender_options,
                index=_select_index(gender_options, sample["gender"]),
                key="t1_gender",
            )
            senior_citizen = st.selectbox(
                "Senior Citizen",
                [0, 1],
                index=_select_index([0, 1], sample["SeniorCitizen"]),
                format_func=lambda x: "Yes" if x else "No",
                key="t1_sc",
            )
            yes_no = ["Yes", "No"]
            partner = st.selectbox(
                "Partner",
                yes_no,
                index=_select_index(yes_no, sample["Partner"]),
                key="t1_partner",
            )
            dependents = st.selectbox(
                "Dependents",
                ["No", "Yes"],
                index=_select_index(["No", "Yes"], sample["Dependents"]),
                key="t1_dep",
            )
            tenure = st.slider(
                "Tenure (months)", 0, 72, int(sample["tenure"]), key="t1_tenure"
            )
            monthly_charges = st.number_input(
                "Monthly Charges ($)",
                0.0,
                200.0,
                float(sample["MonthlyCharges"]),
                step=1.0,
                key="t1_mc",
            )
            total_charges = st.number_input(
                "Total Charges ($)",
                0.0,
                10_000.0,
                float(sample["TotalCharges"]),
                step=10.0,
                key="t1_tc",
            )

        with col2:
            st.markdown("**Phone and internet services**")
            phone_service = st.selectbox(
                "Phone Service",
                ["Yes", "No"],
                index=_select_index(["Yes", "No"], sample["PhoneService"]),
                key="t1_ps",
            )
            multiple_lines_options = ["No", "Yes", "No phone service"]
            multiple_lines = st.selectbox(
                "Multiple Lines",
                multiple_lines_options,
                index=_select_index(multiple_lines_options, sample["MultipleLines"]),
                key="t1_ml",
            )
            internet_options = ["Fiber optic", "DSL", "No"]
            internet_service = st.selectbox(
                "Internet Service",
                internet_options,
                index=_select_index(internet_options, sample["InternetService"]),
                key="t1_is",
            )
            internet_service_options = ["No", "Yes", "No internet service"]
            online_security = st.selectbox(
                "Online Security",
                internet_service_options,
                index=_select_index(internet_service_options, sample["OnlineSecurity"]),
                key="t1_os",
            )
            online_backup = st.selectbox(
                "Online Backup",
                internet_service_options,
                index=_select_index(internet_service_options, sample["OnlineBackup"]),
                key="t1_ob",
            )
            device_protection = st.selectbox(
                "Device Protection",
                internet_service_options,
                index=_select_index(
                    internet_service_options, sample["DeviceProtection"]
                ),
                key="t1_dp",
            )

        with col3:
            st.markdown("**Support, streaming, and contract**")
            tech_support = st.selectbox(
                "Tech Support",
                internet_service_options,
                index=_select_index(internet_service_options, sample["TechSupport"]),
                key="t1_ts",
            )
            streaming_tv = st.selectbox(
                "Streaming TV",
                internet_service_options,
                index=_select_index(internet_service_options, sample["StreamingTV"]),
                key="t1_stv",
            )
            streaming_movies = st.selectbox(
                "Streaming Movies",
                internet_service_options,
                index=_select_index(internet_service_options, sample["StreamingMovies"]),
                key="t1_sm",
            )
            contract_options = ["Month-to-month", "One year", "Two year"]
            contract = st.selectbox(
                "Contract",
                contract_options,
                index=_select_index(contract_options, sample["Contract"]),
                key="t1_contract",
            )
            paperless_billing = st.selectbox(
                "Paperless Billing",
                ["Yes", "No"],
                index=_select_index(["Yes", "No"], sample["PaperlessBilling"]),
                key="t1_pb",
            )
            payment_options = [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ]
            payment_method = st.selectbox(
                "Payment Method",
                payment_options,
                index=_select_index(payment_options, sample["PaymentMethod"]),
                key="t1_pm",
            )

        st.divider()
        if st.button("Predict Churn Risk", type="primary", use_container_width=True):
            row = pd.DataFrame(
                [
                    {
                        "gender": gender,
                        "SeniorCitizen": int(senior_citizen),
                        "Partner": partner,
                        "Dependents": dependents,
                        "tenure": tenure,
                        "PhoneService": phone_service,
                        "MultipleLines": multiple_lines,
                        "InternetService": internet_service,
                        "OnlineSecurity": online_security,
                        "OnlineBackup": online_backup,
                        "DeviceProtection": device_protection,
                        "TechSupport": tech_support,
                        "StreamingTV": streaming_tv,
                        "StreamingMovies": streaming_movies,
                        "Contract": contract,
                        "PaperlessBilling": paperless_billing,
                        "PaymentMethod": payment_method,
                        "MonthlyCharges": monthly_charges,
                        "TotalCharges": total_charges,
                    }
                ]
            )[feature_cols]

            proba = float(model.predict_proba(row)[0, 1])
            tier, action, color = risk_message(proba, threshold)

            col_m, col_r = st.columns([1, 2])
            with col_m:
                st.metric("Churn Probability", f"{proba:.1%}")
            with col_r:
                st.progress(min(proba, 1.0))

            getattr(st, color)(f"**{tier}** - {action}")

            with st.expander("Business interpretation"):
                st.markdown(
                    f"The active decision threshold is **{threshold:.2f}**. "
                    "Customers above the threshold are candidates for retention "
                    "review. Lower thresholds flag more customers and usually "
                    "increase recall at the cost of more false positives."
                )

    with tab2:
        st.subheader("Batch CSV Scoring")
        st.markdown(
            "Upload a CSV file with one customer per row. The file must contain "
            "the 19 model features shown below. The output appends "
            "`churn_probability` and `churn_flag` columns."
        )

        with st.expander("Expected columns and sample rows"):
            st.code(", ".join(feature_cols))
            st.dataframe(sample_dataframe(), use_container_width=True)
            st.caption(
                "Use `data/raw/customer_churn_data.csv` as a template after "
                "dropping `customerID` and `Churn`."
            )

        uploaded = st.file_uploader(
            "Upload customer CSV", type=["csv"], key="batch_upload"
        )

        if uploaded is not None:
            try:
                df_raw = pd.read_csv(uploaded)
            except Exception as exc:
                st.error(f"Could not read CSV: {exc}")
                st.stop()

            validation_errors = validate_batch_input(df_raw, feature_cols)
            if validation_errors:
                for error in validation_errors:
                    st.error(error)
            else:
                extra_cols = [
                    c
                    for c in df_raw.columns
                    if c not in feature_cols and c not in ("customerID", "Churn")
                ]
                if extra_cols:
                    st.info(
                        f"Extra columns found and preserved: {', '.join(extra_cols)}"
                    )

                with st.spinner("Scoring all customers..."):
                    x_batch = df_raw[feature_cols].copy()
                    for col in [
                        "SeniorCitizen",
                        "tenure",
                        "MonthlyCharges",
                        "TotalCharges",
                    ]:
                        x_batch[col] = pd.to_numeric(x_batch[col], errors="raise")
                    probas = model.predict_proba(x_batch)[:, 1]
                    flags = (probas >= threshold).astype(int)

                    df_out = df_raw.copy()
                    df_out.insert(0, "churn_flag", flags)
                    df_out.insert(0, "churn_probability", probas.round(4))

                n_total = len(df_out)
                n_flagged = int(flags.sum())
                st.success(
                    f"Scored {n_total:,} customers; {n_flagged:,} flagged "
                    f"({n_flagged / n_total:.1%}) at threshold {threshold:.2f}."
                )

                col_a, col_b, col_c = st.columns(3)
                col_a.metric("Total customers", f"{n_total:,}")
                col_b.metric("Flagged", f"{n_flagged:,}")
                col_c.metric("Average churn probability", f"{probas.mean():.1%}")

                st.dataframe(
                    df_out[
                        ["churn_probability", "churn_flag"] + feature_cols[:5]
                    ].head(50),
                    use_container_width=True,
                )
                if n_total > 50:
                    st.caption(f"Showing first 50 rows of {n_total:,}.")

                csv_bytes = df_out.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="Download scored CSV",
                    data=csv_bytes,
                    file_name="churn_scores.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
        else:
            st.info("Upload a CSV file above to score a customer list.")

    with tab3:
        st.subheader("Retention ROI Simulator")
        st.markdown(
            "Estimate retention campaign economics by adjusting the assumptions "
            "below. These are scenario-planning inputs, not measured campaign outcomes."
        )

        st.divider()
        col_l, col_r = st.columns([1, 1])

        with col_l:
            st.markdown("**Campaign assumptions**")
            n_contacts = st.number_input(
                "Number of customers to contact",
                min_value=1,
                max_value=10_000,
                value=300,
                step=10,
                help="Number of top-risk customers selected for outreach.",
            )
            uplift_rate = (
                st.slider(
                    "Incremental save rate (%)",
                    min_value=1,
                    max_value=50,
                    value=12,
                    help="Share of true churners retained because of outreach.",
                )
                / 100.0
            )
            cost_per_contact = st.number_input(
                "Cost per contact ($)",
                min_value=0.0,
                max_value=100.0,
                value=3.0,
                step=0.5,
            )

        with col_r:
            st.markdown("**Customer economics**")
            margin_per_month = st.number_input(
                "Monthly margin per saved customer ($)",
                min_value=1.0,
                max_value=500.0,
                value=35.0,
                step=5.0,
            )
            months_retained = st.slider(
                "Expected retention duration (months)",
                min_value=1,
                max_value=24,
                value=6,
            )
            churn_rate_contact_list = (
                st.slider(
                    "Assumed churn rate in contact list (%)",
                    min_value=10,
                    max_value=100,
                    value=55,
                    help="Expected true churn concentration among selected customers.",
                )
                / 100.0
            )

        actual_churners_in_list = int(round(n_contacts * churn_rate_contact_list))
        expected_saves = actual_churners_in_list * uplift_rate
        gross_value = expected_saves * margin_per_month * months_retained
        campaign_cost = n_contacts * cost_per_contact
        net_value = gross_value - campaign_cost
        roi_pct = (net_value / campaign_cost * 100) if campaign_cost > 0 else 0.0
        cost_per_save = campaign_cost / max(expected_saves, 1)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Expected saves", f"{expected_saves:.1f}")
        m2.metric("Gross retention value", f"${gross_value:,.0f}")
        m3.metric("Campaign cost", f"${campaign_cost:,.0f}")
        m4.metric(
            "Net value",
            f"${net_value:,.0f}",
            delta=f"{roi_pct:.0f}% ROI",
            delta_color="normal" if net_value >= 0 else "inverse",
        )

        st.divider()
        st.markdown("**Net value vs. campaign size**")

        contact_range = np.arange(10, min(n_contacts * 3, 5001), 10)
        sweep = []
        for n in contact_range:
            churners = n * churn_rate_contact_list
            saves = churners * uplift_rate
            gross = saves * margin_per_month * months_retained
            cost = n * cost_per_contact
            net = gross - cost
            sweep.append(
                {
                    "Contacts": int(n),
                    "Net value ($)": round(net, 2),
                    "Gross value ($)": round(gross, 2),
                    "Campaign cost ($)": round(cost, 2),
                }
            )

        sweep_df = pd.DataFrame(sweep).set_index("Contacts")
        st.line_chart(
            sweep_df[["Net value ($)", "Gross value ($)", "Campaign cost ($)"]]
        )

        st.caption(
            f"At {n_contacts:,} contacts: about {actual_churners_in_list} churners "
            f"in the list, {expected_saves:.1f} expected saves, "
            f"${gross_value:,.0f} gross value, ${campaign_cost:,.0f} cost, "
            f"${net_value:,.0f} net value, {roi_pct:.0f}% ROI, "
            f"and ${cost_per_save:.2f} per expected save."
        )

        with st.expander("Methodology notes"):
            st.markdown(
                "- Uplift rate is the incremental save rate from outreach.\n"
                "- Churn rate in the contact list depends on model lift at the "
                "chosen list size.\n"
                "- Gross value = expected_saves * monthly_margin * months_retained.\n"
                "- Net value = gross_value - campaign_cost.\n"
                "- These projections assume a static customer base."
            )

    st.divider()
    st.caption(
        "Built by Andrey Loskutov | "
        "[GitHub](https://github.com/andreyloskutov) | "
        "Stack: Python, LightGBM, Optuna, Streamlit"
    )


if __name__ == "__main__":
    main()
