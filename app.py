import hashlib
import json
from pathlib import Path

import pandas as pd
import streamlit as st


# --------------------------------------------------
# Project paths
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

DEPLOYMENT_DIR = (
    BASE_DIR / "artifacts" / "deployment"
)

CONFIG_PATH = (
    DEPLOYMENT_DIR / "deployment_config.json"
)

METRICS_PATH = (
    DEPLOYMENT_DIR / "test_metrics.json"
)

MANIFEST_PATH = (
    DEPLOYMENT_DIR / "manifest.json"
)


# --------------------------------------------------
# Streamlit page configuration
# --------------------------------------------------

st.set_page_config(
    page_title="FraudShield AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# Apply FraudShield AI global styling

from app_components.ui_styles import apply_global_styles

apply_global_styles()



# --------------------------------------------------
# Utility functions
# --------------------------------------------------

def load_json(path):

    with open(path, "r", encoding="utf-8") as file:

        return json.load(file)


def calculate_sha256(path):

    sha256 = hashlib.sha256()

    with open(path, "rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):

            sha256.update(chunk)

    return sha256.hexdigest()


def verify_deployment():

    manifest = load_json(
        MANIFEST_PATH
    )

    for filename, record in (
        manifest["files"].items()
    ):

        path = (
            DEPLOYMENT_DIR / filename
        ).resolve()

        if not path.is_relative_to(
            DEPLOYMENT_DIR.resolve()
        ):

            raise ValueError(
                "Invalid artifact path."
            )

        if not path.is_file():

            raise FileNotFoundError(
                f"Missing artifact: {filename}"
            )

        if path.stat().st_size != (
            record["size_bytes"]
        ):

            raise ValueError(
                f"Artifact size mismatch: {filename}"
            )

        if calculate_sha256(path) != (
            record["sha256"]
        ):

            raise ValueError(
                f"Artifact checksum mismatch: {filename}"
            )

    return manifest


# --------------------------------------------------
# Load application configuration
# --------------------------------------------------

try:

    manifest = verify_deployment()

    config = load_json(
        CONFIG_PATH
    )

    test_summary = load_json(
        METRICS_PATH
    )

    metrics = test_summary[
        "metrics"
    ]

except Exception as error:

    st.error(
        f"Unable to initialize FraudShield AI: {error}"
    )

    st.stop()


# --------------------------------------------------
# Sidebar
# --------------------------------------------------

with st.sidebar:

    st.title("🛡️ FraudShield AI")

    st.caption(
        "Intelligent Financial Fraud Detection"
    )

    st.divider()

    st.subheader("Navigation")

    selected_page = st.radio(
        "Select Page",
        [
            "Overview",
            "Single Transaction Analysis",
            "Batch Transaction Analysis",
            "Model Performance",
        ],
        label_visibility="collapsed",
        key="main_navigation",
    )

    st.divider()

    st.subheader("System Status")

    st.success(
        "Deployment artifacts verified"
    )

    st.write(
        f"**Model Version:** "
        f"{config['model_version']}"
    )

    st.write(
        f"**Calibration:** "
        f"{config['calibration']}"
    )

    st.write(
        "**Primary Strategy:** Recall Oriented"
    )

    st.write(
        f"**Input Features:** "
        f"{config['raw_feature_count']}"
    )

    st.divider()

    st.caption(
        "Developed by Farzin Mansoor"
    )

    st.caption(
        "B.E. Computer Science and Engineering"
    )

    st.caption(
        "Artificial Intelligence & Machine Learning"
    )


# --------------------------------------------------
# Main application header
# --------------------------------------------------


# Application page routing
if selected_page == "Single Transaction Analysis":

    from app_components.single_prediction import (
        render_single_prediction
    )

    render_single_prediction()

    st.stop()


if selected_page == "Batch Transaction Analysis":

    from app_components.batch_prediction import (
        render_batch_prediction
    )

    render_batch_prediction()

    st.stop()


if selected_page == "Model Performance":

    from app_components.model_performance import (
        render_model_performance
    )

    render_model_performance(metrics)

    st.stop()


st.title("FraudShield AI")

st.markdown(
    "### Financial Fraud Detection Dashboard"
)

st.caption(
    "Machine learning and deep learning-based "
    "transaction risk assessment."
)

st.info(
    "Educational prototype trained on synthetic "
    "financial transactions. Predictions are intended "
    "for demonstration and human review, not automatic "
    "financial decisions."
)


# --------------------------------------------------
# Model performance overview
# --------------------------------------------------

st.subheader(
    "Independent Test Performance"
)

col1, col2, col3, col4 = st.columns(4)

with col1:

    st.metric(
        label="Fraud Recall",
        value=f"{metrics['Recall']:.2%}",
    )

with col2:

    st.metric(
        label="ROC-AUC",
        value=f"{metrics['ROC_AUC']:.4f}",
    )

with col3:

    st.metric(
        label="Accuracy",
        value=f"{metrics['Accuracy']:.2%}",
    )

with col4:

    st.metric(
        label="Precision",
        value=f"{metrics['Precision']:.2%}",
    )


col5, col6, col7, col8 = st.columns(4)

with col5:

    st.metric(
        label="Test Transactions",
        value=f"{test_summary['samples']:,}",
    )

with col6:

    actual_fraud = (
        metrics["True_Positives"]
        + metrics["False_Negatives"]
    )

    st.metric(
        label="Fraud Detected",
        value=(
            f"{metrics['True_Positives']}"
            f" / {actual_fraud}"
        ),
    )

with col7:

    st.metric(
        label="Alert Rate",
        value=f"{metrics['Alert_Rate']:.2%}",
    )

with col8:

    st.metric(
        label="Illustrative Cost Reduction",
        value=(
            f"{metrics['Cost_Reduction_Percent']:.2f}%"
        ),
    )

st.caption(
    "All displayed test metrics correspond to the "
    "frozen recall-oriented operating mode. "
    "Cost reductions are based on hypothetical "
    "relative cost assumptions."
)

st.divider()


# --------------------------------------------------
# Prediction outcome visualization
# --------------------------------------------------

left_col, right_col = st.columns(
    [3, 2]
)

with left_col:

    st.subheader(
        "Transaction Classification Results"
    )

    outcome_data = pd.DataFrame({
        "Outcome": [
            "True Negative",
            "False Positive",
            "False Negative",
            "True Positive",
        ],
        "Transactions": [
            metrics["True_Negatives"],
            metrics["False_Positives"],
            metrics["False_Negatives"],
            metrics["True_Positives"],
        ],
    })

    st.bar_chart(
        outcome_data.set_index("Outcome")
    )


with right_col:

    st.subheader(
        "Confusion Matrix"
    )

    confusion_table = pd.DataFrame(
        [
            [
                metrics["True_Negatives"],
                metrics["False_Positives"],
            ],
            [
                metrics["False_Negatives"],
                metrics["True_Positives"],
            ],
        ],
        columns=[
            "Predicted Legitimate",
            "Predicted Fraudulent",
        ],
        index=[
            "Actual Legitimate",
            "Actual Fraudulent",
        ],
    )

    st.dataframe(
        confusion_table
    )

    st.warning(
        f"{metrics['False_Positives']} legitimate "
        "transactions were incorrectly flagged "
        "in independent testing."
    )

st.divider()


# --------------------------------------------------
# Final model configuration
# --------------------------------------------------

st.subheader("Model Information")

model_information = pd.DataFrame({
    "Property": [
        "Model",
        "Version",
        "Calibration",
        "Primary Operating Mode",
        "Decision Threshold",
        "Engineered Input Features",
        "Processed Input Features",
        "Model Parameters",
        "Average Precision",
        "Brier Score",
        "Log Loss",
    ],
    "Value": [
        config["model_name"],
        config["model_version"],
        config["calibration"],
        "Recall Oriented",
        f"{config['primary_threshold']:.10f}",
        str(config["raw_feature_count"]),
        str(config["processed_feature_count"]),
        str(config["model_parameters"]),
        f"{metrics['Average_Precision']:.6f}",
        f"{metrics['Brier_Score']:.6f}",
        f"{metrics['Log_Loss']:.6f}",
    ],
})

st.dataframe(
    model_information,
    hide_index=True,
)


# --------------------------------------------------
# Model limitations
# --------------------------------------------------

with st.expander(
    "Model Limitations and Responsible Usage"
):

    for limitation in config[
        "limitations"
    ]:

        st.markdown(
            f"- {limitation}"
        )

    st.markdown(
        """
        - A flagged transaction is not necessarily fraudulent.
        - An unflagged transaction is not guaranteed to be legitimate.
        - The model requires further evaluation before real-world use.
        """
    )


# --------------------------------------------------
# Footer
# --------------------------------------------------

st.divider()

st.caption(
    "FraudShield AI v1.0.0 | "
    "Developed by Farzin Mansoor | "
    "AI/ML Internship Project"
)