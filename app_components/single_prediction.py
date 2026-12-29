
from datetime import datetime
from pathlib import Path

import streamlit as st

from app_components.feature_adapter import (
    prepare_single_transaction,
    VALID_TRANSACTION_TYPES,
    VALID_LOCATION_CATEGORIES,
    VALID_DEVICE_TYPES,
)


# ============================================================
# 1. Deployment Configuration
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]

DEPLOYMENT_DIR = (
    BASE_DIR / "artifacts" / "deployment"
)


# ============================================================
# 2. Cached Prediction Engine
# ============================================================

@st.cache_resource(show_spinner=False)
def load_predictor():
    """
    Load the existing deployment model once and reuse it
    across Streamlit reruns.
    """

    from src.inference.predictor import (
        FraudShieldPredictor
    )

    return FraudShieldPredictor(DEPLOYMENT_DIR)


# ============================================================
# 3. Single Transaction Prediction
# ============================================================

def predict_transaction(transaction, mode=None):
    """
    Perform feature engineering and generate a prediction
    using the selected frozen operating mode.
    """

    engineered_df = prepare_single_transaction(
        transaction
    )

    predictor = load_predictor()

    model_input = engineered_df.iloc[0].to_dict()

    result = predictor.predict_one(
        model_input,
        mode=mode,
    )

    return result, engineered_df


# ============================================================
# 4. Display Prediction Results
# ============================================================

def display_prediction_result(
    result,
    engineered_df,
):

    st.divider()

    st.subheader("Transaction Risk Assessment")

    probability = float(
        result["Fraud_Probability"]
    )

    predicted_class = int(
        result["Predicted_Class"]
    )

    threshold = float(
        result["Decision_Threshold"]
    )

    # --------------------------------------------------------
    # Classification Result
    # --------------------------------------------------------

    if predicted_class == 1:

        st.error(
            "🚨 Flag for Review"
        )

        st.write(
            "The transaction exceeds or meets the model's "
            "fraud decision threshold. Further review is "
            "recommended."
        )

    else:

        st.success(
            "✅ Not Flagged"
        )

        st.write(
            "The transaction falls below the selected "
            "fraud decision threshold. This does not "
            "guarantee that the transaction is legitimate."
        )

    # --------------------------------------------------------
    # Prediction Metrics
    # --------------------------------------------------------

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Fraud Probability",
            f"{probability * 100:.2f}%",
        )

    with col2:
        st.metric(
            "Decision Threshold",
            f"{threshold * 100:.2f}%",
        )

    with col3:
        st.metric(
            "Predicted Class",
            predicted_class,
        )

    # --------------------------------------------------------
    # Probability Display
    # --------------------------------------------------------

    from app_components.probability_visualization import (
        render_probability_visualization
    )

    render_probability_visualization(result)

    # --------------------------------------------------------
    # Model Information
    # --------------------------------------------------------

    st.subheader("Prediction Details")

    model_col1, model_col2 = st.columns(2)

    with model_col1:

        st.write(
            "**Operating Mode:**",
            str(result["Operating_Mode"])
            .replace("_", " ")
            .title(),
        )

        st.write(
            "**Decision:**",
            result["Decision"],
        )

    with model_col2:

        st.write(
            "**Model Version:**",
            result["Model_Version"],
        )

        st.write(
            "**Raw ANN Score:**",
            f"{result['Raw_ANN_Score']:.6f}",
        )

    # --------------------------------------------------------
    # Automatically Engineered Features
    # --------------------------------------------------------

    with st.expander(
        "View Engineered Model Input Features"
    ):

        st.dataframe(
            engineered_df.T.rename(
                columns={0: "Value"}
            ),
        )

        st.caption(
            "These 12 features are passed to the "
            "saved model preprocessor."
        )

    from app_components.report_exports import (
        render_single_exports
    )

    render_single_exports(
        result,
        engineered_df,
    )

    st.warning(
        "FraudShield AI is an educational prototype "
        "trained on synthetic data. Predictions should "
        "not be used to automatically approve, block, "
        "or reject real financial transactions."
    )


# ============================================================
# 5. Streamlit Prediction Page
# ============================================================

def render_single_prediction():

    st.title("Single Transaction Analysis")

    st.write(
        "Enter financial transaction details to estimate "
        "fraud probability using the trained FraudShield "
        "AI model."
    )

    st.info(
        "The application automatically generates the "
        "required model features from your inputs."
    )

    # --------------------------------------------------------
    # Transaction Input Form
    # --------------------------------------------------------

    with st.form("single_transaction_form"):

        st.subheader("Transaction Details")

        col1, col2 = st.columns(2)

        with col1:

            transaction_amount = st.number_input(
                "Transaction Amount",
                min_value=0.01,
                value=25000.00,
                step=100.00,
                format="%.2f",
                help="Amount involved in the transaction.",
            )

            transaction_date = st.date_input(
                "Transaction Date",
                value=datetime.now().date(),
            )

            account_age = st.number_input(
                "Account Age (Days)",
                min_value=1,
                value=365,
                step=1,
            )

            location_category = st.selectbox(
                "Location Category",
                VALID_LOCATION_CATEGORIES,
            )

            previous_fraud_count = st.number_input(
                "Previous Fraud Count",
                min_value=0,
                value=0,
                step=1,
            )

        with col2:

            transaction_type = st.selectbox(
                "Transaction Type",
                VALID_TRANSACTION_TYPES,
            )

            transaction_time = st.time_input(
                "Transaction Time",
                value=datetime.now().time().replace(
                    second=0,
                    microsecond=0,
                ),
            )

            transaction_frequency = st.number_input(
                "Transaction Frequency",
                min_value=0,
                value=4,
                step=1,
                help=(
                    "Transaction frequency using the "
                    "same definition as the training data."
                ),
            )

            device_type = st.selectbox(
                "Device Type",
                VALID_DEVICE_TYPES,
            )

        st.divider()

        st.subheader("Fraud Detection Strategy")

        operating_modes = {
            "recall_oriented": "Recall Oriented",
            "f1_optimized": "F1 Optimized",
            "default": "Default",
        }

        selected_mode = st.selectbox(
            "Operating Mode",
            options=list(operating_modes.keys()),
            format_func=lambda mode: operating_modes[mode],
            index=0,
            key="single_operating_mode",
            help=(
                "Recall Oriented prioritizes fraud detection. "
                "F1 Optimized balances precision and recall. "
                "Default uses a conventional 50% threshold."
            ),
        )

        st.caption(
            "Changing the operating mode changes the "
            "decision threshold, not the estimated fraud "
            "probability."
        )

        st.caption(
            "Independent test metrics apply to the frozen "
            "Recall Oriented mode. Alternative modes were "
            "evaluated on validation data."
        )

        submitted = st.form_submit_button(
            "Analyze Transaction",
            type="primary",
            use_container_width=True,
        )

    # --------------------------------------------------------
    # Handle Prediction Request
    # --------------------------------------------------------

    if submitted:

        st.session_state.pop(
            "single_prediction_result",
            None,
        )

        timestamp = datetime.combine(
            transaction_date,
            transaction_time,
        )

        transaction = {
            "Transaction_Amount":
                float(transaction_amount),

            "Transaction_Type":
                transaction_type,

            "Transaction_Time":
                timestamp,

            "Account_Age":
                int(account_age),

            "Transaction_Frequency":
                int(transaction_frequency),

            "Location_Category":
                location_category,

            "Device_Type":
                device_type,

            "Previous_Fraud_Count":
                int(previous_fraud_count),
        }

        try:

            with st.spinner(
                "Analyzing transaction..."
            ):

                result, engineered_df = (
                    predict_transaction(
                        transaction,
                        mode=selected_mode,
                    )
                )

                st.session_state[
                    "single_prediction_result"
                ] = (
                    result,
                    engineered_df,
                )

        except ValueError as error:

            st.error(
                f"Invalid transaction input: {error}"
            )

        except Exception as error:

            st.error(
                f"Prediction failed: {error}"
            )

    # --------------------------------------------------------
    # Display Latest Successful Prediction
    # --------------------------------------------------------

    if "single_prediction_result" in st.session_state:

        result, engineered_df = st.session_state[
            "single_prediction_result"
        ]

        st.caption(
            "Results correspond to the most recently "
            "submitted transaction."
        )

        display_prediction_result(
            result,
            engineered_df,
        )
