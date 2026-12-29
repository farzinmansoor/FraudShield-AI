
import csv
import io

import numpy as np
import pandas as pd
import streamlit as st

from matplotlib.figure import Figure

from app_components.feature_adapter import (
    REQUIRED_INPUT_FIELDS,
    prepare_batch_transactions,
)

from app_components.single_prediction import (
    load_predictor,
)


# ============================================================
# 1. Batch Configuration
# ============================================================

MAX_TRANSACTIONS = 5000
MAX_FILE_SIZE_MB = 10

OPERATING_MODES = {
    "recall_oriented": "Recall Oriented",
    "f1_optimized": "F1 Optimized",
    "default": "Default",
}

PREDICTION_COLUMNS = [
    "Raw_ANN_Score",
    "Fraud_Probability",
    "Fraud_Probability_Percent",
    "Predicted_Class",
    "Decision_Threshold",
    "Operating_Mode",
    "Decision",
    "Model_Version",
]


# ============================================================
# 2. Read and Validate Uploaded CSV
# ============================================================

def read_transaction_csv(file_bytes):

    if not file_bytes:

        raise ValueError(
            "The uploaded file is empty."
        )

    if len(file_bytes) > MAX_FILE_SIZE_MB * 1024 * 1024:

        raise ValueError(
            f"File size exceeds {MAX_FILE_SIZE_MB} MB."
        )

    try:

        content = file_bytes.decode("utf-8-sig")

    except UnicodeDecodeError:

        raise ValueError(
            "Please upload a UTF-8 encoded CSV file."
        ) from None

    try:

        reader = csv.reader(
            io.StringIO(content),
            strict=True,
        )

        header = next(reader, None)

        if not header:

            raise ValueError(
                "The CSV file has no column headers."
            )

        if len(header) != len(set(header)):

            raise ValueError(
                "Duplicate column names are not allowed."
            )

        missing_columns = [
            column
            for column in REQUIRED_INPUT_FIELDS
            if column not in header
        ]

        if missing_columns:

            raise ValueError(
                f"Missing required columns: "
                f"{missing_columns}"
            )

        records = []

        for row_number, row in enumerate(
            reader,
            start=2,
        ):

            if not row:
                continue

            if len(row) != len(header):

                raise ValueError(
                    f"Invalid number of columns "
                    f"in CSV row {row_number}."
                )

            records.append(row)

            if len(records) > MAX_TRANSACTIONS:

                raise ValueError(
                    f"Maximum {MAX_TRANSACTIONS} "
                    f"transactions are allowed."
                )

    except csv.Error as error:

        raise ValueError(
            f"Invalid CSV format: {error}"
        ) from error

    if not records:

        raise ValueError(
            "The CSV contains no transaction records."
        )

    return pd.DataFrame(
        records,
        columns=header,
    )


# ============================================================
# 3. Generate Batch Predictions
# ============================================================

def predict_batch(
    transactions,
    mode="recall_oriented",
    predictor=None,
):

    if mode not in OPERATING_MODES:

        raise ValueError(
            f"Invalid operating mode: {mode}"
        )

    if len(transactions) > MAX_TRANSACTIONS:

        raise ValueError(
            f"Maximum {MAX_TRANSACTIONS} "
            f"transactions are allowed."
        )

    engineered = prepare_batch_transactions(
        transactions
    )

    if predictor is None:

        predictor = load_predictor()

    predictions = predictor.predict(
        engineered,
        mode=mode,
    )

    predictions = pd.DataFrame(
        predictions
    ).reset_index(drop=True)

    missing_outputs = [
        column
        for column in PREDICTION_COLUMNS
        if column not in predictions.columns
    ]

    if missing_outputs:

        raise RuntimeError(
            f"Missing prediction outputs: "
            f"{missing_outputs}"
        )

    if len(predictions) != len(transactions):

        raise RuntimeError(
            "Prediction row count does not match "
            "the transaction count."
        )

    probabilities = predictions[
        "Fraud_Probability"
    ].to_numpy(dtype=float)

    thresholds = predictions[
        "Decision_Threshold"
    ].to_numpy(dtype=float)

    predicted_classes = predictions[
        "Predicted_Class"
    ].to_numpy(dtype=int)

    if not np.isfinite(probabilities).all():

        raise RuntimeError(
            "Invalid fraud probabilities detected."
        )

    if (
        (probabilities < 0).any()
        or (probabilities > 1).any()
    ):

        raise RuntimeError(
            "Fraud probability is outside [0, 1]."
        )

    if (
        not np.isfinite(thresholds).all()
        or (thresholds < 0).any()
        or (thresholds > 1).any()
    ):

        raise RuntimeError(
            "Invalid decision thresholds detected."
        )

    expected_classes = (
        probabilities >= thresholds
    ).astype(int)

    if not np.array_equal(
        expected_classes,
        predicted_classes,
    ):

        raise RuntimeError(
            "Classification verification failed."
        )

    original_columns = REQUIRED_INPUT_FIELDS.copy()

    if "Transaction_ID" in transactions.columns:

        original_columns.insert(
            0,
            "Transaction_ID",
        )

    original = transactions[
        original_columns
    ].reset_index(drop=True).copy()

    original.insert(
        0,
        "Input_Row",
        np.arange(1, len(original) + 1),
    )

    results = pd.concat(
        [
            original,
            predictions[PREDICTION_COLUMNS],
        ],
        axis=1,
    )

    return results


# ============================================================
# 4. Calculate Batch Summary
# ============================================================

def calculate_batch_summary(results):

    total = len(results)

    if total == 0:

        raise ValueError(
            "No prediction results available."
        )

    flagged = int(
        (results["Predicted_Class"] == 1).sum()
    )

    not_flagged = int(
        (results["Predicted_Class"] == 0).sum()
    )

    return {
        "Total_Transactions": total,
        "Flagged": flagged,
        "Not_Flagged": not_flagged,
        "Alert_Rate": flagged / total,
        "Mean_Probability": float(
            results["Fraud_Probability"].mean()
        ),
    }


# ============================================================
# 5. Display Classification Distribution
# ============================================================

def display_batch_chart(summary):

    figure = Figure(
        figsize=(5, 3.5),
        facecolor="#0B1120",
    )

    ax = figure.add_subplot(111)

    ax.set_facecolor("#0B1120")

    ax.pie(
        [
            summary["Flagged"],
            summary["Not_Flagged"],
        ],
        labels=None,
        colors=[
            "#EF4444",
            "#2DD4BF",
        ],
        startangle=90,
        wedgeprops={
            "width": 0.32,
            "edgecolor": "#0B1120",
        },
    )

    ax.text(
        0,
        0.08,
        str(summary["Total_Transactions"]),
        ha="center",
        va="center",
        fontsize=24,
        fontweight="bold",
        color="#F1F5F9",
    )

    ax.text(
        0,
        -0.20,
        "Transactions",
        ha="center",
        fontsize=10,
        color="#94A3B8",
    )

    ax.legend(
        [
            "Flagged for Review",
            "Not Flagged",
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, -0.10),
        frameon=False,
        labelcolor="#CBD5E1",
    )

    figure.tight_layout()

    st.pyplot(figure)


# ============================================================
# 6. Display Batch Prediction Results
# ============================================================

def display_batch_results(
    results,
    filename,
):

    summary = calculate_batch_summary(
        results
    )

    st.divider()

    st.subheader(
        "Batch Analysis Results"
    )

    st.caption(
        f"Results for the most recently analyzed file: "
        f"{filename}"
    )

    st.write(
        "**Operating Mode:**",
        str(results["Operating_Mode"].iloc[0])
        .replace("_", " ")
        .title(),
    )

    st.write(
        "**Decision Threshold:**",
        f"{results['Decision_Threshold'].iloc[0]:.2%}",
    )

    col1, col2, col3, col4 = st.columns(4)

    with col1:

        st.metric(
            "Total Transactions",
            summary["Total_Transactions"],
        )

    with col2:

        st.metric(
            "Flagged for Review",
            summary["Flagged"],
        )

    with col3:

        st.metric(
            "Not Flagged",
            summary["Not_Flagged"],
        )

    with col4:

        st.metric(
            "Alert Rate",
            f"{summary['Alert_Rate']:.2%}",
        )

    chart_col, info_col = st.columns(2)

    with chart_col:

        display_batch_chart(summary)

    with info_col:

        st.subheader(
            "Batch Risk Summary"
        )

        st.metric(
            "Mean Fraud Probability",
            f"{summary['Mean_Probability']:.2%}",
        )

        st.caption(
            "Alert rate represents the proportion of "
            "transactions flagged for review. It is not "
            "the actual fraud rate."
        )

    st.subheader(
        "Transaction Prediction Records"
    )

    flagged_only = st.checkbox(
        "Show only flagged transactions"
    )

    display_results = results.copy()

    if flagged_only:

        display_results = display_results[
            display_results["Predicted_Class"] == 1
        ]

    display_results = display_results.sort_values(
        "Fraud_Probability",
        ascending=False,
    )

    st.dataframe(
        display_results,
        hide_index=True,
        column_config={
            "Fraud_Probability_Percent":
                st.column_config.NumberColumn(
                    "Fraud Probability (%)",
                    format="%.2f",
                ),
        },
    )

    st.caption(
        f"Displaying {len(display_results)} of "
        f"{len(results)} transactions."
    )

    from app_components.report_exports import (
        render_batch_exports
    )

    render_batch_exports(
        results,
        summary,
    )

    st.warning(
        "Educational model trained on synthetic data. "
        "Flagged transactions require human review. "
        "These results do not confirm actual fraud "
        "or authorize financial decisions."
    )


# ============================================================
# 7. Batch Transaction Analysis Page
# ============================================================

def render_batch_prediction():

    st.title(
        "Batch Transaction Analysis"
    )

    st.write(
        "Upload a CSV file containing multiple "
        "transactions to generate batch fraud predictions."
    )

    with st.expander(
        "Required CSV Format"
    ):

        st.code(
            ",".join(REQUIRED_INPUT_FIELDS),
            language="text",
        )

        st.write(
            "Transaction_ID is optional."
        )

        st.caption(
            "Use YYYY-MM-DD HH:MM:SS for local "
            "transaction timestamps."
        )

        st.caption(
            "Do not upload confidential financial "
            "information. Use synthetic demo records."
        )

    with st.form(
        "batch_transaction_form"
    ):

        uploaded_file = st.file_uploader(
            "Upload Transaction CSV",
            type=["csv"],
            accept_multiple_files=False,
            help=(
                f"Maximum {MAX_TRANSACTIONS} transactions "
                f"and {MAX_FILE_SIZE_MB} MB."
            ),
        )

        selected_mode = st.selectbox(
            "Operating Mode",
            options=list(OPERATING_MODES.keys()),
            format_func=lambda mode: OPERATING_MODES[mode],
            index=0,
            key="batch_operating_mode",
        )

        submitted = st.form_submit_button(
            "Analyze Transactions",
            type="primary",
            use_container_width=True,
        )

    if submitted:

        st.session_state.pop(
            "batch_prediction_result",
            None,
        )

        if uploaded_file is None:

            st.error(
                "Please upload a CSV file first."
            )

        else:

            try:

                with st.spinner(
                    "Analyzing transactions..."
                ):

                    transactions = read_transaction_csv(
                        uploaded_file.getvalue()
                    )

                    results = predict_batch(
                        transactions,
                        mode=selected_mode,
                    )

                    st.session_state[
                        "batch_prediction_result"
                    ] = (
                        results,
                        uploaded_file.name,
                    )

                st.success(
                    "Batch analysis completed successfully!"
                )

            except ValueError as error:

                st.error(
                    f"Input validation failed: {error}"
                )

            except Exception as error:

                st.error(
                    f"Batch prediction failed: {error}"
                )

    if "batch_prediction_result" in st.session_state:

        results, filename = st.session_state[
            "batch_prediction_result"
        ]

        display_batch_results(
            results,
            filename,
        )
