
import json

from datetime import datetime, timezone

import numpy as np
import pandas as pd
import streamlit as st


# ============================================================
# 1. Report Configuration
# ============================================================

PROJECT_NAME = "FraudShield AI"

REPORT_NOTICE = (
    "Educational prototype trained on synthetic data. "
    "Predictions are intended for demonstration "
    "and human review, not automatic financial decisions."
)


# ============================================================
# 2. Generate Report Timestamp
# ============================================================

def generate_timestamp():

    return datetime.now(
        timezone.utc
    ).strftime("%Y%m%d_%H%M%S")


# ============================================================
# 3. CSV Spreadsheet Safety
# ============================================================

def sanitize_csv_value(value):

    if isinstance(value, str):

        stripped = value.lstrip()

        if (
            stripped.startswith(
                ("=", "+", "-", "@")
            )
            or value.startswith(
                ("\t", "\r", "\n")
            )
        ):

            return "'" + value

    return value


def make_csv_bytes(dataframe):

    if not isinstance(
        dataframe,
        pd.DataFrame,
    ):

        raise ValueError(
            "CSV report requires a pandas DataFrame."
        )

    if dataframe.empty:

        raise ValueError(
            "Cannot export an empty report."
        )

    safe_dataframe = dataframe.copy()

    for column in safe_dataframe.columns:

        safe_dataframe[column] = (
            safe_dataframe[column].map(
                sanitize_csv_value
            )
        )

    csv_content = safe_dataframe.to_csv(
        index=False
    )

    return csv_content.encode("utf-8-sig")


# ============================================================
# 4. JSON Serialization
# ============================================================

def json_converter(value):

    if isinstance(value, np.generic):

        return value.item()

    if isinstance(
        value,
        (datetime, pd.Timestamp),
    ):

        return value.isoformat()

    raise TypeError(
        f"Unsupported JSON value: {type(value)}"
    )


def make_json_bytes(data):

    content = json.dumps(
        data,
        indent=4,
        ensure_ascii=False,
        allow_nan=False,
        default=json_converter,
    )

    return content.encode("utf-8")


# ============================================================
# 5. Build Single Transaction Report
# ============================================================

def build_single_report(
    result,
    engineered_df,
):

    if len(engineered_df) != 1:

        raise ValueError(
            "Single transaction report requires "
            "exactly one transaction."
        )

    report_record = (
        engineered_df.iloc[0].to_dict()
    )

    report_record.update(result)

    report_record["Report_Type"] = (
        "Single Transaction Analysis"
    )

    report_record["Report_Notice"] = (
        REPORT_NOTICE
    )

    return pd.DataFrame([
        report_record
    ])


# ============================================================
# 6. Build Batch Summary Report
# ============================================================

def build_batch_summary_report(
    results,
    summary,
):

    if results.empty:

        raise ValueError(
            "Batch prediction results are empty."
        )

    report = {
        "Project": PROJECT_NAME,

        "Report_Type":
            "Batch Transaction Analysis",

        "Model_Version":
            str(results["Model_Version"].iloc[0]),

        "Operating_Mode":
            str(results["Operating_Mode"].iloc[0]),

        "Decision_Threshold":
            float(results["Decision_Threshold"].iloc[0]),

        "Total_Transactions":
            int(summary["Total_Transactions"]),

        "Flagged_For_Review":
            int(summary["Flagged"]),

        "Not_Flagged":
            int(summary["Not_Flagged"]),

        "Alert_Rate":
            float(summary["Alert_Rate"]),

        "Mean_Fraud_Probability":
            float(summary["Mean_Probability"]),

        "Report_Notice":
            REPORT_NOTICE,
    }

    return report


# ============================================================
# 7. Build Model Performance Report
# ============================================================

def build_performance_report(
    metrics,
    details,
):

    report_record = dict(metrics)

    for name, value in details.items():

        report_record[
            f"Calculated_{name}"
        ] = value

    report_record["Report_Type"] = (
        "Independent Test Performance"
    )

    report_record["Evaluation_Mode"] = (
        "recall_oriented"
    )

    report_record["Cost_Assumption"] = (
        "False negative = 10 units; "
        "false positive = 1 unit"
    )

    report_record["Report_Notice"] = (
        REPORT_NOTICE
    )

    return pd.DataFrame([
        report_record
    ])


# ============================================================
# 8. Render Single Transaction Download
# ============================================================

def render_single_exports(
    result,
    engineered_df,
):

    st.divider()

    st.subheader(
        "Export Prediction Report"
    )

    report = build_single_report(
        result,
        engineered_df,
    )

    timestamp = generate_timestamp()

    st.download_button(
        label="Download Transaction Report (CSV)",

        data=make_csv_bytes(report),

        file_name=(
            f"fraudshield_single_report_"
            f"{timestamp}.csv"
        ),

        mime="text/csv",

        key="download_single_report",

        use_container_width=True,
    )

    st.caption(
        "The report contains the engineered model "
        "input features, fraud probability, "
        "decision threshold and classification."
    )


# ============================================================
# 9. Render Batch Report Downloads
# ============================================================

def render_batch_exports(
    results,
    summary,
):

    st.divider()

    st.subheader(
        "Export Batch Reports"
    )

    timestamp = generate_timestamp()

    export_results = results.copy()

    export_results["Report_Notice"] = (
        REPORT_NOTICE
    )

    summary_report = build_batch_summary_report(
        results,
        summary,
    )

    col1, col2 = st.columns(2)

    with col1:

        st.download_button(
            label="Download All Predictions (CSV)",

            data=make_csv_bytes(
                export_results
            ),

            file_name=(
                f"fraudshield_batch_predictions_"
                f"{timestamp}.csv"
            ),

            mime="text/csv",

            key="download_batch_predictions",

            use_container_width=True,
        )

    with col2:

        st.download_button(
            label="Download Batch Summary (JSON)",

            data=make_json_bytes(
                summary_report
            ),

            file_name=(
                f"fraudshield_batch_summary_"
                f"{timestamp}.json"
            ),

            mime="application/json",

            key="download_batch_summary",

            use_container_width=True,
        )

    st.caption(
        "The prediction report includes all analyzed "
        "transactions, regardless of the current "
        "table filter."
    )

    st.caption(
        "Downloads may contain the original uploaded "
        "transaction information. Store them responsibly."
    )


# ============================================================
# 10. Render Model Performance Download
# ============================================================

def render_performance_export(
    metrics,
    details,
):

    report = build_performance_report(
        metrics,
        details,
    )

    timestamp = generate_timestamp()

    st.download_button(
        label="Download Model Performance Report (CSV)",

        data=make_csv_bytes(report),

        file_name=(
            f"fraudshield_model_performance_"
            f"{timestamp}.csv"
        ),

        mime="text/csv",

        key="download_model_performance",

        use_container_width=True,
    )

    st.caption(
        "Contains finalized independent test metrics "
        "for the Recall Oriented operating mode."
    )
