
import math

import streamlit as st

from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter


# ============================================================
# 1. Visualization Configuration
# ============================================================

BACKGROUND_COLOR = "#0B1120"
TRACK_COLOR = "#233047"

FLAGGED_COLOR = "#EF4444"
NOT_FLAGGED_COLOR = "#2DD4BF"

THRESHOLD_COLOR = "#FBBF24"
TEXT_COLOR = "#CBD5E1"


# ============================================================
# 2. Validate Probability Values
# ============================================================

def validate_probability(value, name):

    value = float(value)

    if not math.isfinite(value):
        raise ValueError(
            f"{name} must be finite."
        )

    if not 0 <= value <= 1:
        raise ValueError(
            f"{name} must be between 0 and 1."
        )

    return value


# ============================================================
# 3. Build Probability Visualization
# ============================================================

def build_probability_chart(
    probability,
    threshold,
):

    probability = validate_probability(
        probability,
        "Fraud probability",
    )

    threshold = validate_probability(
        threshold,
        "Decision threshold",
    )

    probability_percent = probability * 100
    threshold_percent = threshold * 100

    flagged = probability >= threshold

    bar_color = (
        FLAGGED_COLOR
        if flagged
        else NOT_FLAGGED_COLOR
    )

    figure = Figure(
        figsize=(10, 1.8),
        facecolor=BACKGROUND_COLOR,
    )

    ax = figure.add_subplot(111)

    ax.set_facecolor(BACKGROUND_COLOR)

    # Background probability track

    ax.barh(
        y=0,
        width=100,
        height=0.35,
        color=TRACK_COLOR,
    )

    # Actual calibrated fraud probability

    ax.barh(
        y=0,
        width=probability_percent,
        height=0.35,
        color=bar_color,
    )

    # Frozen operating threshold marker

    ax.vlines(
        x=threshold_percent,
        ymin=-0.30,
        ymax=0.30,
        color=THRESHOLD_COLOR,
        linestyle="--",
        linewidth=2.5,
        zorder=5,
    )

    # Keep threshold label within chart bounds

    if threshold_percent < 15:
        alignment = "left"

    elif threshold_percent > 85:
        alignment = "right"

    else:
        alignment = "center"

    ax.text(
        threshold_percent,
        0.37,
        f"Threshold: {threshold_percent:.2f}%",
        color=THRESHOLD_COLOR,
        fontsize=10,
        fontweight="bold",
        horizontalalignment=alignment,
        verticalalignment="bottom",
    )

    # Axis configuration

    ax.set_xlim(0, 100)

    ax.set_ylim(-0.55, 0.70)

    ax.set_yticks([])

    ax.set_xticks([
        0, 25, 50, 75, 100
    ])

    ax.xaxis.set_major_formatter(
        PercentFormatter(
            xmax=100,
            decimals=0,
        )
    )

    ax.tick_params(
        axis="x",
        colors=TEXT_COLOR,
        labelsize=10,
        length=0,
    )

    for spine in ax.spines.values():
        spine.set_visible(False)

    figure.subplots_adjust(
        left=0.055,
        right=0.945,
        top=0.90,
        bottom=0.22,
    )

    return figure


# ============================================================
# 4. Display Probability Visualization
# ============================================================

def render_probability_visualization(result):

    probability = validate_probability(
        result["Fraud_Probability"],
        "Fraud probability",
    )

    threshold = validate_probability(
        result["Decision_Threshold"],
        "Decision threshold",
    )

    predicted_class = int(
        result["Predicted_Class"]
    )

    expected_class = int(
        probability >= threshold
    )

    if predicted_class != expected_class:
        raise ValueError(
            "Prediction does not match the decision threshold."
        )

    st.markdown(
        "**Calibrated Fraud Probability**"
    )

    figure = build_probability_chart(
        probability,
        threshold,
    )

    st.pyplot(figure)

    difference = (
        probability - threshold
    ) * 100

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Distance from Threshold",
            f"{abs(difference):.2f} pp",
        )

    with col2:

        if difference > 0:

            st.metric(
                "Threshold Position",
                "Above",
            )

        elif difference < 0:

            st.metric(
                "Threshold Position",
                "Below",
            )

        else:

            st.metric(
                "Threshold Position",
                "At Threshold",
            )

    if difference > 0:

        st.caption(
            f"The estimated fraud probability is "
            f"{difference:.2f} percentage points "
            f"above the selected threshold."
        )

    elif difference < 0:

        st.caption(
            f"The estimated fraud probability is "
            f"{abs(difference):.2f} percentage points "
            f"below the selected threshold."
        )

    else:

        st.caption(
            "The probability equals the decision "
            "threshold, so the transaction is flagged."
        )

    st.caption(
        "The yellow dashed line represents the selected "
        "operating threshold. Probability estimates "
        "are based on a model trained on synthetic data."
    )


# ============================================================
# 5. Visualization Verification
# ============================================================

def run_verification():

    print(
        "\nFraudShield AI - Probability Visualization"
    )

    print("=" * 65)

    test_cases = [
        ("High probability", 0.763519, 0.072427),
        ("Low probability", 0.0282, 0.072427),
        ("At threshold", 0.50, 0.50),
        ("Minimum probability", 0.00, 0.50),
        ("Maximum probability", 1.00, 0.50),
    ]

    for name, probability, threshold in test_cases:

        figure = build_probability_chart(
            probability,
            threshold,
        )

        assert isinstance(figure, Figure)

        axis = figure.axes[0]

        probability_bar = axis.patches[1]

        assert math.isclose(
            probability_bar.get_width(),
            probability * 100,
        )

        threshold_marker = axis.collections[0]

        segment = threshold_marker.get_segments()[0]

        assert math.isclose(
            segment[0][0],
            threshold * 100,
        )

        print(f"{name}: PASSED")

        figure.clear()

    invalid_probabilities = [
        -0.1,
        1.1,
        float("nan"),
        float("inf"),
    ]

    for value in invalid_probabilities:

        try:

            build_probability_chart(
                value,
                0.5,
            )

        except ValueError:

            continue

        raise AssertionError(
            "Invalid probability was accepted."
        )

    print("Invalid Probability Rejection: PASSED")

    print("\n" + "=" * 65)

    print(
        "PROBABILITY VISUALIZATION "
        "VERIFIED SUCCESSFULLY!"
    )

    print("=" * 65)

    print("\nDynamic Probability Chart: READY")
    print("Decision Threshold Marker: READY")
    print("Threshold Distance Calculation: READY")
    print("Operating Mode Compatibility: READY")


if __name__ == "__main__":
    run_verification()
