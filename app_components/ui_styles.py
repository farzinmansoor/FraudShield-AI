
from pathlib import Path

import streamlit as st


# ============================================================
# 1. Stylesheet Configuration
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]

STYLESHEET_PATH = (
    BASE_DIR / "assets" / "styles.css"
)


# ============================================================
# 2. Load Application Stylesheet
# ============================================================

def load_stylesheet():

    if not STYLESHEET_PATH.is_file():

        raise FileNotFoundError(
            "FraudShield AI stylesheet was not found."
        )

    css = STYLESHEET_PATH.read_text(
        encoding="utf-8"
    )

    if not css.strip():

        raise ValueError(
            "The application stylesheet is empty."
        )

    if "</style" in css.lower():

        raise ValueError(
            "Invalid stylesheet content."
        )

    return css


# ============================================================
# 3. Apply Global Styling
# ============================================================

def apply_global_styles():

    css = load_stylesheet()

    st.markdown(
        f"<style>{css}</style>",
        unsafe_allow_html=True,
    )


# ============================================================
# 4. Stylesheet Verification
# ============================================================

def run_verification():

    print(
        "\nFraudShield AI - UI Styling Verification"
    )

    print("=" * 65)

    css = load_stylesheet()

    print("Stylesheet Loading: PASSED")

    assert css.count("{") == css.count("}")

    print("CSS Brace Balance Check: PASSED")

    required_selectors = [
        ".block-container",
        'data-testid="stSidebar"',
        'data-testid="stMetric"',
        'data-testid="stForm"',
        'data-testid="stDownloadButton"',
        'data-testid="stFileUploaderDropzone"',
        "@media",
    ]

    for selector in required_selectors:

        assert selector in css, (
            f"Missing selector: {selector}"
        )

    print("Required Style Selectors: PASSED")

    assert "--fs-primary: #2DD4BF" in css

    assert "--fs-background: #0B1120" in css

    print("Color Palette Verification: PASSED")

    print("\n" + "=" * 65)

    print("UI STYLING VERIFICATION COMPLETED!")

    print("=" * 65)

    print(
        "\nStylesheet Size:",
        len(css.encode("utf-8")),
        "bytes",
    )

    print("Global Styling: READY")
    print("Metric Cards: READY")
    print("Responsive Adjustments: READY")


if __name__ == "__main__":
    run_verification()
