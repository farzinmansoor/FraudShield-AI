
import io
import json
import unittest

from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from src.inference.predictor import (
    FraudShieldPredictor,
)

from app_components.feature_adapter import (
    MODEL_INPUT_FEATURES,
    engineer_transaction,
    prepare_single_transaction,
    prepare_batch_transactions,
)

from app_components.batch_prediction import (
    read_transaction_csv,
    predict_batch,
    calculate_batch_summary,
)

from app_components.probability_visualization import (
    build_probability_chart,
)

from app_components.model_performance import (
    calculate_performance_details,
)

from app_components.report_exports import (
    make_csv_bytes,
    make_json_bytes,
    build_single_report,
    build_batch_summary_report,
    build_performance_report,
)

from app_components.ui_styles import (
    load_stylesheet,
)


# ============================================================
# 1. Project Configuration
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]

DEPLOYMENT_DIR = (
    BASE_DIR / "artifacts" / "deployment"
)

SAMPLE_CSV = (
    BASE_DIR
    / "data"
    / "samples"
    / "sample_transactions.csv"
)

TEST_METRICS = (
    BASE_DIR
    / "reports"
    / "metrics"
    / "final"
    / "final_test_metrics.csv"
)

MODES = [
    "recall_oriented",
    "f1_optimized",
    "default",
]


# ============================================================
# 2. Application Test Suite
# ============================================================

class TestFraudShieldApplication(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.predictor = FraudShieldPredictor(
            DEPLOYMENT_DIR
        )

        cls.transactions = read_transaction_csv(
            SAMPLE_CSV.read_bytes()
        )

        cls.sample_transaction = (
            cls.transactions.iloc[0].to_dict()
        )

        cls.metrics = pd.read_csv(
            TEST_METRICS
        ).iloc[0].to_dict()

        cls.results = predict_batch(
            cls.transactions,
            mode="recall_oriented",
            predictor=cls.predictor,
        )

    # --------------------------------------------------------
    # Test 01 - Required Application Files
    # --------------------------------------------------------

    def test_01_required_files(self):

        required_files = [
            "app.py",
            ".streamlit/config.toml",
            "assets/styles.css",
            "app_components/feature_adapter.py",
            "app_components/single_prediction.py",
            "app_components/batch_prediction.py",
            "app_components/probability_visualization.py",
            "app_components/model_performance.py",
            "app_components/report_exports.py",
            "app_components/ui_styles.py",
        ]

        for filename in required_files:

            with self.subTest(filename=filename):

                self.assertTrue(
                    (BASE_DIR / filename).is_file()
                )

    # --------------------------------------------------------
    # Test 02 - Python Syntax
    # --------------------------------------------------------

    def test_02_python_syntax(self):

        files = [
            BASE_DIR / "app.py"
        ]

        files.extend(
            (
                BASE_DIR / "app_components"
            ).glob("*.py")
        )

        for path in files:

            with self.subTest(file=path.name):

                compile(
                    path.read_text(
                        encoding="utf-8"
                    ),
                    str(path),
                    "exec",
                )

    # --------------------------------------------------------
    # Test 03 - Deployment Artifacts
    # --------------------------------------------------------

    def test_03_deployment_artifacts(self):

        expected_files = [
            "final_model.keras",
            "preprocessor.joblib",
            "calibrator.joblib",
            "deployment_config.json",
            "manifest.json",
            "predictor.py",
            "requirements.txt",
            "test_metrics.json",
        ]

        for filename in expected_files:

            self.assertTrue(
                (DEPLOYMENT_DIR / filename).is_file()
            )

    # --------------------------------------------------------
    # Test 04 - Single Feature Engineering
    # --------------------------------------------------------

    def test_04_feature_engineering(self):

        result = prepare_single_transaction(
            self.sample_transaction
        )

        self.assertEqual(
            result.shape,
            (1, 12),
        )

        self.assertEqual(
            list(result.columns),
            MODEL_INPUT_FEATURES,
        )

        self.assertEqual(
            result.iloc[0]["Transaction_Hour"],
            2,
        )

        self.assertEqual(
            result.iloc[0]["Is_Weekend"],
            1,
        )

        self.assertEqual(
            result.iloc[0]["Is_Night_Transaction"],
            1,
        )

        self.assertEqual(
            result.iloc[0]["Is_New_Account"],
            1,
        )

    # --------------------------------------------------------
    # Test 05 - Boundary Conditions
    # --------------------------------------------------------

    def test_05_feature_boundaries(self):

        transaction = self.sample_transaction.copy()

        transaction.update({
            "Transaction_Time":
                "2026-12-21 05:00:00",

            "Account_Age":
                90,
        })

        result = engineer_transaction(
            transaction
        )

        self.assertEqual(
            result["Is_Night_Transaction"],
            0,
        )

        self.assertEqual(
            result["Is_New_Account"],
            0,
        )

        self.assertEqual(
            result["Is_Weekend"],
            0,
        )

    # --------------------------------------------------------
    # Test 06 - Invalid Transaction Inputs
    # --------------------------------------------------------

    def test_06_invalid_inputs(self):

        invalid_cases = [
            ("Transaction_Amount", -100),
            ("Transaction_Amount", 0),
            ("Transaction_Amount", np.inf),
            ("Transaction_Amount", np.nan),
            ("Account_Age", 0),
            ("Transaction_Frequency", -1),
            ("Transaction_Frequency", 2.5),
            ("Previous_Fraud_Count", -1),
            ("Transaction_Type", "Invalid"),
            ("Location_Category", "Invalid"),
            ("Device_Type", "Invalid"),
            ("Transaction_Time", "Invalid"),
        ]

        for field, value in invalid_cases:

            with self.subTest(
                field=field,
                value=value,
            ):

                transaction = (
                    self.sample_transaction.copy()
                )

                transaction[field] = value

                with self.assertRaises(ValueError):

                    engineer_transaction(
                        transaction
                    )

    # --------------------------------------------------------
    # Test 07 - Single Transaction Prediction
    # --------------------------------------------------------

    def test_07_single_prediction(self):

        features = engineer_transaction(
            self.sample_transaction
        )

        result = self.predictor.predict_one(
            features,
            mode="recall_oriented",
        )

        self.assertGreaterEqual(
            result["Fraud_Probability"],
            0,
        )

        self.assertLessEqual(
            result["Fraud_Probability"],
            1,
        )

        self.assertEqual(
            result["Predicted_Class"],
            1,
        )

        self.assertEqual(
            result["Decision"],
            "Flag for Review",
        )

        self.assertAlmostEqual(
            result["Fraud_Probability"],
            0.7635185773892802,
            places=5,
        )

    # --------------------------------------------------------
    # Test 08 - Legitimate Classification Example
    # --------------------------------------------------------

    def test_08_not_flagged_prediction(self):

        transaction = (
            self.transactions.iloc[1].to_dict()
        )

        features = engineer_transaction(
            transaction
        )

        result = self.predictor.predict_one(
            features,
            mode="recall_oriented",
        )

        self.assertEqual(
            result["Predicted_Class"],
            0,
        )

        self.assertEqual(
            result["Decision"],
            "Not Flagged",
        )

    # --------------------------------------------------------
    # Test 09 - Operating Mode Consistency
    # --------------------------------------------------------

    def test_09_operating_modes(self):

        features = engineer_transaction(
            self.sample_transaction
        )

        results = [
            self.predictor.predict_one(
                features,
                mode=mode,
            )
            for mode in MODES
        ]

        probabilities = [
            result["Fraud_Probability"]
            for result in results
        ]

        thresholds = [
            result["Decision_Threshold"]
            for result in results
        ]

        self.assertTrue(
            np.allclose(
                probabilities,
                probabilities[0],
                atol=1e-7,
                rtol=0,
            )
        )

        self.assertLess(
            thresholds[0],
            thresholds[1],
        )

        self.assertLess(
            thresholds[1],
            thresholds[2],
        )

        self.assertAlmostEqual(
            thresholds[2],
            0.5,
        )

    # --------------------------------------------------------
    # Test 10 - Batch Feature Engineering
    # --------------------------------------------------------

    def test_10_batch_features(self):

        result = prepare_batch_transactions(
            self.transactions
        )

        self.assertEqual(
            result.shape,
            (5, 12),
        )

        self.assertEqual(
            list(result.columns),
            MODEL_INPUT_FEATURES,
        )

        self.assertFalse(
            result.isnull().any().any()
        )

    # --------------------------------------------------------
    # Test 11 - Batch Prediction Summary
    # --------------------------------------------------------

    def test_11_batch_prediction(self):

        summary = calculate_batch_summary(
            self.results
        )

        self.assertEqual(
            summary["Total_Transactions"],
            5,
        )

        self.assertEqual(
            summary["Flagged"],
            3,
        )

        self.assertEqual(
            summary["Not_Flagged"],
            2,
        )

        self.assertAlmostEqual(
            summary["Alert_Rate"],
            0.6,
        )

    # --------------------------------------------------------
    # Test 12 - Single and Batch Equivalence
    # --------------------------------------------------------

    def test_12_prediction_equivalence(self):

        for mode in MODES:

            batch_results = predict_batch(
                self.transactions,
                mode=mode,
                predictor=self.predictor,
            )

            for index, transaction in (
                self.transactions.iterrows()
            ):

                features = engineer_transaction(
                    transaction.to_dict()
                )

                single_result = (
                    self.predictor.predict_one(
                        features,
                        mode=mode,
                    )
                )

                self.assertAlmostEqual(
                    batch_results.iloc[index][
                        "Fraud_Probability"
                    ],
                    single_result[
                        "Fraud_Probability"
                    ],
                    places=5,
                )

                self.assertEqual(
                    batch_results.iloc[index][
                        "Predicted_Class"
                    ],
                    single_result[
                        "Predicted_Class"
                    ],
                )

    # --------------------------------------------------------
    # Test 13 - Invalid CSV Files
    # --------------------------------------------------------

    def test_13_invalid_csv(self):

        invalid_files = [
            b"",
            b"Invalid_Column\n123\n",
            b"Transaction_ID,Transaction_ID\n1,2\n",
            b"\xff\xfe",
        ]

        for content in invalid_files:

            with self.subTest(content=content):

                with self.assertRaises(ValueError):

                    read_transaction_csv(content)

    # --------------------------------------------------------
    # Test 14 - Empty Batch DataFrame
    # --------------------------------------------------------

    def test_14_empty_batch(self):

        with self.assertRaises(ValueError):

            prepare_batch_transactions(
                pd.DataFrame()
            )

    # --------------------------------------------------------
    # Test 15 - Probability Visualization
    # --------------------------------------------------------

    def test_15_probability_chart(self):

        for probability in [
            0.0,
            0.05,
            0.5,
            0.9,
            1.0,
        ]:

            figure = build_probability_chart(
                probability,
                0.072427,
            )

            self.assertEqual(
                len(figure.axes),
                1,
            )

            self.assertAlmostEqual(
                figure.axes[0].patches[1].get_width(),
                probability * 100,
            )

            figure.clear()

    # --------------------------------------------------------
    # Test 16 - Independent Performance Results
    # --------------------------------------------------------

    def test_16_performance_metrics(self):

        details = calculate_performance_details(
            self.metrics
        )

        self.assertEqual(
            details["Total"],
            1500,
        )

        self.assertEqual(
            details["Actual_Fraud"],
            117,
        )

        self.assertEqual(
            details["Alerts"],
            528,
        )

        self.assertEqual(
            details["Total_Cost"],
            785,
        )

        self.assertEqual(
            details["Baseline_Cost"],
            1170,
        )

        self.assertEqual(
            details["Cost_Savings"],
            385,
        )

    # --------------------------------------------------------
    # Test 17 - Single Transaction CSV Export
    # --------------------------------------------------------

    def test_17_single_export(self):

        engineered = prepare_single_transaction(
            self.sample_transaction
        )

        result = self.predictor.predict_one(
            engineered.iloc[0].to_dict()
        )

        report = build_single_report(
            result,
            engineered,
        )

        reloaded = pd.read_csv(
            io.BytesIO(
                make_csv_bytes(report)
            )
        )

        self.assertEqual(
            len(reloaded),
            1,
        )

        self.assertIn(
            "Fraud_Probability",
            reloaded.columns,
        )

    # --------------------------------------------------------
    # Test 18 - Batch Report Export
    # --------------------------------------------------------

    def test_18_batch_export(self):

        reloaded = pd.read_csv(
            io.BytesIO(
                make_csv_bytes(self.results)
            )
        )

        self.assertEqual(
            len(reloaded),
            len(self.results),
        )

        summary = calculate_batch_summary(
            self.results
        )

        report = build_batch_summary_report(
            self.results,
            summary,
        )

        reloaded_json = json.loads(
            make_json_bytes(report)
        )

        self.assertEqual(
            reloaded_json["Total_Transactions"],
            5,
        )

        self.assertEqual(
            reloaded_json["Flagged_For_Review"],
            3,
        )

    # --------------------------------------------------------
    # Test 19 - Performance Report Export
    # --------------------------------------------------------

    def test_19_performance_export(self):

        details = calculate_performance_details(
            self.metrics
        )

        report = build_performance_report(
            self.metrics,
            details,
        )

        reloaded = pd.read_csv(
            io.BytesIO(
                make_csv_bytes(report)
            )
        )

        self.assertEqual(
            reloaded.iloc[0]["Calculated_Total"],
            1500,
        )

    # --------------------------------------------------------
    # Test 20 - CSV Formula Protection
    # --------------------------------------------------------

    def test_20_csv_formula_protection(self):

        dataframe = pd.DataFrame({
            "Transaction_ID": [
                "=1+1",
                "+1+1",
                "@SUM(1,1)",
                "DEMO001",
            ]
        })

        reloaded = pd.read_csv(
            io.BytesIO(
                make_csv_bytes(dataframe)
            )
        )

        for index in range(3):

            self.assertTrue(
                reloaded.iloc[index, 0].startswith("'")
            )

        self.assertEqual(
            reloaded.iloc[3, 0],
            "DEMO001",
        )

    # --------------------------------------------------------
    # Test 21 - User Interface Styles
    # --------------------------------------------------------

    def test_21_ui_styles(self):

        css = load_stylesheet()

        self.assertTrue(
            len(css) > 0
        )

        self.assertEqual(
            css.count("{"),
            css.count("}"),
        )

        self.assertIn(
            "--fs-primary: #2DD4BF",
            css,
        )

    # --------------------------------------------------------
    # Test 22 - Operating Mode Decision Differences
    # --------------------------------------------------------

    def test_22_threshold_decision_difference(self):

        records = []

        combinations = product(
            [500, 2000, 5000, 10000, 25000, 50000],
            ["Payment", "Transfer"],
            [1, 5, 10],
            ["Domestic", "International"],
        )

        for amount, kind, frequency, location in combinations:

            records.append({
                "Transaction_Amount": amount,
                "Transaction_Type": kind,
                "Transaction_Time":
                    "2026-12-21 14:00:00",
                "Account_Age": 365,
                "Transaction_Frequency": frequency,
                "Location_Category": location,
                "Device_Type": "Mobile",
                "Previous_Fraud_Count": 0,
            })

        candidates = pd.DataFrame(
            records
        )

        recall_results = predict_batch(
            candidates,
            mode="recall_oriented",
            predictor=self.predictor,
        )

        default_results = predict_batch(
            candidates,
            mode="default",
            predictor=self.predictor,
        )

        self.assertTrue(
            np.allclose(
                recall_results["Fraud_Probability"],
                default_results["Fraud_Probability"],
                atol=1e-7,
                rtol=0,
            )
        )

        different_decisions = (
            recall_results["Predicted_Class"]
            != default_results["Predicted_Class"]
        )

        self.assertTrue(
            different_decisions.any()
        )

        index = different_decisions[
            different_decisions
        ].index[0]

        example = candidates.iloc[index]

        print(
            "\nExample transaction with "
            "different operating mode decisions:"
        )

        print(example.to_string())

        print(
            "Fraud Probability:",
            f"{recall_results.iloc[index]['Fraud_Probability']:.4%}"
        )

        print(
            "Recall Oriented:",
            recall_results.iloc[index]["Decision"]
        )

        print(
            "Default:",
            default_results.iloc[index]["Decision"]
        )


# ============================================================
# 3. Execute Test Suite
# ============================================================

if __name__ == "__main__":

    unittest.main(
        verbosity=2
    )
