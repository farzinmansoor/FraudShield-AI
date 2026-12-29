# FraudShield AI

### Explainable Financial Fraud Detection and Risk Analysis Using Machine Learning and Deep Learning

FraudShield AI is an academic machine learning project that analyzes financial transactions, estimates fraud probabilities, and flags potentially suspicious transactions for human review.

The project combines traditional machine learning experimentation, an Artificial Neural Network (ANN), probability calibration, configurable decision thresholds, and an interactive Streamlit dashboard.

> **Important:** This is an educational prototype trained on synthetic data. Its predictions are intended for demonstration and human review, not automatic financial decisions. It has not been validated on real banking transaction data.

---

## 1. Project Overview

Financial fraud detection is a challenging classification problem because fraudulent transactions are relatively uncommon compared with legitimate transactions.

FraudShield AI explores how machine learning and deep learning can help identify potentially fraudulent transactions while examining the trade-offs between fraud detection, false alerts, and missed fraud.

The application provides:

- Single transaction fraud analysis.
- Batch transaction predictions using CSV uploads.
- Estimated fraud probability.
- Configurable prediction thresholds.
- Multiple operating modes.
- Model performance and calibration analysis.
- Illustrative cost analysis.
- CSV and JSON report exports.

## 2. Problem Statement

Financial institutions process large numbers of transactions, making suspicious activity difficult to identify manually.

The objective of this project is to develop a machine learning-based prototype that analyzes transaction characteristics, estimates fraud risk, and identifies transactions that may require further investigation.

## 3. Project Objectives

- Generate and prepare a financial transaction dataset.
- Perform data cleaning and exploratory data analysis.
- Engineer useful transaction features.
- Apply preprocessing and feature transformation.
- Train and evaluate traditional machine learning models.
- Explore anomaly detection techniques.
- Develop and optimize an Artificial Neural Network.
- Evaluate classification and probability calibration.
- Examine different fraud detection thresholds.
- Build an interactive Streamlit application.
- Generate downloadable prediction and evaluation reports.

## 4. Dataset

The project uses a **synthetic financial transaction dataset**.

| Dataset information | Value |
|---|---:|
| Total transaction records | 10,000 |
| Independent test records | 1,500 |
| Training records | 7,000 |
| Validation records | 1,500 |
| Engineered features | 17 |

The dataset is generated for educational experimentation. It does not contain verified real-world banking transaction records.

## 5. Technologies Used

| Category | Technologies |
|---|---|
| Programming language | Python 3.12 |
| Data processing | NumPy, Pandas |
| Data visualization | Matplotlib, Seaborn |
| Machine learning | Scikit-learn |
| Deep learning | TensorFlow / Keras |
| Web application | Streamlit |
| Model persistence | Joblib |
| Development tools | VS Code, Git, GitHub |

## 6. Machine Learning Techniques

The project explores the following algorithms and techniques:

- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier
- Isolation Forest for anomaly detection
- Artificial Neural Network (ANN)
- Hyperparameter optimization
- Feature engineering and preprocessing
- Probability calibration
- Decision threshold optimization

The deployed application uses the finalized model and its associated preprocessing and calibration artifacts.

## 7. Model Evaluation

The finalized Recall Oriented operating mode was evaluated using an independent test dataset containing 1,500 transactions.

### Independent test performance

| Metric | Result |
|---|---:|
| Accuracy | 68.07% |
| Precision | 15.72% |
| Fraud Recall | 70.94% |
| F1-Score | 25.74% |
| ROC-AUC | 0.7598 |
| Average Precision | 0.2468 |
| Brier Score | 0.0658 |
| Log Loss | 0.2407 |
| Expected Calibration Error | 0.0068 |

### Confusion matrix

| Actual / Predicted | Legitimate | Fraud |
|---|---:|---:|
| Legitimate | 938 | 445 |
| Fraud | 34 | 83 |

### Interpretation

The selected operating mode detects approximately 71% of the fraudulent transactions in the independent test dataset.

However, its precision is relatively low. This means many transactions flagged for review are legitimate transactions.

This demonstrates an important fraud detection trade-off: increasing fraud detection can also increase false alerts.

### Baseline comparison

A baseline that predicts every transaction as legitimate achieves 92.20% accuracy on this test dataset but detects no fraudulent transactions.

Therefore, accuracy alone is not sufficient to evaluate an imbalanced fraud detection problem.

## 8. Operating Modes

FraudShield AI provides three configurable operating modes:

| Mode | Decision threshold |
|---|---:|
| Recall Oriented | 7.24% |
| F1 Optimized | 16.84% |
| Default | 50.00% |

The operating mode changes the classification threshold, not the underlying estimated fraud probability.

The independent test performance reported above applies specifically to the frozen Recall Oriented mode. The other operating modes should not be interpreted as having independently verified test performance.

## 9. Application Features

### Single Transaction Analysis

- Enter transaction information.
- Estimate fraud probability.
- Compare the probability against the selected threshold.
- View the classification result.
- Inspect relevant engineered features.
- Export a prediction report.

### Batch Transaction Analysis

- Upload a transaction CSV file.
- Validate and process transaction records.
- Generate predictions for multiple transactions.
- View flagged and non-flagged transaction counts.
- Inspect batch results.
- Download all predictions as CSV.
- Download a batch summary as JSON.

### Model Performance Dashboard

The dashboard provides four sections:

1. **Classification:** Accuracy, precision, recall, F1-score, ROC-AUC, and confusion matrix.
2. **Calibration:** Brier score, log loss, and expected calibration error.
3. **Cost Analysis:** Illustrative comparison of false-positive and false-negative costs.
4. **Limitations:** Important evaluation constraints and model limitations.

### Report Exports

The application supports:

- Single transaction reports.
- Batch prediction CSV reports.
- Batch summary JSON reports.
- Model performance CSV reports.

## 10. Illustrative Cost Analysis

The project includes a hypothetical cost comparison using these assumptions:

- False positive cost: 1 unit.
- False negative cost: 10 units.

| Measure | Result |
|---|---:|
| Baseline cost | 1,170 units |
| Model cost | 785 units |
| Illustrative savings | 385 units |
| Cost reduction | 32.91% |

These are experimental assumptions, not actual financial losses or proven banking savings.

## 11. Project Structure

```text
FraudShield-AI/
│
├── app.py
│
├── app_components/
│   ├── batch_prediction.py
│   ├── feature_adapter.py
│   ├── model_performance.py
│   ├── probability_visualization.py
│   ├── report_exports.py
│   ├── single_prediction.py
│   └── ui_styles.py
│
├── artifacts/
│   └── deployment/
│       ├── calibrator.joblib
│       ├── deployment_config.json
│       ├── final_model.keras
│       ├── manifest.json
│       ├── predictor.py
│       ├── preprocessor.joblib
│       ├── requirements.txt
│       └── test_metrics.json
│
├── assets/
│   └── styles.css
│
├── data/
├── notebooks/
├── reports/
├── src/
├── tests/
│
├── requirements.txt
├── README.md
└── .gitignore
```

## 12. Installation and Execution

### Prerequisites

- Python 3.12
- Git
- Visual Studio Code (recommended)

### Step 1: Clone the repository

```bash
git clone https://github.com/farzinmansoor/FraudShield-AI.git
cd FraudShield-AI
```

### Step 2: Create a virtual environment

```bash
python3.12 -m venv .venv
```

### Step 3: Activate the environment

macOS / Linux:

```bash
source .venv/bin/activate
```

Windows:

```bash
.venv\Scripts\activate
```

### Step 4: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 5: Run the application

```bash
streamlit run app.py
```

Open the local Streamlit address displayed in your terminal.

**Note:** The deployed model artifacts and required project files must be available before running the application.

## 13. Limitations

- The dataset is synthetic and may not represent real financial fraud patterns.
- The model has not been validated on real banking data.
- The selected threshold produces a relatively high number of false alerts.
- Some fraudulent transactions remain undetected.
- Real-world fraud patterns can change over time.
- Probability calibration may change when applied to different datasets.
- The illustrative cost analysis depends on hypothetical cost assumptions.
- Predictions require human review and should not trigger automatic financial decisions.

## 14. Future Enhancements

- Evaluate the system using real-world, appropriately authorized datasets.
- Explore advanced anomaly detection methods.
- Improve precision while maintaining useful fraud recall.
- Monitor model drift and calibration.
- Add explainability techniques such as SHAP.
- Introduce stronger model monitoring and evaluation workflows.
- Explore secure integration with transaction monitoring systems.

## 15. Project Status

**Completed academic prototype**

The application, model integration, performance dashboard, batch prediction workflow, and report export functionality have been implemented and manually tested.

## 16. Developer

**Farzin Mansoor**

B.E. Computer Science and Engineering  
Paavai Engineering College

**Project:** FraudShield AI  
**Primary focus:** Machine Learning, Deep Learning, Financial Fraud Detection, and Python Application Development

---

*FraudShield AI is developed for academic learning, experimentation, and demonstration purposes. It is not a production-ready financial fraud detection system.*