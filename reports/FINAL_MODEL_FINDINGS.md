# FraudShield AI – Final Model Findings

## 1. Project Information

- **Project Name:** FraudShield AI
- **Project Domain:** Artificial Intelligence and Machine Learning
- **Application:** Financial Fraud Detection
- **Developer:** Farzin Mansoor
- **Model Version:** 1.0.0
- **Development Phase:** Day 7 – Final Model Selection, Testing and Deployment Preparation
- **Project Type:** Educational Fraud Detection Prototype

## 2. Objective

The objective of FraudShield AI is to identify potentially fraudulent financial transactions using machine learning and deep learning techniques.

The system estimates fraud probabilities and flags suspicious transactions for further review. It addresses class imbalance, probability calibration, threshold optimization, model generalization and cost-sensitive classification.

## 3. Dataset Summary

The project uses a synthetic financial transaction dataset containing 10,000 records.

| Dataset | Transactions | Legitimate | Fraudulent |
|---|---:|---:|---:|
| Training | 7,000 | 6,454 | 546 |
| Validation | 1,500 | 1,383 | 117 |
| Testing | 1,500 | 1,383 | 117 |
| Total | 10,000 | 9,220 | 780 |

- Fraud prevalence: 7.8%
- Legitimate transaction prevalence: 92.2%
- Raw engineered input features: 12
- Final processed input features: 17

Stratified dataset splitting maintained the original class distribution across all three datasets.

## 4. Model Development Summary

Traditional machine learning and artificial neural network approaches were investigated throughout the development process.

### Traditional Machine Learning

- Majority-class baseline
- Logistic Regression
- Decision Tree
- Random Forest
- Isolation Forest
- Class-weighted models
- Random oversampling
- SMOTENC oversampling
- Hyperparameter-tuned models
- Log-transformed feature models
- Probability-calibrated models
- Threshold-optimized models

### Artificial Neural Networks

- Baseline ANN
- Small ANN
- Compact ANN
- Hyperparameter-tuned ANN models
- Early stopping
- Dropout regularization
- L2 regularization
- Combined regularization
- Probability calibration
- Threshold optimization

## 5. Final Candidate Consolidation

The traditional machine learning and ANN validation results were consolidated into a unified candidate registry.

| Item | Count |
|---|---:|
| Traditional ML historical records | 65 |
| ANN historical records | 108 |
| Total historical experiment records | 173 |
| Calibrated traditional ML variants | 8 |
| Calibrated ANN variants | 20 |
| Unique calibrated variants | 28 |
| Threshold strategies per calibrated variant | 3 |
| Total deployment configurations | 84 |

The historical records represent experiment results and operating configurations rather than independently trained models.

All registered deployment artifacts and threshold configurations passed consistency and availability checks.

## 6. Final Classification Comparison

The best traditional ML configuration and best ANN configuration according to validation F1-score were compared.

| Metric | Log Logistic Regression | Regularized Small ANN – Combined |
|---|---:|---:|
| Calibration | Isotonic | Sigmoid |
| Accuracy | 0.866667 | 0.887333 |
| Precision | 0.251497 | 0.286885 |
| Recall | 0.358974 | 0.299145 |
| F1-score | 0.295775 | 0.292887 |
| ROC-AUC | 0.724245 | 0.743652 |
| Fraud detected | 42 | 35 |
| Fraud missed | 75 | 82 |
| False positives | 125 | 87 |

The ANN achieved better discrimination, whereas Log Logistic Regression achieved a slightly higher F1-score at the evaluated F1-optimized thresholds.

Twenty non-dominated configurations were identified through precision–recall Pareto frontier analysis.

## 7. Probability Calibration Findings

Sigmoid and Isotonic calibration were evaluated across 28 calibrated model variants.

### Constant Probability Baseline

- Training fraud prevalence: 0.078
- Baseline Brier Score: 0.071916
- Baseline Log Loss: 0.273857

All 28 calibrated variants achieved lower Brier Score and Log Loss than the constant probability baseline on the validation dataset.

### Best Individual Validation Results

| Metric | Best Model | Value |
|---|---|---:|
| Brier Score | Tuned Small ANN – Sigmoid | 0.066549 |
| Log Loss | Regularized Small ANN L2 – Isotonic | 0.245250 |
| ECE | Tuned Decision Tree – Sigmoid | 0.000247 |
| ROC-AUC | Regularized Small ANN Combined – Sigmoid | 0.743652 |
| Average Precision | Tuned Small ANN – Sigmoid | 0.234428 |

Different models excelled according to different evaluation criteria. Therefore, final model selection required a decision objective beyond accuracy.

## 8. Cost-Sensitive Fraud Detection

Fraud detection costs were evaluated using the following hypothetical formula:

Total Cost = (False Negatives × False Negative Cost) + (False Positives × False Positive Cost)

Five relative cost scenarios were evaluated across all 84 deployment configurations.

| Cost Ratio | Minimum Candidate Cost | Reduction vs Best Constant Baseline |
|---|---:|---:|
| 1:1 | 115 | 1.71% |
| 5:1 | 497 | 15.04% |
| 10:1 | 783 | 33.08% |
| 20:1 | 1,113 | 19.52% |
| 50:1 | 1,986 | -43.60% |

A sensitivity analysis was also conducted across 50 cost ratios.

The 10:1 scenario was selected as the primary illustrative decision objective for the educational prototype.

At the extreme 50:1 cost ratio, the best evaluated configuration failed to outperform the best constant baseline. This demonstrates that a suitable operating strategy depends on the assumed costs.

These relative cost units are hypothetical and do not represent actual monetary losses or savings.

## 9. Final Model Selection

The selected model was:

**Regularized Small ANN – Combined with Sigmoid Calibration**

| Configuration | Value |
|---|---|
| Model family | Artificial Neural Network |
| Trainable architecture components | Small ANN with combined regularization |
| Total model parameters | 305 |
| Input neurons | 17 |
| Output neurons | 1 |
| Calibration method | Sigmoid |
| Calibration input | Logit of original ANN score |
| Calibration epsilon | 1e-7 |
| Primary operating strategy | Recall Oriented |
| Decision threshold | 0.07242748672392291 |
| Model version | 1.0.0 |

### Selection Policy

1. Minimum validation cost under the hypothetical 10:1 cost ratio.
2. Highest F1-score when costs are tied.
3. Lowest Log Loss when F1-scores are tied.
4. Candidate ID for deterministic tie-breaking.

Sigmoid and Isotonic configurations tied with a minimum cost of 783 units and identical F1-scores.

Sigmoid was selected because its Log Loss was slightly lower.

## 10. Available Operating Modes

| Metric | Default | F1 Optimized | Recall Oriented |
|---|---:|---:|---:|
| Threshold | 0.5000 | 0.1684 | 0.0724 |
| Accuracy | 0.9213 | 0.8873 | 0.6760 |
| Precision | 0.4286 | 0.2869 | 0.1564 |
| Recall | 0.0256 | 0.2991 | 0.7179 |
| F1-score | 0.0484 | 0.2929 | 0.2569 |
| Fraud detected | 3 | 35 | 84 |
| False positives | 4 | 87 | 453 |
| Total hypothetical cost | 1,144 | 907 | 783 |

These are validation results.

The recall-oriented mode was frozen as the primary operating mode before independent testing.

The other modes remain available for demonstration but were not independently evaluated on the test dataset.

## 11. Model Configuration Freezing

The following components were frozen before independent testing:

- Trained neural network
- Fitted preprocessor
- Fitted sigmoid calibrator
- Input feature order
- Classification thresholds
- Operating mode configurations
- Model selection criteria
- Calibration metadata
- Software versions

SHA-256 checksums were recorded to detect accidental artifact modifications.

All six recorded file fingerprints passed integrity verification.

## 12. Independent Test Evaluation

The frozen prediction pipeline successfully reproduced its previous validation metrics before accessing the independent test dataset.

Dataset separation was verified using unique transaction IDs.

The selected primary operating mode was evaluated on 1,500 unseen synthetic transactions without additional model training or threshold optimization.

### Official Test Performance

| Metric | Result |
|---|---:|
| Accuracy | 0.680667 |
| Precision | 0.157197 |
| Recall | 0.709402 |
| F1-score | 0.257364 |
| ROC-AUC | 0.759769 |
| Average Precision | 0.246826 |
| Brier Score | 0.065837 |
| Log Loss | 0.240694 |
| ECE | 0.006836 |
| Specificity | 0.678236 |
| Balanced Accuracy | 0.693819 |
| False Positive Rate | 0.321764 |
| False Negative Rate | 0.290598 |
| Alert Rate | 0.352000 |

The selected model detected approximately 70.94% of fraudulent transactions in the independent test dataset.

## 13. Final Confusion Matrix

| Actual / Predicted | Legitimate | Fraudulent |
|---|---:|---:|
| Legitimate | 938 | 445 |
| Fraudulent | 34 | 83 |

### Interpretation

- True Negatives: 938
- False Positives: 445
- False Negatives: 34
- True Positives: 83
- Correct predictions: 1,021
- Incorrect predictions: 479
- Total transactions flagged: 528
- Total transactions evaluated: 1,500

Although fraud recall was approximately 70.94%, precision was only 15.72%. Consequently, most alerts were generated for legitimate transactions.

This is a major limitation of the selected prototype.

## 14. Validation vs Independent Test Comparison

| Metric | Validation | Test |
|---|---:|---:|
| Accuracy | 0.676000 | 0.680667 |
| Precision | 0.156425 | 0.157197 |
| Recall | 0.717949 | 0.709402 |
| F1-score | 0.256881 | 0.257364 |
| ROC-AUC | 0.743652 | 0.759769 |
| Average Precision | 0.227288 | 0.246826 |
| Brier Score | 0.066952 | 0.065837 |
| Log Loss | 0.245517 | 0.240694 |
| ECE | 0.012901 | 0.006836 |
| Total hypothetical cost | 783 | 785 |

The validation and independent test results were similar, indicating consistent performance on the available synthetic dataset.

This does not establish generalization to actual banking environments.

## 15. Independent Test Cost Analysis

Under the hypothetical 10:1 cost assumption:

- False positive cost: 445 × 1 = 445 units
- False negative cost: 34 × 10 = 340 units
- Total estimated cost: 785 units
- Best constant baseline cost: 1,170 units
- Estimated cost reduction: 385 units
- Percentage cost reduction: 32.91%

The cost-sensitive operating strategy reduced the hypothetical error cost compared with the best constant baseline.

No actual financial savings were measured.

## 16. Final Error Analysis

A total of 479 misclassified transactions were analyzed across 56 subgroup records.

### Error Distribution

| Error Type | Count | Percentage of Errors |
|---|---:|---:|
| False Positives | 445 | 92.90% |
| False Negatives | 34 | 7.10% |

### Transaction Type Findings

| Transaction Type | Fraud Detected | Actual Fraud | Recall |
|---|---:|---:|---:|
| Payment | 29 | 51 | 56.86% |
| Transfer | 46 | 56 | 82.14% |
| Withdrawal | 8 | 10 | 80.00% |

Fraudulent payment transactions were more frequently missed than fraudulent transfers in the test dataset.

The withdrawal subgroup contains only ten fraudulent records and should be interpreted cautiously.

### Location Findings

| Location | Fraud Recall | False Positive Rate |
|---|---:|---:|
| Domestic | 65.63% | 27.82% |
| International | 95.24% | 73.48% |

International transactions exhibited a high fraud detection rate but also a substantially higher false positive rate.

### Numerical Feature Findings

- Detected fraudulent transactions had a mean transaction amount of 36,982.08.
- Missed fraudulent transactions had a lower mean transaction amount of 10,652.83.
- False positives had a mean transaction amount of 25,960.61.
- Correctly identified legitimate transactions had a mean transaction amount of 7,126.94.

These descriptive findings suggest that the model struggled to distinguish some legitimate high-value transactions from fraudulent ones.

### Threshold Distance Findings

A total of 81 misclassified transactions were within 0.01 probability units of the primary decision threshold.

Most errors were outside this narrow boundary region, indicating that threshold proximity alone does not explain the model's errors.

No threshold changes were made following error analysis.

## 17. Deployment Artifact Preparation

The selected model was packaged into a compact inference bundle.

### Deployment Package

| File | Purpose |
|---|---|
| final_model.keras | Trained ANN model |
| preprocessor.joblib | Fitted preprocessing pipeline |
| calibrator.joblib | Sigmoid probability calibrator |
| deployment_config.json | Model configuration and operating modes |
| manifest.json | SHA-256 artifact integrity manifest |
| predictor.py | Reusable inference engine |
| requirements.txt | Version-pinned direct dependencies |
| test_metrics.json | Independent test performance |

- Total deployment files: 8
- Trained model artifacts: 3
- Sum of deployment file sizes: 53.10 KB
- File system allocated disk space: 76 KB

No raw datasets or experimental model artifacts were included in the deployment package.

## 18. Deployment Verification

All deployment verification checks passed.

- Artifact integrity verification
- Model structure verification
- Feature order verification
- Raw ANN score equivalence
- Calibrated probability equivalence
- Classification equivalence
- Single transaction prediction
- Batch transaction prediction
- Invalid input rejection

All 1,500 deployment predictions were verified against the previously recorded independent test predictions.

The reported maximum probability difference was 0.0000000000.

The deployment package reproduced the audited model behavior at the tested primary operating threshold.

## 19. Final Inference Architecture

Engineered Transaction Input

↓ 

Input Validation

↓ 

Fitted Preprocessor

↓

17 Processed Input Features

↓

Regularized Small ANN

↓

Raw ANN Score

↓

Logit Transformation

↓

Sigmoid Probability Calibration

↓

Calibrated Fraud Probability

↓

Threshold-Based Classification

↓

Flag for Review / Not Flagged

## 20. Software Environment

| Software | Version |
|---|---|
| Python | 3.12.16 |
| TensorFlow | 2.22.0 |
| Keras | 3.16.0 |
| Scikit-learn | 1.10.0 |
| NumPy | 2.5.5 |
| Pandas | 3.1.2 |
| Joblib | 1.6.0 |
| Operating System | macOS |
| Architecture | ARM64 |
| Development Device | MacBook Air M5 |

## 21. Generated Day 7 Reports

Day 7 generated the following outputs:

- Unified candidate registry
- Historical model comparison report
- Final classification leaderboard
- Probability calibration leaderboard
- Cost-sensitive model comparison
- Cost sensitivity analysis
- Final model selection configuration
- Frozen model configuration
- Artifact integrity manifest
- Validation reproduction report
- Independent test evaluation report
- Individual test predictions
- Test evaluation audit record
- Validation versus test comparison
- False positive and false negative reports
- Subgroup error analysis
- Deployment verification report

A total of 30 final evaluation visualizations were generated.

## 22. Project Limitations

- The model was trained and evaluated using synthetic financial transaction data.
- Its performance has not been established on real banking transactions.
- The primary operating mode has a high false positive rate.
- Fraud prediction precision remains relatively low.
- The cost analysis uses hypothetical relative costs.
- Small subgroup sample sizes introduce statistical uncertainty.
- The model has not undergone external or temporal validation.
- Alternative operating modes have not undergone independent test evaluation.
- The deployment package accepts engineered input features.
- Cross-platform execution and production infrastructure have not been verified.

## 23. Future Improvements

- Train and evaluate using representative anonymized financial transaction datasets.
- Introduce historical transaction behavior features.
- Investigate stronger fraud discrimination models.
- Reduce false positives while maintaining useful fraud recall.
- Introduce realistic transaction-specific cost assumptions.
- Evaluate manual review capacity.
- Implement explainable AI techniques.
- Introduce model drift monitoring.
- Perform external and temporal validation.
- Develop an interactive fraud screening application.
- Support single and batch transaction analysis.

Any future model optimization should use development data and a new untouched evaluation dataset rather than tuning against the finalized test results.

## 24. Conclusion

FraudShield AI v1.0.0 successfully demonstrates an end-to-end educational financial fraud detection workflow using machine learning and artificial neural networks.

The selected calibrated ANN achieved a fraud recall of 70.94%, ROC-AUC of 0.7598 and Average Precision of 0.2468 on an independent synthetic test dataset.

Under the hypothetical 10:1 cost assumption, the model achieved an estimated cost reduction of 32.91% compared with the best constant baseline.

The model was successfully frozen, independently evaluated, analyzed for errors and packaged into a verified reusable inference engine.

Despite its limitations, particularly low precision and frequent false alerts, the project demonstrates systematic model development, reproducible evaluation and deployment preparation.

FraudShield AI is ready for educational application integration.

**Day 7 Status: Completed**