# FraudShield AI – Machine Learning Model Findings

## 1. Objective

The objective of this stage is to train, evaluate and compare machine learning models for identifying fraudulent financial transactions.

## 2. Dataset Information

| Parameter | Value |
|---|---:|
| Total transactions | 10,000 |
| Training samples | 7,000 |
| Validation samples | 1,500 |
| Test samples | 1,500 |
| Input features before encoding | 12 |
| Input features after encoding | 17 |
| Fraud proportion | 7.8% |

## 3. Initial Model Performance

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Baseline | 0.9220 | 0.0000 | 0.0000 | 0.0000 | 0.5000 |
| Logistic Regression | 0.9220 | 0.5000 | 0.0256 | 0.0488 | 0.7355 |
| Decision Tree | 0.8527 | 0.1438 | 0.1795 | 0.1597 | 0.5446 |
| Random Forest | 0.9213 | 0.4444 | 0.0342 | 0.0635 | 0.6671 |
| Isolation Forest | 0.8720 | 0.1951 | 0.2051 | 0.2000 | 0.6491 |

## 4. Problems Identified

- Significant class imbalance between legitimate and fraudulent transactions.
- High accuracy does not necessarily indicate effective fraud detection.
- Initial Logistic Regression and Random Forest models have very low fraud recall.
- Decision Tree and Random Forest demonstrate substantial overfitting.
- Default classification thresholds may not be suitable for imbalanced fraud detection.

## 5. Class Weighting

Balanced class weights were calculated using training data.

- Legitimate class weight: 0.5423
- Fraudulent class weight: 6.4103
- Fraud-to-legitimate weight ratio: 11.8205

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Weighted Logistic Regression | 0.7147 | 0.1656 | 0.6581 | 0.2646 |
| Weighted Decision Tree | 0.8560 | 0.1439 | 0.1709 | 0.1562 |
| Weighted Random Forest | 0.9073 | 0.2609 | 0.1026 | 0.1472 |

Class weighting significantly improved Logistic Regression recall and F1-score at the default threshold.

## 6. Oversampling Techniques

Two oversampling techniques were implemented:

- Random Oversampling
- SMOTENC (Synthetic Minority Over-sampling Technique for Nominal and Continuous features)

Both techniques increased the training dataset from 7,000 to 12,908 samples.

| Method | Legitimate | Fraudulent | Total |
|---|---:|---:|---:|
| Original | 6,454 | 546 | 7,000 |
| Random Oversampling | 6,454 | 6,454 | 12,908 |
| SMOTENC | 6,454 | 6,454 | 12,908 |

Oversampling was applied only to the training dataset.

## 7. Oversampled Model Performance

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| ROS Logistic Regression | 0.7127 | 0.1602 | 0.6325 | 0.2556 |
| ROS Decision Tree | 0.8567 | 0.1288 | 0.1453 | 0.1365 |
| ROS Random Forest | 0.9140 | 0.2692 | 0.0598 | 0.0979 |
| SMOTENC Logistic Regression | 0.7193 | 0.1577 | 0.5983 | 0.2496 |
| SMOTENC Decision Tree | 0.7433 | 0.1012 | 0.2906 | 0.1501 |
| SMOTENC Random Forest | 0.8407 | 0.1720 | 0.2735 | 0.2112 |

## 8. Current Leading Model

Weighted Logistic Regression achieved the highest validation F1-score among all 14 model configurations.

- Accuracy: 71.47%
- Precision: 16.56%
- Recall: 65.81%
- F1-score: 26.46%
- ROC-AUC: 0.7373
- Average Precision: 0.2200

### Confusion Matrix

| Actual / Predicted | Legitimate | Fraudulent |
|---|---:|---:|
| Legitimate | 995 | 388 |
| Fraudulent | 40 | 77 |

The model successfully identified 77 out of 117 fraudulent validation transactions.

## 9. Overfitting Analysis

Weighted Logistic Regression:

- Training F1-score: 0.2653
- Validation F1-score: 0.2646

Weighted Decision Tree:

- Training F1-score: 1.0000
- Validation F1-score: 0.1562

Weighted Random Forest:

- Training F1-score: 0.9973
- Validation F1-score: 0.1472

Weighted Logistic Regression demonstrates a small training-validation performance gap. Decision Tree and Random Forest require further regularization and hyperparameter optimization.

## 10. Key Findings

- Accuracy alone is insufficient for evaluating fraud detection.
- Class weighting provides the best observed improvement for Logistic Regression.
- SMOTENC provides the best observed F1-score for Random Forest.
- Oversampling does not guarantee improved model performance.
- Logistic Regression demonstrates the strongest observed fraud ranking performance.
- Further optimization is required to reduce false positives and improve fraud detection.

## 11. Data Leakage Prevention

- Preprocessing was fitted using training data.
- Oversampling was applied only to training data.
- Validation data was used for model comparison.
- Test data was not used for model training or selection.
- Future cross-validation must perform preprocessing and any resampling independently within each training fold.

## 12. Limitations

The dataset consists of synthetic financial transactions. Therefore, the results demonstrate model performance under simulated conditions and do not establish real-world banking fraud detection effectiveness.

Weighted and oversampled model outputs should not be interpreted as calibrated real-world fraud probabilities without further validation.

The current leading model still generates a substantial number of false positives.

## 13. Next Stage

- Stratified K-Fold Cross-Validation
- Hyperparameter Optimization
- Classification Threshold Optimization
- Model Calibration Assessment
- Artificial Neural Network Development
- Final Model Selection
- Independent Test Dataset Evaluation

## 14. Conclusion

A total of 14 model configurations were successfully trained and evaluated. Weighted Logistic Regression is the current leading model based on validation F1-score. Final model selection remains pending until optimization and neural network development are completed.