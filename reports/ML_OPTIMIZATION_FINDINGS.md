
# FraudShield AI - Machine Learning Optimization Findings

## 1. Objective

The objective of machine learning optimization is to improve
fraud detection performance, reduce overfitting, handle class
imbalance, optimize classification thresholds, and improve
fraud probability estimation.

## 2. Dataset Configuration

- Total transactions: 10,000
- Legitimate transactions: 9,220
- Fraudulent transactions: 780
- Fraud rate: 7.8%
- Training samples: 7,000
- Validation samples: 1,500
- Testing samples: 1,500
- Engineered input features: 12
- Processed input features: 17
- Random state: 42

The test dataset remains untouched during model development
and optimization.

## 3. Stratified K-Fold Cross-Validation

Five-fold stratified cross-validation was performed to
evaluate model stability and generalization.

Preprocessing was fitted independently within each fold
to prevent data leakage.

Seven initial model configurations were evaluated using
35 cross-validation training runs.

Weighted Logistic Regression achieved the strongest mean
cross-validation F1-score among the initial configurations.

- Mean CV F1-score: 0.2611
- F1 standard deviation: 0.0178
- Mean CV ROC-AUC: 0.7493

## 4. Logistic Regression Optimization

GridSearchCV was used to optimize regularization strength,
class weights, and solver selection.

- Parameter combinations: 126
- Cross-validation training runs: 630
- Best alpha: 0.001
- Best class weight: {0: 1, 1: 8}
- Best solver: lbfgs
- Best mean CV F1-score: 0.2899
- Validation F1-score: 0.2806

The optimized model improved fraud classification while
maintaining a small training-validation performance gap.

## 5. Decision Tree Optimization

GridSearchCV was used to optimize tree depth, splitting
criteria, class weights, minimum samples, and pruning.

- Parameter combinations: 720
- Cross-validation training runs: 3,600
- Best criterion: gini
- Best maximum depth: 5
- Best minimum samples split: 30
- Best minimum samples leaf: 1
- Best class weight: {0: 1, 1: 8}
- Best pruning alpha: 0.001

### Performance Improvement

| Metric | Original | Optimized |
|---|---:|---:|
| Tree depth | 24 | 5 |
| Leaf nodes | 751 | 26 |
| Total nodes | 1501 | 51 |
| Recall | 0.1795 | 0.4957 |
| F1-score | 0.1597 | 0.2538 |
| ROC-AUC | 0.5446 | 0.6836 |

Hyperparameter tuning substantially reduced tree complexity
and overfitting.

## 6. Random Forest Optimization

RandomizedSearchCV was used to identify improved Random
Forest hyperparameters.

The optimization focused on controlling tree complexity,
handling class imbalance, and improving fraud detection.

### Tuned Random Forest Validation Performance

- Accuracy: 0.8353
- Precision: 0.2124
- Recall: 0.4103
- F1-score: 0.2799
- ROC-AUC: 0.7158
- Average Precision: 0.2317

Threshold optimization further improved the validation
F1-score to 0.2884.

## 7. Isolation Forest Optimization

RandomizedSearchCV was used to optimize anomaly detection.

- Possible parameter combinations: 432
- Evaluated combinations: 60
- Cross-validation training runs: 300

### Best Hyperparameters

- Number of estimators: 200
- Maximum samples: 1024
- Maximum features: 0.5
- Contamination: 0.15
- Bootstrap: False

### Validation Performance

| Metric | Original | Optimized |
|---|---:|---:|
| Accuracy | 0.8720 | 0.8107 |
| Precision | 0.1951 | 0.1535 |
| Recall | 0.2051 | 0.3162 |
| F1-score | 0.2000 | 0.2067 |
| ROC-AUC | 0.6491 | 0.6502 |

Fraud detection increased from 24 to 37 transactions,
although false positives also increased.

Isolation Forest fitting did not use fraud labels.
Fraud labels were used for model scoring and selection.

Anomaly scores are not interpreted as fraud probabilities.

## 8. Feature Transformation

Logarithmic feature transformation was evaluated to reduce
the influence of highly skewed numerical distributions.

Log Logistic Regression achieved the strongest validation
F1-score among the feature transformation experiments.

- Accuracy: 0.7927
- Precision: 0.1930
- Recall: 0.5214
- F1-score: 0.2818
- ROC-AUC: 0.7245
- Average Precision: 0.2336

## 9. Classification Threshold Optimization

Classification thresholds were selected using out-of-fold
predictions generated from training data.

Three threshold strategies were considered:

1. Default threshold
2. F1-optimized threshold
3. Recall-oriented threshold

The recall-oriented strategy used a training OOF recall
target of at least 70%.

Optimized Log Logistic Regression achieved a validation
F1-score of 0.2898 before probability calibration.

The recall target is an experimental design choice and
does not guarantee 70% recall on unseen data.

## 10. Probability Calibration

Probability calibration was performed to improve the
reliability of fraud probability estimates.

Calibration methods:

- Sigmoid calibration
- Isotonic calibration

Four supervised models were evaluated.

- Total configurations: 12
- Calibration fold training runs: 40
- Calibrated pipelines saved: 8

### Calibration Performance

| Model | Original Brier | Best Calibrated Brier |
|---|---:|---:|
| Tuned Logistic Regression | 0.149618 | 0.067399 |
| Log Logistic Regression | 0.152570 | 0.066709 |
| Tuned Decision Tree | 0.157689 | 0.069190 |
| Tuned Random Forest | 0.150258 | 0.066939 |

Sigmoid Log Logistic Regression achieved the lowest
validation Brier Score of 0.066709.

Its mean predicted fraud probability was 7.8579%,
compared with the actual fraud rate of 7.8%.

## 11. Optimized Model Comparison

The combined leaderboard contained 65 named evaluation
configurations across different development stages.

Some configurations represent repeated evaluations of
the same underlying model.

- Previous configurations: 41
- Calibrated configurations: 24
- Calibrated pipelines: 8
- Outer cross-validation runs: 40
- Out-of-fold predictions: 56,000

### Top Model Configurations

| Model Configuration | F1-score |
|---|---:|
| Optimized Isotonic Log Logistic Regression | 0.2958 |
| Optimized Sigmoid Log Logistic Regression | 0.2937 |
| Optimized Log Logistic Regression | 0.2898 |
| Optimized Tuned Random Forest | 0.2884 |
| Optimized Isotonic Tuned Random Forest | 0.2884 |
| Optimized Sigmoid Tuned Random Forest | 0.2875 |

## 12. Leading Classification Candidate

Model: Log Logistic Regression

Calibration: Isotonic

Optimized classification threshold:
0.15533826212064764

### Validation Performance

- Accuracy: 0.8667
- Precision: 0.2515
- Recall: 0.3590
- F1-score: 0.2958
- ROC-AUC: 0.7242
- Average Precision: 0.2154
- Brier Score: 0.066801

### Confusion Matrix

- True negatives: 1258
- False positives: 125
- False negatives: 75
- True positives: 42

Saved artifact:

artifacts/calibrated_isotonic_log_logistic_regression.joblib

## 13. Leading Probability Calibration Candidate

Model: Log Logistic Regression

Calibration: Sigmoid

- Brier Score: 0.066709
- Log Loss: 0.247552
- Expected Calibration Error: 0.007759
- ROC-AUC: 0.724518
- Average Precision: 0.233561

Saved artifact:

artifacts/calibrated_sigmoid_log_logistic_regression.joblib

## 14. Leading Recall Candidate

Model: Recall-oriented Isotonic Tuned Logistic Regression

- Recall: 0.7521
- Precision: 0.1362
- F1-score: 0.2307
- Fraud detected: 88
- Fraud missed: 29
- False positives: 558

This configuration detects more fraudulent transactions
but generates a significantly higher number of false alerts.

## 15. Overall Performance Improvement

| Development Stage | Best Validation F1-score |
|---|---:|
| Baseline | 0.0000 |
| Initial ML models | 0.2000 |
| Imbalance handling | 0.2646 |
| Hyperparameter tuning | 0.2806 |
| Feature transformation | 0.2818 |
| Threshold optimization | 0.2898 |
| Calibration and threshold optimization | 0.2958 |

The optimization process achieved approximately 47.89%
relative F1-score improvement over the strongest initial
machine learning model.

## 16. Saved Configuration Files

- artifacts/calibration_registry.json
- artifacts/calibrated_thresholds.json
- artifacts/optimized_model_candidates.json

These files preserve calibrated model information,
classification thresholds, and provisional model candidates.

## 17. Evaluation Limitations

- The dataset is synthetically generated.
- Results do not establish real-world banking performance.
- Fraud detection remains challenging due to class imbalance.
- The leading F1 configuration misses 75 of 117 validation
  fraud cases.
- Higher recall may introduce excessive false positives.
- Validation data has been examined repeatedly.
- Model selection may therefore introduce selection optimism.
- Calibration does not guarantee accurate individual risk
  predictions.
- Final performance must be assessed using untouched test data.

## 18. Conclusion

Machine learning optimization improved fraud detection,
reduced overfitting, and improved probability estimation.

Log Logistic Regression emerged as the leading traditional
machine learning candidate.

However, final model selection remains pending until the
Artificial Neural Network experiments are completed.

The selected final model will subsequently be evaluated
using the untouched test dataset.

Status: Machine Learning Optimization Completed.

Next Phase: Artificial Neural Network Development.
