# FraudShield AI – ANN Development Findings

## 1. Objective

The objective of ANN development was to design, train, optimize and evaluate artificial neural networks for financial fraud detection and fraud probability estimation.

## 2. Development Environment

- Python 3.12.16
- TensorFlow 2.22.0
- Keras 3.16.0
- NumPy
- Scikit-learn
- macOS ARM64
- CPU-based training

## 3. Dataset Preparation

- Training samples: 7,000
- Validation samples: 1,500
- Reserved test samples: 1,500
- Input features: 17
- Output neurons: 1
- Fraud prevalence: 7.8%
- Data type: Float32

The preprocessing object was fitted using training data. Fold-specific preprocessing was used during ANN cross-validation.

## 4. Baseline ANN

The baseline architecture consisted of 17 input features, two hidden layers containing 64 and 32 neurons, and one sigmoid output neuron.

Validation results:

- Accuracy: 90.87%
- Precision: 26.19%
- Recall: 9.40%
- F1-score: 0.138365
- ROC-AUC: 0.6553
- Average precision: 0.1626

The baseline ANN demonstrated low fraud recall and overfitting.

## 5. Class Weighting

Class weighting was introduced to address the imbalanced dataset.

- Legitimate class weight: 0.542299
- Fraudulent class weight: 6.410256
- Fraud-to-legitimate weight ratio: 11.8205

The weighted ANN improved validation F1-score to 0.2099 and recall to 43.59%.

## 6. Architecture Experiments

Six ANN architectures were evaluated:

- Small ANN
- Compact ANN
- Standard ANN
- Wide ANN
- Deep ANN
- Deep Wide ANN

The Small ANN and Compact ANN demonstrated promising generalization and were shortlisted for further optimization.

## 7. Hyperparameter Optimization

Randomized hyperparameter experiments were performed using three-fold stratified cross-validation.

A total of 24 configurations and 72 cross-validation training runs were evaluated.

The selected hyperparameters for both shortlisted architectures were:

- Optimizer: Adam
- Learning rate: 0.0005
- Batch size: 64
- Fraud weight ratio: 8.0

The Tuned Small ANN achieved a validation F1-score of 0.261501.

## 8. Regularization and Early Stopping

The following techniques were investigated:

- Early stopping
- Dropout
- L2 regularization
- Combined regularization

These techniques were used to improve generalization and reduce overfitting.

The best regularized ANN achieved a validation F1-score of approximately 0.2788.

## 9. Threshold Optimization

Ten ANN candidates were evaluated using training out-of-fold predictions.

Three threshold strategies were investigated:

- Default threshold
- F1-optimized threshold
- Recall-oriented threshold

The best uncalibrated ANN achieved a validation F1-score of 0.292887.

## 10. Probability Calibration

Sigmoid and isotonic calibration were evaluated across ten ANN candidates.

- OOF predictions reused: 70,000
- Calibration mappings saved: 20
- Calibration configurations evaluated: 30

The Tuned Small ANN with sigmoid calibration achieved the lowest ANN validation Brier score of 0.066549.

Its mean predicted probability decreased from 33.344% before calibration to 7.8088% after calibration, compared with the observed fraud rate of 7.8%.

## 11. Final ANN Comparison

The final comparison included:

- Calibrated ANN candidates: 20
- Calibration cross-validation fits: 100
- Cross-fitted calibrated probabilities: 140,000
- New threshold evaluations: 60
- Total ANN evaluation rows: 108

These evaluation rows represent different model configurations and threshold strategies rather than 108 independent trained neural networks.

## 12. Leading ANN Classification Candidate

Model: Regularized Small ANN – Combined

Calibration: Sigmoid

Classification threshold: Approximately 0.168441

Validation performance:

| Metric | Value |
|---|---:|
| Accuracy | 0.887333 |
| Precision | 0.286885 |
| Recall | 0.299145 |
| F1-score | 0.292887 |
| ROC-AUC | 0.743652 |
| Average precision | 0.227288 |
| Brier score | 0.066952 |

Confusion matrix:

- True negatives: 1,296
- False positives: 87
- False negatives: 82
- True positives: 35

## 13. ANN Development Progression

| Development stage | Best validation F1-score |
|---|---:|
| Baseline ANN | 0.138365 |
| Class weighting | 0.2099 |
| Architecture experiments | 0.2382 |
| Hyperparameter optimization | 0.261501 |
| Regularization | 0.2788 |
| Threshold optimization | 0.292887 |
| Probability calibration | 0.292887 |

Relative F1-score improvement over the baseline ANN: 111.68%.

## 14. Traditional ML Comparison

The best traditional machine learning configuration achieved a validation F1-score of 0.295775, while the best ANN configuration achieved 0.292887.

Traditional ML demonstrated slightly higher best validation F1-score, whereas ANN candidates demonstrated stronger individual ROC-AUC and probability calibration results.

The final project model will be selected during the next development stage.

## 15. Saved Artifacts

The ANN development process generated:

- Trained Keras models
- Architecture and hyperparameter registries
- Regularized ANN models
- Calibration mappings
- Optimized threshold registries
- Final ANN candidate registry
- Performance evaluation reports
- Training history reports
- Confusion matrices
- ROC and precision-recall curves
- Calibration and comparison charts

## 16. Limitations

- The dataset is synthetic and does not represent verified real-world financial transactions.
- Fraud detection remains challenging because of class imbalance and overlapping transaction characteristics.
- Repeated validation comparisons may introduce model selection optimism.
- Cross-fitting calibration mappings on existing OOF scores is not equivalent to fully nested ANN calibration.
- The best F1-optimized ANN still misses a substantial proportion of fraudulent transactions.
- Further validation using real-world financial data would be necessary before production deployment.

## 17. Conclusion

ANN development successfully improved fraud classification and probability estimation through class weighting, architecture selection, hyperparameter optimization, regularization, threshold optimization and probability calibration.

All candidate verification checks passed. Existing ANN models were preserved, and the reserved test dataset remained unused for model evaluation.

The project is ready for final model selection and independent test evaluation.

Development status: Day 6 completed.