
# FraudShield AI - Exploratory Data Analysis

## 1. Dataset Overview

- Total dataset records: 10,000
- Training dataset records: 7,000
- Training dataset columns: 15
- Legitimate transactions: 6,454
- Fraudulent transactions: 546
- Fraud rate: 7.8%
- Missing values: 0
- Duplicate records: 0
- Total visualizations generated: 10

EDA was performed on the training dataset to avoid
using the validation and testing datasets for
exploratory model development.

## 2. Class Imbalance

The dataset contains 92.2% legitimate transactions
and 7.8% fraudulent transactions.

Accuracy alone is not sufficient for evaluating
fraud detection models.

Precision, recall, F1-score, PR-AUC, ROC-AUC and
confusion matrices will be used for evaluation.

## 3. Transaction Amount Analysis

Average legitimate transaction amount: INR 13,505.80

Average fraudulent transaction amount: INR 33,684.56

Fraudulent transactions have approximately 2.49 times
the average amount of legitimate transactions.

## 4. Transaction Type Analysis

- Payment: 5.62%
- Transfer: 11.14%
- Withdrawal: 7.04%

Transfer transactions have the highest observed
fraud rate.

## 5. Location Analysis

- Domestic: 6.88%
- International: 16.09%

International transactions have approximately
2.34 times the fraud rate of domestic transactions.

## 6. Device Analysis

- ATM: 6.58%
- Desktop: 8.47%
- Mobile: 7.73%

Desktop transactions have the highest observed
fraud rate among device categories.

## 7. Account Age Analysis

- Under 90 days: 18.75%
- 90-365 days: 6.10%
- 1-3 years: 7.32%
- 3-5 years: 6.81%
- 5-10 years: 8.16%

Accounts younger than 90 days have a higher
observed fraud rate.

## 8. Transaction Frequency Analysis

- 0-3 transactions: 5.22%
- 4-7 transactions: 8.04%
- 8-15 transactions: 13.56%
- 16-50 transactions: 29.51%

The observed fraud rate increases with transaction
frequency. Group sample sizes should also be
considered when interpreting these results.

## 9. Night Transaction Analysis

Approximately 19% of legitimate transactions
occurred during nighttime.

Approximately 33% of fraudulent transactions
occurred during nighttime.

Night transactions are associated with fraud
in the synthetic training dataset.

## 10. Feature Correlation Analysis

| Feature | Correlation |
|---|---:|
| Transaction_Amount | 0.1456 |
| Transaction_Frequency | 0.1291 |
| Is_Night_Transaction | 0.0921 |
| Previous_Fraud_Count | 0.0839 |
| Is_New_Account | 0.0625 |
| Transaction_DayOfWeek | 0.0053 |
| Account_Age | 0.0026 |
| Is_Weekend | 0.0013 |
| Transaction_Hour | -0.0670 |

Transaction amount and transaction frequency have
the strongest positive linear correlations among
the numerical features.

Correlation does not directly represent model
feature importance or causation.

## 11. Generated Visualizations

1. Fraud Class Distribution
2. Transaction Amount Distribution
3. Transaction Amount by Fraud Status
4. Fraud Rate by Transaction Type
5. Fraud Rate by Location
6. Fraud Rate by Device Type
7. Fraud Rate by Transaction Hour
8. Fraud Rate by Account Age
9. Fraud Rate by Transaction Frequency
10. Numerical Feature Correlation Heatmap

All visualizations are stored in reports/figures/.

## 12. Conclusion

The exploratory analysis identified several
patterns associated with simulated fraud, including:

- Higher transaction amounts
- Higher transaction frequency
- International transactions
- Transfer transactions
- Newly opened accounts
- Night transactions
- Previous fraud history

These findings will support feature preparation
and machine learning model development.

## 13. Limitations

The dataset is synthetic.

The observed patterns are influenced by the
assumptions used during dataset generation.

These findings do not establish real-world banking
fraud patterns or guarantee real-world performance.

## 14. Developer

Farzin Mansoor
FraudShield AI
