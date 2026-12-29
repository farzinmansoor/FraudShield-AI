
# FraudShield AI - Dataset Documentation

## 1. Dataset Overview

- Dataset Name: Financial Transactions Dataset
- File Name: financial_transactions.csv
- Dataset Type: Synthetic Dataset
- Total Records: 10,000
- Total Columns: 10
- Missing Values: 0
- Duplicate Records: 0
- Random Seed: 42
- Currency: INR
- Target Variable: Is_Fraud

## 2. Dataset Source

The dataset was generated using Python, NumPy and Pandas
for the FraudShield AI project.

No real customer information or confidential banking
records were used.

The dataset simulates financial transactions with
different amounts, transaction types, account ages,
locations, devices and transaction frequencies.

## 3. Data Generation Method

The following statistical methods were used:

- Lognormal distribution for transaction amounts.
- Random categorical sampling for transaction types,
  locations and devices.
- Uniform integer sampling for account age.
- Negative binomial distribution for transaction frequency.
- Poisson distribution for previous fraud counts.
- Sigmoid function for simulated fraud probabilities.
- Bernoulli sampling for fraud labels.

The target fraud rate was approximately 8%.

## 4. Data Dictionary

| Feature | Data Type | Description |
|---|---|---|
| Transaction_ID | String | Unique transaction identifier |
| Transaction_Amount | Float | Transaction amount in INR |
| Transaction_Type | String | Payment, Transfer or Withdrawal |
| Transaction_Time | String | Simulated transaction date and time |
| Account_Age | Integer | Age of the account in days |
| Transaction_Frequency | Integer | Number of transactions in the previous 24 hours |
| Location_Category | String | Domestic or International |
| Device_Type | String | Mobile, Desktop or ATM |
| Previous_Fraud_Count | Integer | Simulated previous fraud count |
| Is_Fraud | Integer | Binary fraud classification label |

## 5. Target Variable

The target variable is Is_Fraud.

- 0: Legitimate Transaction
- 1: Fraudulent Transaction

## 6. Class Distribution

| Class | Records | Percentage |
|---|---:|---:|
| Legitimate | 9220 | 92.2% |
| Fraudulent | 780 | 7.8% |
| Total | 10000 | 100% |

The dataset is imbalanced because the number of
legitimate transactions is significantly higher than
the number of fraudulent transactions.

## 7. Dataset Validation

All 14 dataset validation checks passed successfully.

The dataset contains valid feature values, unique
transaction IDs, valid timestamps and binary target labels.

## 8. Dataset Limitations

- The dataset is synthetic and does not represent actual
  financial transactions.
- Fraud probabilities are based on simulated risk assumptions.
- Transaction features are generated independently and
  may not capture realistic banking relationships.
- The dataset does not contain actual customer-level
  transaction histories.
- Transaction dates represent a simulated 2026 calendar year.
- Model performance on this dataset does not guarantee
  performance on real-world financial data.
- The project is intended for educational purposes.

## 9. Reproducibility

Generate the dataset:

python -m src.data.generate_dataset

Validate the dataset:

python -m src.data.validate_dataset

## 10. Developer

Farzin Mansoor
FraudShield AI
