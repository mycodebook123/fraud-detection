# Fraud Detection — E-commerce and Bank Transactions

End-to-end fraud detection system for Adey Innovations Inc., covering two transaction streams: e-commerce (Fraud_Data.csv) and bank credit card (creditcard.csv).

## Datasets

| Dataset | Records | Features | Fraud Rate |
|---------|---------|----------|------------|
| Fraud_Data.csv | ~150,000 | 11 | ~9% |
| IpAddress_to_Country.csv | ~138,000 | 3 | N/A (lookup table) |
| creditcard.csv | ~284,807 | 30 | ~0.17% |

## Project Structure

fraud-detection/
├── data/raw/                          # Raw datasets (not committed)
├── data/processed/                    # Cleaned feature-engineered data
├── notebooks/
│   ├── eda-fraud-data.ipynb           # EDA for e-commerce dataset
│   ├── eda-creditcard.ipynb           # EDA for credit card dataset
│   ├── feature-engineering.ipynb     # Feature engineering
│   ├── modeling.ipynb                 # Model training and evaluation
│   └── shap-explainability.ipynb     # SHAP analysis
├── src/                               # Reusable modules
├── tests/                             # Unit tests
├── models/                            # Saved model artifacts
└── scripts/                           # Standalone scripts

## Setup

```bash
pip install -r requirements.txt
```

## Key Findings

- E-commerce fraud is driven by transaction velocity and time-since-signup
- IP geolocation reveals country-level fraud concentration
- Credit card fraud detected via PCA-transformed behavioral features
- SMOTE applied to training set only to handle class imbalance

## Run Tests

```bash
pytest tests/ -v
```