# Fraud Detection — E-commerce and Bank Transactions

End-to-end fraud detection system built for Adey Innovations Inc., covering two independent transaction streams: e-commerce behavioral data and anonymized bank credit card transactions.

## Project Overview

Fraud detection is a high-stakes classification problem with severe class imbalance. This project builds, evaluates, and explains machine learning models that minimize both false positives (frustrated customers) and false negatives (financial loss).

## Datasets

| Dataset | Records | Features | Fraud Rate |
|---------|---------|----------|------------|
| Fraud_Data.csv | 151,112 | 11 | 9.36% |
| IpAddress_to_Country.csv | 138,846 | 3 | N/A — IP lookup table |
| creditcard.csv | 284,807 | 31 | 0.17% |

## Project Structure
fraud-detection/
├── data/
│   ├── raw/                    # Original datasets (not committed)
│   └── processed/              # Plots and processed CSVs
├── notebooks/                  # Jupyter notebooks (EDA, modeling, SHAP)
├── scripts/
│   ├── run_eda.py              # Full EDA pipeline — 7 visualizations
│   ├── run_modeling.py         # Model training and evaluation
│   └── run_shap.py             # SHAP explainability analysis
├── src/
│   └── preprocessing.py        # Reusable preprocessing functions
├── tests/
│   └── test_preprocessing.py   # 13 unit tests (all passing)
├── models/                     # Saved XGBoost models and scalers
├── requirements.txt
└── .github/workflows/          # CI — runs tests on every push

## Setup

```bash
git clone https://github.com/mycodebook123/fraud-detection.git
cd fraud-detection
pip install -r requirements.txt
```

Add the three raw datasets to `data/raw/` (not committed — see `.gitignore`).

## Run the Pipeline

```bash
# Task 1 — EDA and feature engineering
python scripts/run_eda.py

# Task 2 — Model training and evaluation
python scripts/run_modeling.py

# Task 3 — SHAP explainability
python scripts/run_shap.py

# Unit tests
pytest tests/ -v
```

## Key Findings

### EDA
- **Fraud_Data**: 9.36% fraud rate. Fraudulent purchases happen almost immediately after signup — fraud median is 0.0 hours since signup vs 1,443 hours for legitimate transactions.
- **Creditcard**: Only 0.17% fraud rate — extreme imbalance requiring careful metric selection.
- Top fraud countries: United States (5,551 cases), China (1,043), Japan (715).
- Fraud transactions cluster at specific hours of the day and show higher device reuse rates.

### Feature Engineering (Fraud_Data)
- `time_since_signup` — hours between account creation and purchase (most powerful signal)
- `hour_of_day`, `day_of_week` — temporal fraud patterns
- `device_txn_count`, `user_txn_count` — transaction velocity per device and user
- IP-to-country geolocation via range-based lookup (`pd.merge_asof`) — 85.5% coverage

### Class Imbalance Handling
SMOTE (Synthetic Minority Oversampling Technique) applied to training set only. This balances classes without leaking test data. Justification: SMOTE generates synthetic minority samples rather than simply duplicating, preserving the decision boundary more faithfully than random oversampling.

| Dataset | Before SMOTE | After SMOTE |
|---------|-------------|-------------|
| Fraud_Data (train) | 109,568 legit / 11,321 fraud | 109,568 / 109,568 |
| Creditcard (train) | 227,451 legit / 394 fraud | 227,451 / 227,451 |

### Model Results

| Model | Dataset | F1 | AUC-PR | AUC-ROC |
|-------|---------|-----|--------|---------|
| Logistic Regression | E-commerce | 0.6768 | 0.6147 | 0.8046 |
| Random Forest | E-commerce | 0.6451 | 0.6511 | 0.8062 |
| XGBoost | E-commerce | 0.5851 | 0.6662 | 0.8215 |
| Logistic Regression | Creditcard | 0.1102 | 0.7138 | 0.9700 |
| Random Forest | Creditcard | 0.5608 | 0.7964 | 0.9800 |
| XGBoost | Creditcard | 0.5119 | 0.8390 | 0.9757 |

**Selected models: XGBoost for both datasets.**
XGBoost achieves the highest AUC-PR on both pipelines (0.6662 e-commerce, 0.8390 creditcard), making it the best at ranking fraud cases — the metric that matters most when fraud is rare. AUC-PR is preferred over accuracy and AUC-ROC on heavily imbalanced data because it focuses on the minority class performance directly.

### SHAP Insights

**E-commerce top fraud drivers:**
1. `time_since_signup` — purchases within hours of account creation are the strongest fraud signal
2. `country_China`, `country_Unknown` — certain geolocations carry elevated risk
3. `country_Japan`, `country_United States` — volume-driven fraud concentration
4. `country_France`, `country_Germany` — mid-tier risk countries

**Credit card top fraud drivers:**
1. `V14` — dominates with 55.7% importance; a PCA-transformed behavioral feature strongly associated with fraud
2. `V4`, `V12` — secondary anonymized features
3. `Amount_scaled` — transaction size contributes to fraud prediction

### Business Recommendations

1. **Flag purchases within 2 hours of signup for additional verification.** SHAP confirms `time_since_signup` is the single most important fraud predictor in e-commerce. A step-up authentication rule (OTP, email confirmation) for new accounts making immediate purchases would reduce fraud with minimal friction for legitimate users who typically wait days before purchasing.

2. **Apply country-based risk scoring.** Transactions from high-risk geolocations (China, Unknown IP) show significantly elevated fraud rates. Routing these through stricter fraud checks or requiring additional authentication would catch a disproportionate share of fraud cases.

3. **Monitor device velocity in real time.** Devices appearing in multiple transactions in short windows are a strong fraud signal. A real-time rule limiting transactions per device per hour — combined with the XGBoost score — would catch coordinated fraud rings.

4. **For credit card fraud, prioritize recall over precision.** With only 0.17% fraud rate and V14 dominating, even small changes in the V14 threshold catch significantly more fraud. Given the financial cost of missed fraud vs the low cost of blocking a card temporarily, tuning the decision threshold to 0.3 instead of 0.5 is recommended.

5. **Retrain models monthly.** Fraud patterns shift rapidly. The model's strong performance on historical data will degrade without regular retraining on fresh transactions.

## CI/CD

GitHub Actions runs unit tests automatically on every push to `main`, `task-1`, `task-2`, and `task-3` branches. See `.github/workflows/unittests.yml`.

## Run Tests

```bash
pytest tests/ -v
# 13 passed in 3.09s
```
