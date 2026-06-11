"""
Script: run_modeling.py
Purpose: Train fraud detection models for both datasets with SMOTE,
         evaluate with AUC-PR, F1, confusion matrix.
"""

import sys
sys.path.insert(0, '.')
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')
import os
os.makedirs('models', exist_ok=True)
os.makedirs('data/processed', exist_ok=True)

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (f1_score, roc_auc_score, confusion_matrix,
                              classification_report, average_precision_score,
                              precision_recall_curve)
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
import pickle

from src.preprocessing import (load_fraud_data, load_ip_data, load_creditcard_data,
                                merge_ip_country, engineer_fraud_features,
                                encode_fraud_features, encode_creditcard_features)

print("="*60)
print("FRAUD DETECTION - MODELING PIPELINE")
print("="*60)


def evaluate_model(name, model, X_test, y_test, dataset):
    """Evaluate model and print metrics."""
    preds = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]

    f1 = f1_score(y_test, preds)
    auc_pr = average_precision_score(y_test, proba)
    auc_roc = roc_auc_score(y_test, proba)
    cm = confusion_matrix(y_test, preds)

    print(f"\n── {name} [{dataset}] ──")
    print(f"  F1 Score:  {f1:.4f}")
    print(f"  AUC-PR:    {auc_pr:.4f}")
    print(f"  AUC-ROC:   {auc_roc:.4f}")
    print(f"  Confusion Matrix:\n{cm}")
    print(classification_report(y_test, preds, target_names=['Legit','Fraud']))

    return {'Model': name, 'Dataset': dataset, 'F1': round(f1, 4),
            'AUC-PR': round(auc_pr, 4), 'AUC-ROC': round(auc_roc, 4)}


def plot_pr_curve(models_dict, X_test, y_test, title, filename):
    """Plot precision-recall curves for multiple models."""
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = ['#e74c3c', '#2980b9', '#27ae60']
    for (name, model), color in zip(models_dict.items(), colors):
        proba = model.predict_proba(X_test)[:, 1]
        precision, recall, _ = precision_recall_curve(y_test, proba)
        ap = average_precision_score(y_test, proba)
        ax.plot(recall, precision, color=color, lw=2,
                label=f'{name} (AP={ap:.3f})')
    ax.set_xlabel('Recall')
    ax.set_ylabel('Precision')
    ax.set_title(title, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  → Saved {filename}")


def plot_confusion_matrices(models_dict, X_test, y_test, title, filename):
    """Plot confusion matrices side by side."""
    n = len(models_dict)
    fig, axes = plt.subplots(1, n, figsize=(5*n, 4))
    fig.suptitle(title, fontsize=13, fontweight='bold')
    if n == 1:
        axes = [axes]
    for ax, (name, model) in zip(axes, models_dict.items()):
        preds = model.predict(X_test)
        cm = confusion_matrix(y_test, preds)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                    xticklabels=['Legit','Fraud'],
                    yticklabels=['Legit','Fraud'])
        ax.set_title(name)
        ax.set_ylabel('Actual')
        ax.set_xlabel('Predicted')
    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  → Saved {filename}")


# ══════════════════════════════════════════════════════════════
# PIPELINE 1: FRAUD_DATA (E-COMMERCE)
# ══════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("PIPELINE 1: E-COMMERCE FRAUD (Fraud_Data.csv)")
print("="*60)

fraud = load_fraud_data()
ip = load_ip_data()
fraud_geo = merge_ip_country(fraud, ip)
fraud_feat = engineer_fraud_features(fraud_geo)
fraud_enc = encode_fraud_features(fraud_feat)

print(f"\nFinal feature set shape: {fraud_enc.shape}")
print(f"Target distribution:\n{fraud_enc['class'].value_counts()}")

X_fraud = fraud_enc.drop(columns=['class'])
y_fraud = fraud_enc['class']

# Handle any remaining object columns
for col in X_fraud.select_dtypes(include='object').columns:
    X_fraud[col] = pd.Categorical(X_fraud[col]).codes

X_fraud = X_fraud.fillna(X_fraud.median(numeric_only=True))

X_train_f, X_test_f, y_train_f, y_test_f = train_test_split(
    X_fraud, y_fraud, test_size=0.2, random_state=42, stratify=y_fraud)

print(f"\nBefore SMOTE: {y_train_f.value_counts().to_dict()}")
smote = SMOTE(random_state=42)
X_train_f_sm, y_train_f_sm = smote.fit_resample(X_train_f, y_train_f)
print(f"After SMOTE:  {pd.Series(y_train_f_sm).value_counts().to_dict()}")

scaler_f = StandardScaler()
X_train_f_sc = scaler_f.fit_transform(X_train_f_sm)
X_test_f_sc = scaler_f.transform(X_test_f)

# Train models
print("\nTraining Logistic Regression...")
lr_f = LogisticRegression(max_iter=1000, random_state=42, C=0.1)
lr_f.fit(X_train_f_sc, y_train_f_sm)

print("Training Random Forest...")
rf_f = RandomForestClassifier(n_estimators=100, max_depth=10,
                               random_state=42, n_jobs=-1)
rf_f.fit(X_train_f_sm, y_train_f_sm)

print("Training XGBoost...")
xgb_f = XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.05,
                       random_state=42, n_jobs=-1, verbosity=0,
                       eval_metric='aucpr')
xgb_f.fit(X_train_f_sm, y_train_f_sm)

# Evaluate
results = []
results.append(evaluate_model('Logistic Regression', lr_f, X_test_f_sc, y_test_f, 'E-commerce'))
results.append(evaluate_model('Random Forest', rf_f, X_test_f, y_test_f, 'E-commerce'))
results.append(evaluate_model('XGBoost', xgb_f, X_test_f, y_test_f, 'E-commerce'))

fraud_models = {'Logistic Regression': lr_f,
                'Random Forest': rf_f,
                'XGBoost': xgb_f}

plot_pr_curve(
    {'LR': lr_f, 'RF': rf_f, 'XGB': xgb_f},
    X_test_f_sc, y_test_f,
    'Precision-Recall Curve — E-commerce Fraud',
    'data/processed/plot8_pr_curve_fraud.png'
)

plot_confusion_matrices(
    {'LR': lr_f, 'RF': rf_f, 'XGB': xgb_f},
    X_test_f, y_test_f,
    'Confusion Matrices — E-commerce Fraud',
    'data/processed/plot9_cm_fraud.png'
)


# ══════════════════════════════════════════════════════════════
# PIPELINE 2: CREDITCARD
# ══════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("PIPELINE 2: BANK CREDIT CARD FRAUD (creditcard.csv)")
print("="*60)

cc = load_creditcard_data()
cc = encode_creditcard_features(cc)

X_cc = cc.drop(columns=['Class'])
y_cc = cc['Class']

X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(
    X_cc, y_cc, test_size=0.2, random_state=42, stratify=y_cc)

print(f"\nBefore SMOTE: {y_train_c.value_counts().to_dict()}")
X_train_c_sm, y_train_c_sm = smote.fit_resample(X_train_c, y_train_c)
print(f"After SMOTE:  {pd.Series(y_train_c_sm).value_counts().to_dict()}")

scaler_c = StandardScaler()
X_train_c_sc = scaler_c.fit_transform(X_train_c_sm)
X_test_c_sc = scaler_c.transform(X_test_c)

print("\nTraining Logistic Regression...")
lr_c = LogisticRegression(max_iter=1000, random_state=42, C=0.1)
lr_c.fit(X_train_c_sc, y_train_c_sm)

print("Training Random Forest...")
rf_c = RandomForestClassifier(n_estimators=100, max_depth=10,
                               random_state=42, n_jobs=-1)
rf_c.fit(X_train_c_sm, y_train_c_sm)

print("Training XGBoost...")
xgb_c = XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.05,
                       random_state=42, n_jobs=-1, verbosity=0,
                       eval_metric='aucpr')
xgb_c.fit(X_train_c_sm, y_train_c_sm)

results.append(evaluate_model('Logistic Regression', lr_c, X_test_c_sc, y_test_c, 'Creditcard'))
results.append(evaluate_model('Random Forest', rf_c, X_test_c, y_test_c, 'Creditcard'))
results.append(evaluate_model('XGBoost', xgb_c, X_test_c, y_test_c, 'Creditcard'))

plot_pr_curve(
    {'LR': lr_c, 'RF': rf_c, 'XGB': xgb_c},
    X_test_c_sc, y_test_c,
    'Precision-Recall Curve — Credit Card Fraud',
    'data/processed/plot10_pr_curve_cc.png'
)

plot_confusion_matrices(
    {'LR': lr_c, 'RF': rf_c, 'XGB': xgb_c},
    X_test_c, y_test_c,
    'Confusion Matrices — Credit Card Fraud',
    'data/processed/plot11_cm_cc.png'
)

# ── Results table ──────────────────────────────────────────────
print("\n" + "="*60)
print("MODEL COMPARISON TABLE")
print("="*60)
results_df = pd.DataFrame(results)
print(results_df.to_string(index=False))

# ── Save best models ───────────────────────────────────────────
print("\nSaving best models...")
with open('models/xgb_fraud.pkl', 'wb') as f:
    pickle.dump(xgb_f, f)
with open('models/xgb_creditcard.pkl', 'wb') as f:
    pickle.dump(xgb_c, f)
with open('models/scaler_fraud.pkl', 'wb') as f:
    pickle.dump(scaler_f, f)
with open('models/scaler_creditcard.pkl', 'wb') as f:
    pickle.dump(scaler_c, f)
with open('models/feature_names_fraud.pkl', 'wb') as f:
    pickle.dump(list(X_fraud.columns), f)
with open('models/feature_names_cc.pkl', 'wb') as f:
    pickle.dump(list(X_cc.columns), f)

print("Models saved to models/")
print("\nMODELING COMPLETE.")