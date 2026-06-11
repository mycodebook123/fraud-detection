"""
Script: run_shap.py
Purpose: SHAP explainability for best fraud detection models.
"""

import sys
sys.path.insert(0, '.')
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')
import pickle
import os
os.makedirs('data/processed', exist_ok=True)
import shap

from src.preprocessing import (load_fraud_data, load_ip_data, load_creditcard_data,
                                merge_ip_country, engineer_fraud_features,
                                encode_fraud_features, encode_creditcard_features)

print("="*60)
print("FRAUD DETECTION - SHAP EXPLAINABILITY")
print("="*60)

# ── Load saved models ──────────────────────────────────────────
with open('models/xgb_fraud.pkl', 'rb') as f:
    xgb_f = pickle.load(f)
with open('models/xgb_creditcard.pkl', 'rb') as f:
    xgb_c = pickle.load(f)
with open('models/feature_names_fraud.pkl', 'rb') as f:
    feature_names_fraud = pickle.load(f)
with open('models/feature_names_cc.pkl', 'rb') as f:
    feature_names_cc = pickle.load(f)

print("Models loaded.")

# ── Rebuild test sets ──────────────────────────────────────────
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE

print("\nRebuilding fraud test set...")
fraud = load_fraud_data()
ip    = load_ip_data()
fraud_geo  = merge_ip_country(fraud, ip)
fraud_feat = engineer_fraud_features(fraud_geo)
fraud_enc  = encode_fraud_features(fraud_feat)

for col in fraud_enc.select_dtypes(include='object').columns:
    fraud_enc[col] = pd.Categorical(fraud_enc[col]).codes
fraud_enc = fraud_enc.fillna(fraud_enc.median(numeric_only=True))

X_fraud = fraud_enc.drop(columns=['class'])
y_fraud = fraud_enc['class']
_, X_test_f, _, y_test_f = train_test_split(
    X_fraud, y_fraud, test_size=0.2, random_state=42, stratify=y_fraud)

print("Rebuilding creditcard test set...")
cc = load_creditcard_data()
cc = encode_creditcard_features(cc)
X_cc = cc.drop(columns=['Class'])
y_cc = cc['Class']
_, X_test_c, _, y_test_c = train_test_split(
    X_cc, y_cc, test_size=0.2, random_state=42, stratify=y_cc)

# ══════════════════════════════════════════════════════════════
# SHAP — E-COMMERCE FRAUD
# ══════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("SHAP ANALYSIS: E-COMMERCE FRAUD (XGBoost)")
print("="*60)

sample_f = X_test_f.sample(500, random_state=42)
explainer_f = shap.TreeExplainer(xgb_f)
shap_values_f = explainer_f.shap_values(sample_f)

# Plot 12: SHAP Summary Plot — Fraud
print("\nGenerating Plot 12: SHAP Summary (E-commerce)...")
fig, ax = plt.subplots(figsize=(10, 8))
shap.summary_plot(shap_values_f, sample_f, show=False, max_display=15)
plt.title('SHAP Feature Importance — E-commerce Fraud (XGBoost)',
          fontsize=13, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig('data/processed/plot12_shap_summary_fraud.png', dpi=150, bbox_inches='tight')
plt.close()
print("  → Saved plot12_shap_summary_fraud.png")

# Plot 13: SHAP Bar Plot (mean |SHAP|)
print("Generating Plot 13: SHAP Bar Plot (E-commerce)...")
shap.summary_plot(shap_values_f, sample_f, plot_type='bar',
                  show=False, max_display=15)
plt.title('Mean |SHAP| Feature Importance — E-commerce Fraud',
          fontsize=13, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig('data/processed/plot13_shap_bar_fraud.png', dpi=150, bbox_inches='tight')
plt.close()
print("  → Saved plot13_shap_bar_fraud.png")

# ── Built-in feature importance ────────────────────────────────
print("\nGenerating Plot 14: Built-in Feature Importance (E-commerce)...")
importances_f = pd.Series(xgb_f.feature_importances_, index=X_fraud.columns)
top10_f = importances_f.sort_values(ascending=False).head(10)

fig, ax = plt.subplots(figsize=(10, 6))
top10_f.sort_values().plot(kind='barh', ax=ax, color='#2980b9', alpha=0.8)
ax.set_title('XGBoost Built-in Feature Importance — E-commerce (Top 10)',
             fontsize=13, fontweight='bold')
ax.set_xlabel('Feature Importance Score')
plt.tight_layout()
plt.savefig('data/processed/plot14_builtin_importance_fraud.png', dpi=150, bbox_inches='tight')
plt.close()
print("  → Saved plot14_builtin_importance_fraud.png")
print("\nTop 10 features (built-in):")
print(top10_f.round(4).to_string())

# ── Force plots for individual predictions ─────────────────────
print("\nGenerating individual SHAP force plots (E-commerce)...")
preds_f = xgb_f.predict(X_test_f)
proba_f = xgb_f.predict_proba(X_test_f)[:, 1]

# Find examples
tp_idx = np.where((preds_f == 1) & (y_test_f.values == 1))[0]
fp_idx = np.where((preds_f == 1) & (y_test_f.values == 0))[0]
fn_idx = np.where((preds_f == 0) & (y_test_f.values == 1))[0]

print(f"  True Positives available:  {len(tp_idx)}")
print(f"  False Positives available: {len(fp_idx)}")
print(f"  False Negatives available: {len(fn_idx)}")

explainer_f2 = shap.TreeExplainer(xgb_f)

for label, idx_arr, fname in [
    ('True Positive (Correctly Identified Fraud)', tp_idx, 'plot15_force_tp_fraud.png'),
    ('False Positive (Legitimate Flagged as Fraud)', fp_idx, 'plot16_force_fp_fraud.png'),
    ('False Negative (Missed Fraud)', fn_idx, 'plot17_force_fn_fraud.png'),
]:
    if len(idx_arr) == 0:
        print(f"  No {label} found, skipping.")
        continue
    i = idx_arr[0]
    row = X_test_f.iloc[[i]]
    sv = explainer_f2.shap_values(row)
    ev = explainer_f2.expected_value

    fig, ax = plt.subplots(figsize=(14, 3))
    shap.waterfall_plot(
        shap.Explanation(
            values=sv[0],
            base_values=ev,
            data=row.values[0],
            feature_names=list(X_test_f.columns)
        ),
        show=False,
        max_display=10
    )
    plt.title(f'SHAP Force Plot — {label}\nPredicted prob: {proba_f[i]:.3f} | True label: {y_test_f.values[i]}',
              fontsize=11, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'data/processed/{fname}', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  → Saved {fname}")

# ══════════════════════════════════════════════════════════════
# SHAP — CREDITCARD
# ══════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("SHAP ANALYSIS: CREDIT CARD FRAUD (XGBoost)")
print("="*60)

sample_c = X_test_c.sample(500, random_state=42)
explainer_c = shap.TreeExplainer(xgb_c)
shap_values_c = explainer_c.shap_values(sample_c)

print("Generating Plot 18: SHAP Summary (Creditcard)...")
shap.summary_plot(shap_values_c, sample_c, show=False, max_display=15)
plt.title('SHAP Feature Importance — Credit Card Fraud (XGBoost)',
          fontsize=13, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig('data/processed/plot18_shap_summary_cc.png', dpi=150, bbox_inches='tight')
plt.close()
print("  → Saved plot18_shap_summary_cc.png")

print("Generating Plot 19: SHAP Bar Plot (Creditcard)...")
shap.summary_plot(shap_values_c, sample_c, plot_type='bar',
                  show=False, max_display=15)
plt.title('Mean |SHAP| Feature Importance — Credit Card Fraud',
          fontsize=13, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig('data/processed/plot19_shap_bar_cc.png', dpi=150, bbox_inches='tight')
plt.close()
print("  → Saved plot19_shap_bar_cc.png")

print("Generating Plot 20: Built-in Feature Importance (Creditcard)...")
importances_c = pd.Series(xgb_c.feature_importances_, index=X_cc.columns)
top10_c = importances_c.sort_values(ascending=False).head(10)

fig, ax = plt.subplots(figsize=(10, 6))
top10_c.sort_values().plot(kind='barh', ax=ax, color='#27ae60', alpha=0.8)
ax.set_title('XGBoost Built-in Feature Importance — Creditcard (Top 10)',
             fontsize=13, fontweight='bold')
ax.set_xlabel('Feature Importance Score')
plt.tight_layout()
plt.savefig('data/processed/plot20_builtin_importance_cc.png', dpi=150, bbox_inches='tight')
plt.close()
print("  → Saved plot20_builtin_importance_cc.png")
print("\nTop 10 features (built-in):")
print(top10_c.round(4).to_string())

preds_c = xgb_c.predict(X_test_c)
proba_c = xgb_c.predict_proba(X_test_c)[:, 1]

tp_idx_c = np.where((preds_c == 1) & (y_test_c.values == 1))[0]
fp_idx_c = np.where((preds_c == 1) & (y_test_c.values == 0))[0]
fn_idx_c = np.where((preds_c == 0) & (y_test_c.values == 1))[0]

for label, idx_arr, fname in [
    ('True Positive (Correctly Identified Fraud)', tp_idx_c, 'plot21_force_tp_cc.png'),
    ('False Positive (Legitimate Flagged as Fraud)', fp_idx_c, 'plot22_force_fp_cc.png'),
    ('False Negative (Missed Fraud)', fn_idx_c, 'plot23_force_fn_cc.png'),
]:
    if len(idx_arr) == 0:
        print(f"  No {label} found, skipping.")
        continue
    i = idx_arr[0]
    row = X_test_c.iloc[[i]]
    sv = explainer_c.shap_values(row)
    ev = explainer_c.expected_value

    fig, ax = plt.subplots(figsize=(14, 3))
    shap.waterfall_plot(
        shap.Explanation(
            values=sv[0],
            base_values=ev,
            data=row.values[0],
            feature_names=list(X_test_c.columns)
        ),
        show=False,
        max_display=10
    )
    plt.title(f'SHAP Force Plot — {label}\nPredicted prob: {proba_c[i]:.3f} | True label: {y_test_c.values[i]}',
              fontsize=11, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f'data/processed/{fname}', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  → Saved {fname}")

print("\n" + "="*60)
print("SHAP COMPLETE. Plots saved to data/processed/")
print("="*60)