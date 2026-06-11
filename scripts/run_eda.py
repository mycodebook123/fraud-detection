"""
Script: run_eda.py
Purpose: Full EDA for both fraud datasets with visualizations.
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
from src.preprocessing import (load_fraud_data, load_ip_data,
                                load_creditcard_data, merge_ip_country,
                                engineer_fraud_features)

sns.set_theme(style='whitegrid', palette='muted')
import os
os.makedirs('data/processed', exist_ok=True)

print("="*60)
print("FRAUD DETECTION - EDA PIPELINE")
print("="*60)

# ── Load data ──────────────────────────────────────────────────
fraud = load_fraud_data()
ip    = load_ip_data()
cc    = load_creditcard_data()

# ── Basic info ─────────────────────────────────────────────────
print("\n── Fraud_Data Overview ──")
print(fraud.dtypes)
print(fraud.describe().round(2))

print("\n── Class imbalance (Fraud_Data) ──")
fraud_counts = fraud['class'].value_counts()
print(fraud_counts)
print(f"Fraud rate: {fraud['class'].mean()*100:.2f}%")

print("\n── Class imbalance (creditcard) ──")
cc_counts = cc['Class'].value_counts()
print(cc_counts)
print(f"Fraud rate: {cc['Class'].mean()*100:.4f}%")

print("\n── Missing values (Fraud_Data) ──")
print(fraud.isnull().sum())

print("\n── Missing values (creditcard) ──")
print(cc.isnull().sum().sum(), "total missing values")

# ── Merge IP country ───────────────────────────────────────────
print("\nMerging IP geolocation...")
fraud_geo = merge_ip_country(fraud, ip)

print("\nTop 15 countries by fraud count:")
country_fraud = fraud_geo[fraud_geo['class']==1]['country'].value_counts().head(15)
print(country_fraud)

# ── Engineer features ──────────────────────────────────────────
fraud_feat = engineer_fraud_features(fraud_geo)

# ── Plot 1: Class imbalance both datasets ──────────────────────
print("\nGenerating Plot 1: Class Imbalance...")
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle('Class Imbalance in Both Datasets', fontsize=14, fontweight='bold')

axes[0].bar(['Legitimate (0)', 'Fraud (1)'],
            fraud['class'].value_counts().sort_index(),
            color=['#2ecc71', '#e74c3c'], alpha=0.8)
axes[0].set_title(f'Fraud_Data\nFraud rate: {fraud["class"].mean()*100:.2f}%')
axes[0].set_ylabel('Count')
for i, v in enumerate(fraud['class'].value_counts().sort_index()):
    axes[0].text(i, v + 500, f'{v:,}', ha='center', fontsize=10)

axes[1].bar(['Legitimate (0)', 'Fraud (1)'],
            cc['Class'].value_counts().sort_index(),
            color=['#2ecc71', '#e74c3c'], alpha=0.8)
axes[1].set_title(f'creditcard.csv\nFraud rate: {cc["Class"].mean()*100:.4f}%')
axes[1].set_ylabel('Count')
for i, v in enumerate(cc['Class'].value_counts().sort_index()):
    axes[1].text(i, v + 500, f'{v:,}', ha='center', fontsize=10)

plt.tight_layout()
plt.savefig('data/processed/plot1_class_imbalance.png', dpi=150, bbox_inches='tight')
plt.close()
print("  → Saved plot1_class_imbalance.png")

# ── Plot 2: Purchase value distribution ───────────────────────
print("Generating Plot 2: Purchase Value Distribution...")
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('Transaction Amount Distributions', fontsize=14, fontweight='bold')

fraud[fraud['class']==0]['purchase_value'].hist(
    bins=50, ax=axes[0], color='#2ecc71', alpha=0.7, label='Legitimate')
fraud[fraud['class']==1]['purchase_value'].hist(
    bins=50, ax=axes[0], color='#e74c3c', alpha=0.7, label='Fraud')
axes[0].set_title('Fraud_Data: Purchase Value')
axes[0].set_xlabel('Purchase Value ($)')
axes[0].legend()

cc[cc['Class']==0]['Amount'].hist(
    bins=50, ax=axes[1], color='#2ecc71', alpha=0.7, label='Legitimate')
cc[cc['Class']==1]['Amount'].hist(
    bins=50, ax=axes[1], color='#e74c3c', alpha=0.7, label='Fraud')
axes[1].set_title('creditcard: Transaction Amount')
axes[1].set_xlabel('Amount ($)')
axes[1].legend()

plt.tight_layout()
plt.savefig('data/processed/plot2_amount_distribution.png', dpi=150, bbox_inches='tight')
plt.close()
print("  → Saved plot2_amount_distribution.png")

# ── Plot 3: Fraud by hour of day ───────────────────────────────
print("Generating Plot 3: Fraud by Hour...")
fraud_feat['hour_of_day'] = fraud_feat['purchase_time'].dt.hour \
    if 'purchase_time' in fraud_feat.columns else fraud_feat['hour_of_day']

hourly = fraud_feat.groupby('hour_of_day')['class'].agg(['sum', 'count'])
hourly['fraud_rate'] = hourly['sum'] / hourly['count'] * 100

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('Temporal Fraud Patterns', fontsize=14, fontweight='bold')

axes[0].bar(hourly.index, hourly['fraud_rate'], color='#e74c3c', alpha=0.8)
axes[0].set_title('Fraud Rate by Hour of Day')
axes[0].set_xlabel('Hour of Day (0-23)')
axes[0].set_ylabel('Fraud Rate (%)')

dow = fraud_feat.groupby('day_of_week')['class'].agg(['sum','count'])
dow['fraud_rate'] = dow['sum'] / dow['count'] * 100
days = ['Mon','Tue','Wed','Thu','Fri','Sat','Sun']
axes[1].bar(range(7), dow['fraud_rate'], color='#e67e22', alpha=0.8)
axes[1].set_xticks(range(7))
axes[1].set_xticklabels(days)
axes[1].set_title('Fraud Rate by Day of Week')
axes[1].set_ylabel('Fraud Rate (%)')

plt.tight_layout()
plt.savefig('data/processed/plot3_temporal_patterns.png', dpi=150, bbox_inches='tight')
plt.close()
print("  → Saved plot3_temporal_patterns.png")

# ── Plot 4: Time since signup vs fraud ────────────────────────
print("Generating Plot 4: Time Since Signup...")
fig, ax = plt.subplots(figsize=(10, 5))
fraud_feat[fraud_feat['class']==0]['time_since_signup'].clip(0, 500).hist(
    bins=50, ax=ax, color='#2ecc71', alpha=0.7, label='Legitimate', density=True)
fraud_feat[fraud_feat['class']==1]['time_since_signup'].clip(0, 500).hist(
    bins=50, ax=ax, color='#e74c3c', alpha=0.7, label='Fraud', density=True)
ax.set_title('Time Since Signup Distribution\n(clipped at 500 hours)',
             fontsize=13, fontweight='bold')
ax.set_xlabel('Hours Since Signup')
ax.set_ylabel('Density')
ax.legend()
plt.tight_layout()
plt.savefig('data/processed/plot4_time_since_signup.png', dpi=150, bbox_inches='tight')
plt.close()
print("  → Saved plot4_time_since_signup.png")

# ── Plot 5: Top countries by fraud ────────────────────────────
print("Generating Plot 5: Fraud by Country...")
top_countries = fraud_geo.groupby('country')['class'].agg(['sum','count'])
top_countries['fraud_rate'] = top_countries['sum'] / top_countries['count'] * 100
top_countries = top_countries[top_countries['count'] >= 100].sort_values(
    'fraud_rate', ascending=False).head(15)

fig, ax = plt.subplots(figsize=(12, 6))
top_countries['fraud_rate'].plot(kind='bar', ax=ax, color='#9b59b6', alpha=0.8)
ax.set_title('Top 15 Countries by Fraud Rate (min 100 transactions)',
             fontsize=13, fontweight='bold')
ax.set_xlabel('Country')
ax.set_ylabel('Fraud Rate (%)')
ax.tick_params(axis='x', rotation=45)
plt.tight_layout()
plt.savefig('data/processed/plot5_fraud_by_country.png', dpi=150, bbox_inches='tight')
plt.close()
print("  → Saved plot5_fraud_by_country.png")

# ── Plot 6: Correlation heatmap creditcard ────────────────────
print("Generating Plot 6: Creditcard Correlation...")
sample_cc = cc.sample(5000, random_state=42)
corr_cols = ['V1','V2','V3','V4','V5','V6','V7','V8','V9','V10',
             'Amount','Class']
corr = sample_cc[corr_cols].corr()

fig, ax = plt.subplots(figsize=(10, 8))
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='RdBu_r',
            center=0, ax=ax, linewidths=0.5, annot_kws={'size': 7})
ax.set_title('Creditcard Feature Correlations (V1-V10, Amount, Class)',
             fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig('data/processed/plot6_creditcard_correlation.png', dpi=150, bbox_inches='tight')
plt.close()
print("  → Saved plot6_creditcard_correlation.png")

# ── Plot 7: Device transaction count vs fraud ─────────────────
print("Generating Plot 7: Transaction Velocity...")
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('Transaction Velocity Features', fontsize=14, fontweight='bold')

fraud_feat[fraud_feat['class']==0]['device_txn_count'].clip(0,20).hist(
    bins=20, ax=axes[0], color='#2ecc71', alpha=0.7, label='Legitimate', density=True)
fraud_feat[fraud_feat['class']==1]['device_txn_count'].clip(0,20).hist(
    bins=20, ax=axes[0], color='#e74c3c', alpha=0.7, label='Fraud', density=True)
axes[0].set_title('Device Transaction Count')
axes[0].set_xlabel('Transactions per Device')
axes[0].legend()

fraud_feat[fraud_feat['class']==0]['user_txn_count'].clip(0,20).hist(
    bins=20, ax=axes[1], color='#2ecc71', alpha=0.7, label='Legitimate', density=True)
fraud_feat[fraud_feat['class']==1]['user_txn_count'].clip(0,20).hist(
    bins=20, ax=axes[1], color='#e74c3c', alpha=0.7, label='Fraud', density=True)
axes[1].set_title('User Transaction Count')
axes[1].set_xlabel('Transactions per User')
axes[1].legend()

plt.tight_layout()
plt.savefig('data/processed/plot7_transaction_velocity.png', dpi=150, bbox_inches='tight')
plt.close()
print("  → Saved plot7_transaction_velocity.png")

# ── Save processed datasets ────────────────────────────────────
print("\nSaving processed datasets...")
fraud_feat.to_csv('data/processed/fraud_featured.csv', index=False)
cc.to_csv('data/processed/creditcard_processed.csv', index=False)
fraud_geo.to_csv('data/processed/fraud_with_country.csv', index=False)

print("\n" + "="*60)
print("EDA COMPLETE. 7 plots saved to data/processed/")
print("="*60)

# ── Summary stats ──────────────────────────────────────────────
print("\nKEY FINDINGS:")
print(f"1. Fraud_Data fraud rate: {fraud['class'].mean()*100:.2f}%")
print(f"2. Creditcard fraud rate: {cc['Class'].mean()*100:.4f}%")
print(f"3. Time since signup - fraud median: "
      f"{fraud_feat[fraud_feat['class']==1]['time_since_signup'].median():.1f} hrs")
print(f"4. Time since signup - legit median: "
      f"{fraud_feat[fraud_feat['class']==0]['time_since_signup'].median():.1f} hrs")
print(f"5. Top fraud country: {country_fraud.index[0]} "
      f"({country_fraud.iloc[0]} fraud cases)")