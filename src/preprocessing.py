"""
Module: preprocessing.py
Purpose: Reusable preprocessing functions for both fraud datasets.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer


def load_fraud_data(path="data/raw/Fraud_Data.csv"):
    """Load and do initial type fixing on Fraud_Data."""
    df = pd.read_csv(path)
    df['signup_time'] = pd.to_datetime(df['signup_time'])
    df['purchase_time'] = pd.to_datetime(df['purchase_time'])
    print(f"Fraud_Data loaded: {df.shape}")
    return df


def load_ip_data(path="data/raw/IpAddress_to_Country.csv"):
    """Load IP to country mapping."""
    df = pd.read_csv(path)
    print(f"IP data loaded: {df.shape}")
    return df


def load_creditcard_data(path="data/raw/creditcard.csv"):
    """Load credit card dataset."""
    df = pd.read_csv(path)
    print(f"Creditcard loaded: {df.shape}")
    return df


def ip_to_int(ip_val):
    """Convert IP to integer — handles both float and string formats."""
    try:
        if pd.isna(ip_val):
            return np.nan
        # Already a number (float format in this dataset)
        if isinstance(ip_val, (int, float)):
            return int(ip_val)
        # Dotted string format
        parts = str(ip_val).split('.')
        if len(parts) == 4:
            return int(parts[0]) * 16777216 + int(parts[1]) * 65536 + \
                   int(parts[2]) * 256 + int(parts[3])
        return int(float(ip_val))
    except Exception:
        return np.nan


def merge_ip_country(fraud_df, ip_df):
    """Merge fraud data with IP country lookup using range-based join."""
    fraud_df = fraud_df.copy()
    ip_df = ip_df.copy()

    # IP addresses in this dataset are already stored as floats (integers)
    fraud_df['ip_int'] = fraud_df['ip_address'].apply(
        lambda x: float(int(x)) if pd.notna(x) else np.nan
    )

    # Ensure matching dtypes
    ip_df['lower_bound_ip_address'] = ip_df['lower_bound_ip_address'].astype(float)
    ip_df['upper_bound_ip_address'] = ip_df['upper_bound_ip_address'].astype(float)
    ip_df = ip_df.sort_values('lower_bound_ip_address').reset_index(drop=True)

    # Split valid/null ip rows
    fraud_valid = fraud_df[fraud_df['ip_int'].notna()].copy()
    fraud_null = fraud_df[fraud_df['ip_int'].isna()].copy()
    fraud_null['country'] = 'Unknown'

    fraud_valid = fraud_valid.sort_values('ip_int').reset_index(drop=True)

    merged = pd.merge_asof(
        fraud_valid,
        ip_df[['lower_bound_ip_address', 'upper_bound_ip_address', 'country']],
        left_on='ip_int',
        right_on='lower_bound_ip_address',
        direction='backward'
    )

    merged['country'] = merged.apply(
        lambda r: r['country']
        if pd.notna(r.get('lower_bound_ip_address')) and
           r['ip_int'] <= r['upper_bound_ip_address']
        else 'Unknown',
        axis=1
    )

    result = pd.concat([merged, fraud_null], ignore_index=True)
    print(f"After IP merge: {result.shape}")
    print(f"Country coverage: {(result['country'] != 'Unknown').mean()*100:.1f}%")
    return result


def engineer_fraud_features(df):
    """Engineer time, velocity, and behavioral features for Fraud_Data."""
    df = df.copy()

    # Time features
    df['hour_of_day'] = df['purchase_time'].dt.hour
    df['day_of_week'] = df['purchase_time'].dt.dayofweek
    df['purchase_month'] = df['purchase_time'].dt.month

    # Time since signup (in hours)
    df['time_since_signup'] = (
        df['purchase_time'] - df['signup_time']
    ).dt.total_seconds() / 3600

    # Transaction velocity per user
    df = df.sort_values(['user_id', 'purchase_time'])
    df['user_txn_count'] = df.groupby('user_id')['user_id'].transform('count')
    df['user_total_spend'] = df.groupby('user_id')['purchase_value'].transform('sum')
    df['user_avg_spend'] = df.groupby('user_id')['purchase_value'].transform('mean')

    # Transaction velocity per device
    df['device_txn_count'] = df.groupby('device_id')['device_id'].transform('count')

    print(f"Features engineered. Shape: {df.shape}")
    return df


def encode_fraud_features(df):
    """One-hot encode categorical features for Fraud_Data."""
    df = df.copy()

    cat_cols = ['source', 'browser', 'sex', 'country']
    df = pd.get_dummies(df, columns=cat_cols, drop_first=True, dtype=int)

    # Drop columns not needed for modeling
    drop_cols = ['user_id', 'device_id', 'ip_address',
                 'signup_time', 'purchase_time', 'ip_int',
                 'lower_bound_ip_address', 'upper_bound_ip_address']
    df.drop(columns=[c for c in drop_cols if c in df.columns], inplace=True)

    print(f"After encoding: {df.shape}")
    return df


def encode_creditcard_features(df):
    """Prepare credit card data — already PCA transformed, just scale Amount."""
    df = df.copy()
    scaler = StandardScaler()
    df['Amount_scaled'] = scaler.fit_transform(df[['Amount']])
    df['Time_scaled'] = scaler.fit_transform(df[['Time']])
    df.drop(columns=['Amount', 'Time'], inplace=True)
    return df