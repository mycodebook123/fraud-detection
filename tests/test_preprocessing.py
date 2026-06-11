"""
Unit tests for preprocessing module.
"""
import sys
sys.path.insert(0, '.')
import pytest
import pandas as pd
import numpy as np
from src.preprocessing import (
    ip_to_int, merge_ip_country, engineer_fraud_features,
    encode_fraud_features, encode_creditcard_features
)


def make_fraud_df():
    return pd.DataFrame({
        'user_id': [1, 2, 3],
        'signup_time': pd.to_datetime(['2023-01-01', '2023-01-02', '2023-01-03']),
        'purchase_time': pd.to_datetime(['2023-01-05', '2023-01-03', '2023-01-10']),
        'purchase_value': [100, 200, 150],
        'device_id': ['D1', 'D2', 'D1'],
        'source': ['SEO', 'Ads', 'SEO'],
        'browser': ['Chrome', 'Firefox', 'Chrome'],
        'sex': ['M', 'F', 'M'],
        'age': [25, 30, 22],
        'ip_address': [3627733.0, 1234567.0, 9999999.0],
        'class': [0, 1, 0]
    })


def make_ip_df():
    return pd.DataFrame({
        'lower_bound_ip_address': [1000000.0, 3000000.0, 9000000.0],
        'upper_bound_ip_address': [2000000.0, 4000000.0, 10000000.0],
        'country': ['Canada', 'United States', 'Japan']
    })


def make_cc_df():
    data = {f'V{i}': np.random.randn(10) for i in range(1, 29)}
    data['Time'] = np.arange(10, dtype=float)
    data['Amount'] = np.random.uniform(1, 500, 10)
    data['Class'] = [0]*9 + [1]
    return pd.DataFrame(data)


# ── ip_to_int ──────────────────────────────────────────────────
def test_ip_to_int_float():
    assert ip_to_int(3627733.0) == 3627733

def test_ip_to_int_nan():
    assert np.isnan(ip_to_int(np.nan))

def test_ip_to_int_string():
    result = ip_to_int('192.168.1.1')
    assert isinstance(result, (int, float))
    assert result > 0


# ── merge_ip_country ───────────────────────────────────────────
def test_merge_ip_country_shape():
    fraud_df = make_fraud_df()
    ip_df = make_ip_df()
    result = merge_ip_country(fraud_df, ip_df)
    assert result.shape[0] == 3
    assert 'country' in result.columns

def test_merge_ip_country_known():
    fraud_df = make_fraud_df()
    ip_df = make_ip_df()
    result = merge_ip_country(fraud_df, ip_df)
    assert result[result['ip_address'] == 3627733.0]['country'].values[0] == 'United States'


# ── engineer_fraud_features ────────────────────────────────────
def test_engineer_features_columns():
    fraud_df = make_fraud_df()
    ip_df = make_ip_df()
    merged = merge_ip_country(fraud_df, ip_df)
    result = engineer_fraud_features(merged)
    for col in ['hour_of_day', 'day_of_week', 'time_since_signup',
                'user_txn_count', 'device_txn_count']:
        assert col in result.columns, f"Missing column: {col}"

def test_time_since_signup_positive():
    fraud_df = make_fraud_df()
    ip_df = make_ip_df()
    merged = merge_ip_country(fraud_df, ip_df)
    result = engineer_fraud_features(merged)
    assert (result['time_since_signup'] >= 0).all()

def test_device_txn_count():
    fraud_df = make_fraud_df()
    ip_df = make_ip_df()
    merged = merge_ip_country(fraud_df, ip_df)
    result = engineer_fraud_features(merged)
    # D1 appears twice
    d1_counts = result[result['device_id'] == 'D1']['device_txn_count'].values
    assert all(c == 2 for c in d1_counts)


# ── encode_fraud_features ──────────────────────────────────────
def test_encode_fraud_no_object_cols():
    fraud_df = make_fraud_df()
    ip_df = make_ip_df()
    merged = merge_ip_country(fraud_df, ip_df)
    featured = engineer_fraud_features(merged)
    encoded = encode_fraud_features(featured)
    obj_cols = encoded.select_dtypes(include='object').columns.tolist()
    assert len(obj_cols) == 0, f"Object columns remain: {obj_cols}"

def test_encode_fraud_has_target():
    fraud_df = make_fraud_df()
    ip_df = make_ip_df()
    merged = merge_ip_country(fraud_df, ip_df)
    featured = engineer_fraud_features(merged)
    encoded = encode_fraud_features(featured)
    assert 'class' in encoded.columns


# ── encode_creditcard_features ─────────────────────────────────
def test_encode_cc_drops_original():
    cc_df = make_cc_df()
    result = encode_creditcard_features(cc_df)
    assert 'Amount' not in result.columns
    assert 'Time' not in result.columns

def test_encode_cc_adds_scaled():
    cc_df = make_cc_df()
    result = encode_creditcard_features(cc_df)
    assert 'Amount_scaled' in result.columns
    assert 'Time_scaled' in result.columns

def test_encode_cc_preserves_class():
    cc_df = make_cc_df()
    result = encode_creditcard_features(cc_df)
    assert 'Class' in result.columns