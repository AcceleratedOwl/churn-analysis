"""
Data leakage detection script for churn prediction project.

Checks for features that could cause data leakage:
- Perfect correlations with target
- Suspicious feature names
- Zero variance features
- Constant features
- High-cardinality ID features
"""

import pandas as pd
import numpy as np
import sys
from pathlib import Path
from scipy.stats import chi2_contingency


def check_perfect_correlations(df, target_col='Exited', threshold=0.95):
    """Check for features with perfect or near-perfect correlation with target."""
    print("\n[INFO] Checking for perfect correlations with target...")
    
    if target_col not in df.columns:
        print(f"[ERROR] Target column '{target_col}' not found")
        return False
    
    # Encode target if needed
    if df[target_col].dtype == 'object':
        target_encoded = pd.get_dummies(df[target_col], drop_first=True).iloc[:, 0]
    else:
        target_encoded = df[target_col]
    
    issues = []
    
    # Check numeric features
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    numeric_cols = [col for col in numeric_cols if col != target_col]
    
    for col in numeric_cols:
        if df[col].nunique() > 1:  # Skip constant columns
            corr = abs(df[col].corr(target_encoded))
            if corr > threshold:
                issues.append((col, corr, 'numeric'))
    
    # Check categorical features using Cramér's V
    categorical_cols = df.select_dtypes(include=['object']).columns
    categorical_cols = [col for col in categorical_cols if col != target_col]
    
    for col in categorical_cols:
        if df[col].nunique() > 1:
            contingency = pd.crosstab(df[col], target_encoded)
            if contingency.size > 0:
                chi2, _, _, _ = chi2_contingency(contingency)
                n = contingency.sum().sum()
                cramers_v = np.sqrt(chi2 / (n * (min(contingency.shape) - 1)))
                if cramers_v > threshold:
                    issues.append((col, cramers_v, 'categorical'))
    
    if issues:
        print(f"[CRITICAL] Found {len(issues)} features with >{threshold*100}% correlation:")
        for col, corr, col_type in issues:
            print(f"  - {col} ({col_type}): {corr:.4f}")
        return False
    
    print("[INFO] No perfect correlations detected")
    return True


def check_suspicious_names(df, target_col='Exited'):
    """Check for features with suspicious names indicating leakage."""
    print("\n[INFO] Checking for suspicious feature names...")
    
    suspicious_keywords = ['churn', 'target', 'label', 'outcome', 'result']
    
    issues = []
    for col in df.columns:
        if col.lower() != target_col.lower():
            col_lower = col.lower()
            for keyword in suspicious_keywords:
                if keyword in col_lower:
                    issues.append(col)
                    break
    
    if issues:
        print(f"[CRITICAL] Found {len(issues)} features with suspicious names:")
        for col in issues:
            print(f"  - {col}")
        return False
    
    print("[INFO] No suspicious feature names detected")
    return True


def check_zero_variance(df):
    """Check for features with zero variance."""
    print("\n[INFO] Checking for zero variance features...")
    
    issues = []
    
    for col in df.columns:
        if df[col].nunique() <= 1:
            issues.append(col)
    
    if issues:
        print(f"[WARNING] Found {len(issues)} zero variance features:")
        for col in issues:
            print(f"  - {col} (unique values: {df[col].nunique()})")
        return False
    
    print("[INFO] No zero variance features detected")
    return True


def check_constant_features(df, threshold=0.99):
    """Check for near-constant features."""
    print("\n[INFO] Checking for near-constant features...")
    
    issues = []
    
    for col in df.columns:
        value_counts = df[col].value_counts(normalize=True)
        if len(value_counts) > 0:
            max_freq = value_counts.iloc[0]
            if max_freq > threshold:
                issues.append((col, max_freq))
    
    if issues:
        print(f"[WARNING] Found {len(issues)} near-constant features (>={threshold*100}% same value):")
        for col, freq in issues:
            print(f"  - {col}: {freq*100:.2f}%")
        return False
    
    print("[INFO] No near-constant features detected")
    return True


def check_high_cardinality_ids(df, threshold=0.9):
    """Check for high-cardinality ID features that might leak information."""
    print("\n[INFO] Checking for high-cardinality ID features...")
    
    issues = []
    
    for col in df.columns:
        if 'id' in col.lower() or 'customer' in col.lower():
            unique_ratio = df[col].nunique() / len(df)
            if unique_ratio > threshold:
                issues.append((col, unique_ratio))
    
    if issues:
        print(f"[WARNING] Found {len(issues)} high-cardinality ID features:")
        for col, ratio in issues:
            print(f"  - {col}: {ratio*100:.2f}% unique values")
        print("[INFO] These should be excluded from modeling")
        return False
    
    print("[INFO] No problematic ID features detected")
    return True


def main():
    """Main leakage detection function."""
    script_dir = Path(__file__).parent
    project_root = script_dir.parent
    data_file = project_root / 'data' / 'Churn_Modelling.csv'
    
    print("="*60)
    print("DATA LEAKAGE DETECTION")
    print("="*60)
    
    if not data_file.exists():
        print(f"[ERROR] Data file not found: {data_file}")
        print("[INFO] Please ensure data/Churn_Modelling.csv exists")
        sys.exit(1)
    
    # Load data
    try:
        df = pd.read_csv(data_file)
        print(f"\n[INFO] Data loaded: {df.shape[0]} rows x {df.shape[1]} columns")
    except Exception as e:
        print(f"[ERROR] Failed to load data: {e}")
        sys.exit(1)
    
    # Run all checks
    checks = [
        ("Perfect Correlations", lambda: check_perfect_correlations(df)),
        ("Suspicious Names", lambda: check_suspicious_names(df)),
        ("Zero Variance", lambda: check_zero_variance(df)),
        ("Constant Features", lambda: check_constant_features(df)),
        ("High-Cardinality IDs", lambda: check_high_cardinality_ids(df)),
    ]
    
    critical_issues = False
    
    for check_name, check_func in checks:
        result = check_func()
        if not result and check_name in ["Perfect Correlations", "Suspicious Names"]:
            critical_issues = True
    
    print("\n" + "="*60)
    if critical_issues:
        print("[CRITICAL] Data leakage detected! Fix issues before modeling.")
        sys.exit(1)
    else:
        print("[SUCCESS] No critical data leakage detected.")
        sys.exit(0)


if __name__ == "__main__":
    main()

