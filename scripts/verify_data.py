"""
Data verification script for churn prediction project.

Checks dataset integrity, column presence, data quality issues.
Exits with code 0 if valid, 1 if invalid.
"""

import pandas as pd
import numpy as np
import sys
import os
from pathlib import Path


def check_file_exists(filepath):
    """Check if data file exists and is readable."""
    if not os.path.exists(filepath):
        print(f"[ERROR] Data file not found: {filepath}")
        return False
    
    if not os.path.isfile(filepath):
        print(f"[ERROR] Path is not a file: {filepath}")
        return False
    
    print(f"[INFO] Data file found: {filepath}")
    return True


def check_expected_columns(df):
    """Verify all expected columns are present."""
    expected_columns = [
        'RowNumber', 'CustomerId', 'Surname', 'CreditScore', 'Geography',
        'Gender', 'Age', 'Tenure', 'Balance', 'NumOfProducts',
        'HasCrCard', 'IsActiveMember', 'EstimatedSalary', 'Exited'
    ]
    
    missing_columns = [col for col in expected_columns if col not in df.columns]
    
    if missing_columns:
        print(f"[ERROR] Missing columns: {missing_columns}")
        return False
    
    print(f"[INFO] All expected columns present ({len(expected_columns)} columns)")
    return True


def check_row_count(df, min_rows=7000):
    """Verify dataset has sufficient rows."""
    row_count = len(df)
    
    if row_count < min_rows:
        print(f"[ERROR] Insufficient rows: {row_count} < {min_rows}")
        return False
    
    print(f"[INFO] Row count: {row_count} (minimum required: {min_rows})")
    return True


def check_missing_values(df, threshold=0.5):
    """Check for excessive missing values in any column."""
    missing_pct = df.isnull().sum() / len(df)
    high_missing = missing_pct[missing_pct > threshold]
    
    if len(high_missing) > 0:
        print(f"[WARNING] Columns with >{threshold*100}% missing values:")
        for col, pct in high_missing.items():
            print(f"  - {col}: {pct*100:.2f}%")
        return False
    
    total_missing = df.isnull().sum().sum()
    if total_missing > 0:
        print(f"[INFO] Total missing values: {total_missing}")
        print("[INFO] Missing value breakdown:")
        missing_cols = df.isnull().sum()
        missing_cols = missing_cols[missing_cols > 0]
        for col, count in missing_cols.items():
            print(f"  - {col}: {count} ({count/len(df)*100:.2f}%)")
    else:
        print("[INFO] No missing values detected")
    
    return True


def check_duplicates(df):
    """Check for duplicate rows."""
    duplicate_count = df.duplicated().sum()
    
    if duplicate_count > 0:
        print(f"[WARNING] Duplicate rows found: {duplicate_count}")
        return False
    
    print("[INFO] No duplicate rows detected")
    return True


def check_data_types(df):
    """Verify data types are appropriate."""
    issues = []
    
    # Check numeric columns
    numeric_columns = ['CreditScore', 'Age', 'Tenure', 'Balance', 'NumOfProducts', 
                      'HasCrCard', 'IsActiveMember', 'EstimatedSalary', 'Exited']
    for col in numeric_columns:
        if col in df.columns:
            try:
                pd.to_numeric(df[col], errors='raise')
            except (ValueError, TypeError):
                issues.append(f"{col} should be numeric but contains non-numeric values")
    
    if issues:
        print("[ERROR] Data type issues found:")
        for issue in issues:
            print(f"  - {issue}")
        return False
    
    print("[INFO] Data types validated")
    return True


def generate_report(df):
    """Generate comprehensive data quality report."""
    print("\n" + "="*60)
    print("DATA VERIFICATION REPORT")
    print("="*60)
    
    print(f"\n[INFO] Dataset Shape: {df.shape[0]} rows x {df.shape[1]} columns")
    print(f"[INFO] Memory Usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
    
    print("\n[INFO] Column Information:")
    print(df.info())
    
    print("\n[INFO] Basic Statistics:")
    print(df.describe())
    
    if 'Exited' in df.columns:
        print("\n[INFO] Target Variable Distribution (Exited):")
        churn_counts = df['Exited'].value_counts()
        churn_pct = df['Exited'].value_counts(normalize=True) * 100
        for value, count in churn_counts.items():
            label = "Churned" if value == 1 else "Retained"
            print(f"  - {label} ({value}): {count} ({churn_pct[value]:.2f}%)")
    
    print("\n" + "="*60)


def main():
    """Main verification function."""
    # Get project root directory
    script_dir = Path(__file__).parent
    project_root = script_dir.parent
    data_file = project_root / 'data' / 'Churn_Modelling.csv'
    
    print("[INFO] Starting data verification...")
    print(f"[INFO] Looking for data file: {data_file}")
    
    # Check file exists
    if not check_file_exists(data_file):
        sys.exit(1)
    
    # Load data
    try:
        df = pd.read_csv(data_file)
        print(f"[INFO] Data loaded successfully")
    except Exception as e:
        print(f"[ERROR] Failed to load data: {e}")
        sys.exit(1)
    
    # Run all checks
    checks = [
        ("Expected Columns", lambda: check_expected_columns(df)),
        ("Row Count", lambda: check_row_count(df)),
        ("Missing Values", lambda: check_missing_values(df)),
        ("Duplicates", lambda: check_duplicates(df)),
        ("Data Types", lambda: check_data_types(df)),
    ]
    
    all_passed = True
    for check_name, check_func in checks:
        print(f"\n[INFO] Running check: {check_name}")
        if not check_func():
            if check_name in ["Expected Columns", "Row Count", "Data Types"]:
                all_passed = False
            # Missing values and duplicates are warnings, not critical
    
    # Generate report
    generate_report(df)
    
    # Final status
    if all_passed:
        print("\n[SUCCESS] All critical checks passed. Dataset is valid.")
        sys.exit(0)
    else:
        print("\n[ERROR] Critical checks failed. Dataset validation unsuccessful.")
        sys.exit(1)


if __name__ == "__main__":
    main()

