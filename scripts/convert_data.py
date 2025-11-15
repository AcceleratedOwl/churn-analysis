"""
Convert Churn_Modelling.xls to CSV format.
"""
import pandas as pd
import sys
from pathlib import Path

def convert_xls_to_csv():
    """Convert XLS file to CSV."""
    script_dir = Path(__file__).parent
    project_root = script_dir.parent
    xls_file = project_root / 'data' / 'Churn_Modelling.xls'
    csv_file = project_root / 'data' / 'Churn_Modelling.csv'
    
    print(f"[INFO] Reading Excel file: {xls_file}")
    
    try:
        # Try different engines and methods
        df = None
        engines = ['openpyxl', 'xlrd', 'calamine']
        
        for engine in engines:
            try:
                print(f"[INFO] Trying engine: {engine}")
                df = pd.read_excel(xls_file, engine=engine)
                print(f"[SUCCESS] Loaded with {engine} engine")
                break
            except Exception as e:
                print(f"[INFO] {engine} failed: {str(e)[:50]}")
                continue
        
        # If all engines fail, try reading as CSV (in case file is misnamed)
        if df is None:
            try:
                print("[INFO] Attempting to read as CSV...")
                df = pd.read_csv(xls_file)
                print("[SUCCESS] Loaded as CSV")
            except:
                raise Exception("Could not read file with any method")
        
        print(f"[INFO] Loaded data: {df.shape[0]} rows x {df.shape[1]} columns")
        print(f"[INFO] Columns: {list(df.columns)[:5]}...")
        
        # Save as CSV
        df.to_csv(csv_file, index=False)
        print(f"[SUCCESS] Converted to CSV: {csv_file}")
        print(f"[INFO] File size: {csv_file.stat().st_size / 1024:.2f} KB")
        
        return True
    except Exception as e:
        print(f"[ERROR] Conversion failed: {e}")
        return False

if __name__ == "__main__":
    success = convert_xls_to_csv()
    sys.exit(0 if success else 1)

