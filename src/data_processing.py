"""
Fraud Detection Data Pipeline
------------------------------
Loads and preprocesses the creditcard.csv dataset for fraud detection modeling.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from pathlib import Path




def load_data(filepath: str = "data/creditcard.csv") -> pd.DataFrame:
    """Load the credit card dataset from a CSV file."""

    # Resolve absolute path relative to project root
    base_dir = Path(__file__).resolve().parent.parent
    full_path = base_dir / filepath

    print(f"[load_data] Loading dataset from: {full_path}")

    df = pd.read_csv(full_path)

    print(f"[load_data] Loaded dataset: {df.shape[0]} rows, {df.shape[1]} columns")
    return df

def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Handle missing values in the dataset.

    Strategy:
      - Numeric columns  → fill with column median (robust to class imbalance)
      - Categorical cols → fill with column mode
      - Drop rows where the target column 'Class' is missing
    """
    # Drop rows with missing target
    if "Class" in df.columns:
        before = len(df)
        df = df.dropna(subset=["Class"])
        dropped = before - len(df)
        if dropped:
            print(f"[handle_missing_values] Dropped {dropped} rows with missing 'Class'")

    missing_before = df.isnull().sum().sum()

    if missing_before == 0:
        print("[handle_missing_values] No missing values detected — skipping imputation")
        return df

    for col in df.columns:
        if df[col].isnull().any():
            if pd.api.types.is_numeric_dtype(df[col]):
                fill_val = df[col].median()
                df[col] = df[col].fillna(fill_val)
                print(f"  • '{col}': filled {df[col].isnull().sum()} NaNs with median ({fill_val:.4f})")
            else:
                fill_val = df[col].mode()[0]
                df[col] = df[col].fillna(fill_val)
                print(f"  • '{col}': filled NaNs with mode ('{fill_val}')")

    print(f"[handle_missing_values] Resolved {missing_before} missing value(s)")
    return df


def normalize_amount(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize the 'Amount' column using StandardScaler and drop the original.

    The raw 'Time' column is also dropped as it is not predictive after
    standard PCA-based anonymization of the other features.
    """
    scaler = StandardScaler()
    df["Amount_Scaled"] = scaler.fit_transform(df[["Amount"]])

    drop_cols = [c for c in ["Amount", "Time"] if c in df.columns]
    df = df.drop(columns=drop_cols)
    print(f"[normalize_amount] 'Amount' normalized → 'Amount_Scaled'; dropped: {drop_cols}")
    return df


def split_dataset(
    df: pd.DataFrame,
    target_col: str = "Class",
    test_size: float = 0.2,
    random_state: int = 42,
    stratify: bool = True,
):
    """
    Split the dataset into train and test sets.

    Parameters
    ----------
    df           : Preprocessed DataFrame.
    target_col   : Name of the target/label column (default: 'Class').
    test_size    : Fraction of data reserved for testing (default: 0.2).
    random_state : Reproducibility seed (default: 42).
    stratify     : Whether to stratify by target to preserve class ratio (default: True).

    Returns
    -------
    X_train, X_test, y_train, y_test : numpy arrays
    """
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in DataFrame.")

    X = df.drop(columns=[target_col]).values
    y = df[target_col].values

    stratify_arr = y if stratify else None

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_arr,
    )

    print(
        f"[split_dataset] Train: {X_train.shape[0]} samples | "
        f"Test: {X_test.shape[0]} samples | "
        f"Features: {X_train.shape[1]}"
    )
    fraud_train = y_train.sum()
    fraud_test  = y_test.sum()
    print(
        f"[split_dataset] Fraud ratio — Train: {fraud_train}/{len(y_train)} "
        f"({100*fraud_train/len(y_train):.3f}%) | "
        f"Test: {fraud_test}/{len(y_test)} ({100*fraud_test/len(y_test):.3f}%)"
    )

    return X_train, X_test, y_train, y_test


def run_pipeline(
    filepath: str = "creditcard.csv",
    test_size: float = 0.2,
    random_state: int = 42,
):
    """
    Execute the full preprocessing pipeline.

    Steps
    -----
    1. Load CSV
    2. Handle missing values
    3. Normalize 'Amount' column
    4. Split into train / test sets

    Returns
    -------
    X_train, X_test, y_train, y_test : numpy arrays ready for model training
    """
    print("=" * 55)
    print("  Fraud Detection — Data Pipeline")
    print("=" * 55)

    df = load_data(filepath)
    df = handle_missing_values(df)
    df = normalize_amount(df)
    X_train, X_test, y_train, y_test = split_dataset(
        df, test_size=test_size, random_state=random_state
    )

    print("=" * 55)
    print("  Pipeline complete.")
    print("=" * 55)

    return X_train, X_test, y_train, y_test


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys

    filepath = sys.argv[1] if len(sys.argv) > 1 else "data/creditcard.csv"
    X_train, X_test, y_train, y_test = run_pipeline(filepath=filepath)

    print(f"\nReturned shapes:")
    print(f"  X_train : {X_train.shape}")
    print(f"  X_test  : {X_test.shape}")
    print(f"  y_train : {y_train.shape}")
    print(f"  y_test  : {y_test.shape}")