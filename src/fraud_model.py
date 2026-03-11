"""
Fraud Detection — Model Training
----------------------------------
Trains a RandomForestClassifier on preprocessed credit-card data,
evaluates it, and persists the model to disk via pickle.

Usage
-----
    python fraud_model.py [path/to/creditcard.csv]
"""

import pickle
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

# Local pipeline module (must be in the same directory or on PYTHONPATH)
from data_processing import run_pipeline


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
MODEL_OUTPUT_PATH = "fraud_model.pkl"

RF_PARAMS = {
    "n_estimators": 100,
    "max_depth": None,          # Grow full trees; pruned implicitly by min_samples_leaf
    "min_samples_leaf": 2,
    "max_features": "sqrt",     # Standard choice for classification
    "class_weight": "balanced", # Compensates for severe class imbalance (~0.17 % fraud)
    "random_state": 42,
    "n_jobs": -1,               # Use all available CPU cores
}


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def train_model(X_train: np.ndarray, y_train: np.ndarray) -> RandomForestClassifier:
    """Instantiate and fit a RandomForestClassifier."""
    print("\n[train_model] Fitting RandomForestClassifier …")
    print(f"  Hyperparameters: {RF_PARAMS}")

    clf = RandomForestClassifier(**RF_PARAMS)
    clf.fit(X_train, y_train)

    print(f"[train_model] Training complete — {clf.n_estimators} trees built.")
    return clf


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def evaluate_model(
    clf: RandomForestClassifier,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> dict:
    """
    Generate and print a full evaluation report.

    Returns a dict with scalar metric values.
    """
    y_pred = clf.predict(X_test)

    accuracy  = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall    = recall_score(y_test, y_pred, zero_division=0)
    f1        = f1_score(y_test, y_pred, zero_division=0)

    sep = "=" * 55

    print(f"\n{sep}")
    print("  Model Evaluation Report")
    print(sep)
    print(f"  {'Accuracy' :<12} {accuracy :.4f}  ({accuracy *100:.2f} %)")
    print(f"  {'Precision':<12} {precision:.4f}")
    print(f"  {'Recall'   :<12} {recall   :.4f}")
    print(f"  {'F1 Score' :<12} {f1       :.4f}")
    print(sep)

    print("\n  Confusion Matrix (rows = actual, cols = predicted):")
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    print(f"               Predicted 0   Predicted 1")
    print(f"  Actual 0     {tn:>10,}   {fp:>10,}   (legitimate)")
    print(f"  Actual 1     {fn:>10,}   {tp:>10,}   (fraud)")

    print("\n  Full Classification Report:")
    print(
        classification_report(
            y_test, y_pred,
            target_names=["Legitimate (0)", "Fraud (1)"],
            zero_division=0,
        )
    )

    # Feature importances (top 10)
    importances = clf.feature_importances_
    top_idx = np.argsort(importances)[::-1][:10]
    print("  Top-10 Feature Importances:")
    for rank, idx in enumerate(top_idx, 1):
        print(f"    {rank:>2}. Feature [{idx:>3}]  importance = {importances[idx]:.4f}")

    print(sep)

    return {
        "accuracy" : accuracy,
        "precision": precision,
        "recall"   : recall,
        "f1"       : f1,
    }


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------
def save_model(clf: RandomForestClassifier, output_path: str = MODEL_OUTPUT_PATH) -> None:
    """Serialize the trained model to disk using pickle."""
    path = Path(output_path)
    with path.open("wb") as fh:
        pickle.dump(clf, fh, protocol=pickle.HIGHEST_PROTOCOL)
    size_kb = path.stat().st_size / 1024
    print(f"[save_model] Model saved → '{path.resolve()}' ({size_kb:.1f} KB)")


def load_model(model_path: str = MODEL_OUTPUT_PATH) -> RandomForestClassifier:
    """Deserialize a previously saved model from disk."""
    with open(model_path, "rb") as fh:
        clf = pickle.load(fh)
    print(f"[load_model] Model loaded from '{model_path}'")
    return clf


# ---------------------------------------------------------------------------
# Pipeline orchestrator
# ---------------------------------------------------------------------------
def run(csv_path: str = "creditcard.csv") -> dict:
    """
    End-to-end pipeline:
      1. Load & preprocess data  (via data_processing.run_pipeline)
      2. Train RandomForestClassifier
      3. Evaluate on held-out test set
      4. Save model to disk

    Returns
    -------
    metrics : dict  — accuracy, precision, recall, f1
    """
    print("=" * 55)
    print("  Fraud Detection — Training Pipeline")
    print("=" * 55)

    # Step 1 — Data
    X_train, X_test, y_train, y_test = run_pipeline(filepath=csv_path)

    # Step 2 — Train
    clf = train_model(X_train, y_train)

    # Step 3 — Evaluate
    metrics = evaluate_model(clf, X_test, y_test)

    # Step 4 — Save
    save_model(clf)

    return metrics


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    csv_path = sys.argv[1] if len(sys.argv) > 1 else "data/creditcard.csv"
    run(csv_path=csv_path)