"""
Fraud Risk Scoring
-------------------
Loads a trained RandomForestClassifier and scores incoming transaction(s),
returning fraud probability, a 0-100 risk score, and a Low / Medium / High label.

Usage
-----
    python risk_scoring.py                        # runs built-in demo
    python risk_scoring.py path/to/model.pkl      # custom model path
"""

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
DEFAULT_MODEL_PATH = "fraud_model.pkl"

# Risk-tier thresholds (score out of 100)
THRESHOLDS = {
    "LOW":    (0,  40),   # 0  – 39  → Low
    "MEDIUM": (40, 70),   # 40 – 69  → Medium
    "HIGH":   (70, 100),  # 70 – 100 → High
}

LABEL_META = {
    "LOW":    {"emoji": "🟢", "advice": "Transaction appears legitimate. No action required."},
    "MEDIUM": {"emoji": "🟡", "advice": "Elevated risk. Consider step-up authentication."},
    "HIGH":   {"emoji": "🔴", "advice": "High fraud probability. Block or escalate immediately."},
}


# ---------------------------------------------------------------------------
# Model I/O
# ---------------------------------------------------------------------------
def load_model(model_path: str = DEFAULT_MODEL_PATH):
    """Load a pickled sklearn model from disk."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Model file not found: '{path.resolve()}'. "
            "Run fraud_model.py first to train and save the model."
        )
    with path.open("rb") as fh:
        model = pickle.load(fh)
    print(f"[load_model] Model loaded from '{path.resolve()}'")
    return model


# ---------------------------------------------------------------------------
# Core scoring helpers
# ---------------------------------------------------------------------------
def probability_to_score(probability: float) -> int:
    """
    Map a fraud probability in [0, 1] to an integer risk score in [0, 100].

    A mild sigmoid-like curve is applied so that mid-range probabilities
    spread out more meaningfully on the 0-100 scale.

        score = round(probability * 100)

    For a linear mapping (simplest and most transparent), we keep it linear.
    Override this function to apply a custom curve if desired.
    """
    return int(round(float(np.clip(probability, 0.0, 1.0)) * 100))


def score_to_label(score: int) -> str:
    """Convert a 0-100 risk score to a LOW / MEDIUM / HIGH label."""
    for label, (lo, hi) in THRESHOLDS.items():
        if lo <= score < hi:
            return label
    return "HIGH"   # score == 100 edge-case


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def score_transaction(model, transaction: np.ndarray) -> dict:
    """
    Score a single transaction.

    Parameters
    ----------
    model       : Trained sklearn classifier with predict_proba support.
    transaction : 1-D numpy array of feature values (must match training shape).

    Returns
    -------
    dict with keys:
        fraud_probability  float   Raw model probability of fraud (0–1)
        risk_score         int     Scaled score (0–100)
        risk_label         str     'LOW' | 'MEDIUM' | 'HIGH'
        emoji              str     Traffic-light emoji
        advice             str     Human-readable recommendation
    """
    features = np.array(transaction, dtype=float).reshape(1, -1)
    fraud_prob = float(model.predict_proba(features)[0][1])
    risk_score = probability_to_score(fraud_prob)
    risk_label = score_to_label(risk_score)

    return {
        "fraud_probability": round(fraud_prob, 6),
        "risk_score":        risk_score,
        "risk_label":        risk_label,
        "emoji":             LABEL_META[risk_label]["emoji"],
        "advice":            LABEL_META[risk_label]["advice"],
    }


def score_batch(model, transactions: np.ndarray) -> pd.DataFrame:
    """
    Score multiple transactions at once.

    Parameters
    ----------
    model        : Trained sklearn classifier.
    transactions : 2-D numpy array, shape (n_samples, n_features).

    Returns
    -------
    pd.DataFrame with columns:
        transaction_id, fraud_probability, risk_score, risk_label, emoji, advice
    """
    X = np.array(transactions, dtype=float)
    if X.ndim == 1:
        X = X.reshape(1, -1)

    fraud_probs = model.predict_proba(X)[:, 1]
    records = []
    for i, prob in enumerate(fraud_probs):
        risk_score = probability_to_score(prob)
        risk_label = score_to_label(risk_score)
        records.append({
            "transaction_id":   i,
            "fraud_probability": round(float(prob), 6),
            "risk_score":        risk_score,
            "risk_label":        risk_label,
            "emoji":             LABEL_META[risk_label]["emoji"],
            "advice":            LABEL_META[risk_label]["advice"],
        })

    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Pretty printer
# ---------------------------------------------------------------------------
def print_result(result: dict, transaction_id: int = None) -> None:
    """Print a single scoring result in a human-friendly format."""
    sep = "─" * 50
    header = f"Transaction #{transaction_id}" if transaction_id is not None else "Transaction"
    label  = result["risk_label"]

    print(f"\n{sep}")
    print(f"  {result['emoji']}  {header}")
    print(sep)
    print(f"  {'Fraud Probability':<22} {result['fraud_probability']:.4%}")
    print(f"  {'Risk Score':<22} {result['risk_score']} / 100")
    print(f"  {'Risk Label':<22} {label}")
    print(f"  {'Recommendation':<22} {result['advice']}")
    print(sep)


def print_batch_summary(df: pd.DataFrame) -> None:
    """Print a summary table and tier breakdown for a batch."""
    sep = "=" * 60
    print(f"\n{sep}")
    print("  Batch Risk Scoring Summary")
    print(sep)
    print(df[["transaction_id", "fraud_probability",
              "risk_score", "risk_label", "emoji"]].to_string(index=False))

    print(f"\n{'─'*60}")
    print("  Tier Breakdown:")
    counts = df["risk_label"].value_counts()
    for label in ["LOW", "MEDIUM", "HIGH"]:
        n   = counts.get(label, 0)
        pct = 100 * n / len(df)
        bar = "█" * int(pct / 2)
        print(f"  {LABEL_META[label]['emoji']} {label:<8} {n:>4} txns  ({pct:5.1f}%)  {bar}")
    print(sep)


# ---------------------------------------------------------------------------
# Demo / CLI entry-point
# ---------------------------------------------------------------------------
def _demo(model_path: str) -> None:
    """
    Run a quick demonstration with synthetic transactions.

    In a real system, replace these arrays with actual feature vectors
    produced by data_processing.run_pipeline() or your inference pipeline.
    """
    model      = load_model(model_path)
    n_features = model.n_features_in_

    rng = np.random.default_rng(seed=0)

    # Simulate three representative transactions
    legit_txn   = rng.normal(loc=0.0,  scale=0.5,  size=n_features)  # typical
    medium_txn  = rng.normal(loc=0.5,  scale=1.0,  size=n_features)  # borderline
    suspect_txn = rng.normal(loc=3.0,  scale=2.0,  size=n_features)  # anomalous

    print("\n" + "=" * 55)
    print("  Fraud Risk Scoring — Single-Transaction Demo")
    print("=" * 55)

    for tid, txn in enumerate([legit_txn, medium_txn, suspect_txn], 1):
        result = score_transaction(model, txn)
        print_result(result, transaction_id=tid)

    # Batch demo
    print("\n" + "=" * 55)
    print("  Fraud Risk Scoring — Batch Demo (10 transactions)")
    print("=" * 55)

    batch = rng.normal(loc=0.0, scale=1.5, size=(10, n_features))
    df    = score_batch(model, batch)
    print_batch_summary(df)


if __name__ == "__main__":
    model_path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_MODEL_PATH
    _demo(model_path)