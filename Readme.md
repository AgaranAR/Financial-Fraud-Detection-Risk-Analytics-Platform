<div align="center">

# 🛡️ Financial Fraud Detection & Risk Analytics Platform

**Production-grade machine learning pipeline for real-time credit card fraud detection, risk scoring, and interactive analytics.**

[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)](https://scikit-learn.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.35%2B-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://streamlit.io)
[![Plotly](https://img.shields.io/badge/Plotly-5.20%2B-3F4F75?style=flat-square&logo=plotly&logoColor=white)](https://plotly.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-22c55e?style=flat-square)](LICENSE)

</div>

---

## 📋 Overview

This platform detects fraudulent credit card transactions using a **Random Forest classifier** trained on anonymized PCA-transformed transaction features. It provides an end-to-end pipeline from raw data ingestion through real-time risk scoring, packaged with an interactive Streamlit analytics dashboard.

Fraud detection is a classic **extreme class-imbalance problem** — fraudulent transactions represent ~0.17% of all activity. This system addresses that directly through stratified sampling, balanced class weights, and tier-based risk labeling, ensuring the model is optimized for recall on the minority fraud class rather than raw accuracy.

### Key Capabilities

- **Automated data pipeline** — missing-value imputation, feature normalization, and stratified train/test splitting
- **Imbalance-aware training** — `class_weight="balanced"` RandomForest with precision/recall/F1 reporting
- **Real-time risk scoring** — per-transaction fraud probability converted to a 0–100 score with Low / Medium / High labels
- **Batch scoring** — score thousands of transactions at once, returning a structured DataFrame
- **Interactive dashboard** — live KPIs, six Plotly charts, and an instant risk prediction tool

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    creditcard.csv                           │
│                  (raw transaction data)                     │
└────────────────────────┬────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────┐
│                  data_processing.py                         │
│                                                             │
│   load_data() → handle_missing_values() →                   │
│   normalize_amount() → split_dataset()                      │
│                                                             │
│   Returns: X_train, X_test, y_train, y_test                 │
└────────────────────────┬────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────┐
│                    fraud_model.py                           │
│                                                             │
│   train_model()  →  RandomForestClassifier                  │
│   evaluate_model()  →  Accuracy / Precision / Recall / F1   │
│   save_model()   →  fraud_model.pkl                         │
└────────────────────────┬────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────┐
│                   risk_scoring.py                           │
│                                                             │
│   load_model()  →  fraud_model.pkl                          │
│   score_transaction()  →  { probability, score, label }     │
│   score_batch()        →  pd.DataFrame                      │
└────────────────────────┬────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────┐
│                   streamlit_app.py                          │
│                                                             │
│   KPI Metrics  ·  Distribution Charts  ·  Risk Predictor   │
└─────────────────────────────────────────────────────────────┘
```

### Risk Tier Thresholds

| Score | Label | Action |
|-------|-------|--------|
| 0 – 39 | 🟢 **Low** | No action required |
| 40 – 69 | 🟡 **Medium** | Step-up authentication recommended |
| 70 – 100 | 🔴 **High** | Block transaction / escalate immediately |

---

## 🗂️ Project Structure

```
fraud-detection/
│
├── creditcard.csv          # Raw dataset (not included — see Dataset section)
│
├── data_processing.py      # Data pipeline: load → clean → normalize → split
├── fraud_model.py          # Model training, evaluation, and persistence
├── risk_scoring.py         # Fraud probability → risk score → label
├── streamlit_app.py        # Interactive analytics dashboard
│
├── fraud_model.pkl         # Trained model artifact (generated at runtime)
├── requirements.txt        # Python dependencies
└── README.md
```

---

## ⚙️ Tech Stack

| Layer | Technology | Purpose |
|-------|-----------|---------|
| **Language** | Python 3.9+ | Core runtime |
| **Data** | pandas, NumPy | Ingestion, transformation, feature engineering |
| **ML** | scikit-learn | RandomForestClassifier, StandardScaler, metrics |
| **Serialization** | pickle | Model persistence |
| **Visualization** | Plotly | Interactive charts |
| **Dashboard** | Streamlit | Web UI and live prediction tool |

---

## 🗃️ Dataset

This project uses the **[Kaggle Credit Card Fraud Detection dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)**.

| Property | Value |
|----------|-------|
| Transactions | 284,807 |
| Fraud cases | 492 (~0.17%) |
| Features | 30 (V1–V28 PCA components + Time + Amount) |
| Target | `Class` (0 = legitimate, 1 = fraud) |

Download `creditcard.csv` and place it in the project root before running.

---

## 🚀 How to Run

### 1. Clone the repository

```bash
git clone https://github.com/your-username/fraud-detection.git
cd fraud-detection
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Add the dataset

Download `creditcard.csv` from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and place it in the project root.

### 4. Train the model

```bash
python fraud_model.py
```

This runs the full pipeline: loads and preprocesses data, trains the RandomForest, prints evaluation metrics, and saves `fraud_model.pkl`.

Expected output:

```
=======================================================
  Fraud Detection — Training Pipeline
=======================================================
[load_data] Loaded dataset: 284807 rows, 31 columns
[normalize_amount] 'Amount' normalized → 'Amount_Scaled'
[split_dataset] Train: 227845 samples | Test: 56962 samples
...
  Accuracy      0.9996  (99.96 %)
  Precision     0.9412
  Recall        0.8197
  F1 Score      0.8763
[save_model] Model saved → 'fraud_model.pkl' (...)
```

### 5. Score a transaction

```python
from risk_scoring import load_model, score_transaction
import numpy as np

model  = load_model("fraud_model.pkl")
result = score_transaction(model, np.zeros(29))  # replace with real features

print(result)
# {
#   'fraud_probability': 0.032,
#   'risk_score': 3,
#   'risk_label': 'LOW',
#   'emoji': '🟢',
#   'advice': 'Transaction appears legitimate. No action required.'
# }
```

### 6. Launch the dashboard

```bash
streamlit run streamlit_app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

---

## 📊 Dashboard Preview

```
┌──────────────────────────────────────────────────────────────┐
│  🛡️  Fraud Intelligence Center                               │
├──────────────┬──────────────┬──────────────┬─────────────────┤
│  Total Txns  │  Fraudulent  │  Legitimate  │  Avg Amount     │
│  284,807     │  492 (0.17%) │  284,315     │  $88.35         │
├──────────────┴──────────────┴──────────────┴─────────────────┤
│                                                              │
│   [Donut: Class Split]    [Bar: Txns by Amount Range]        │
│                                                              │
│   [Box: Amount by Class]  [Line: Volume by Hour]             │
│                                                              │
│   [Histogram: Prob Dist]  [Bar: Risk Tier Counts]            │
│                                                              │
├──────────────────────────────────────────────────────────────┤
│  ⚡ Live Risk Prediction                                      │
│                                                              │
│  Amount: $[ 250.00 ]   Hour: [14]   V1: [ 0.0000 ]          │
│                                                              │
│  [ Analyze Transaction ]                                     │
│                                                              │
│  Risk Score: 12/100   🟢 LOW   Probability: 1.20%            │
│  💡 Transaction appears legitimate. No action required.      │
└──────────────────────────────────────────────────────────────┘
```

The dashboard features a dark-themed UI with:
- **4 KPI cards** — total transactions, fraud count & rate, legitimate count, average amount
- **6 interactive Plotly charts** — donut, grouped bar, box plot, time-series line, probability histogram, and risk tier bar
- **Live prediction panel** — enter any transaction details and receive an instant risk score with gauge visualization

---

## 🔬 Model Details

| Parameter | Value |
|-----------|-------|
| Algorithm | RandomForestClassifier |
| Trees | 100 |
| Class weighting | `balanced` (auto) |
| Max features | `sqrt` |
| Min samples leaf | 2 |
| Train / Test split | 80% / 20% stratified |
| Random state | 42 |

The `class_weight="balanced"` setting automatically scales loss weights inversely proportional to class frequency, compensating for the severe 577:1 legitimate-to-fraud imbalance without requiring synthetic oversampling (SMOTE).

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).

---

<div align="center">

Built with Python · scikit-learn · Streamlit · Plotly

</div>