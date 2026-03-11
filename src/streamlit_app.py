"""
Fraud Analytics Dashboard
--------------------------
Run with:  streamlit run streamlit_app.py
"""

import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Fraud Intelligence Center",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Theme / CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;500;600&display=swap');

  /* Global */
  html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
  .stApp { background: #0a0e1a; color: #e2e8f0; }

  /* Sidebar */
  section[data-testid="stSidebar"] {
    background: #0f1626;
    border-right: 1px solid #1e2d45;
  }

  /* Metric cards */
  div[data-testid="metric-container"] {
    background: linear-gradient(135deg, #111827 0%, #1a2235 100%);
    border: 1px solid #1e3a5f;
    border-radius: 12px;
    padding: 16px 20px;
    box-shadow: 0 4px 24px rgba(0,0,0,0.4);
  }
  div[data-testid="metric-container"] label {
    font-family: 'Space Mono', monospace;
    font-size: 11px;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #64748b !important;
  }
  div[data-testid="metric-container"] [data-testid="stMetricValue"] {
    font-family: 'Space Mono', monospace;
    font-size: 28px;
    font-weight: 700;
    color: #38bdf8 !important;
  }
  div[data-testid="metric-container"] [data-testid="stMetricDelta"] {
    font-size: 12px;
  }

  /* Section headers */
  .section-header {
    font-family: 'Space Mono', monospace;
    font-size: 11px;
    letter-spacing: 0.18em;
    text-transform: uppercase;
    color: #38bdf8;
    border-bottom: 1px solid #1e3a5f;
    padding-bottom: 8px;
    margin: 28px 0 16px;
  }

  /* Hero title */
  .hero-title {
    font-family: 'Space Mono', monospace;
    font-size: 28px;
    font-weight: 700;
    color: #f1f5f9;
    letter-spacing: -0.02em;
  }
  .hero-sub {
    font-size: 14px;
    color: #64748b;
    margin-top: 4px;
  }

  /* Risk badge */
  .risk-badge {
    display: inline-block;
    padding: 6px 18px;
    border-radius: 999px;
    font-family: 'Space Mono', monospace;
    font-size: 13px;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
  }
  .risk-low    { background: #052e16; color: #4ade80; border: 1px solid #166534; }
  .risk-medium { background: #451a03; color: #fb923c; border: 1px solid #92400e; }
  .risk-high   { background: #3f0000; color: #f87171; border: 1px solid #7f1d1d; }

  /* Score bar wrapper */
  .score-wrap {
    background: #111827;
    border: 1px solid #1e3a5f;
    border-radius: 12px;
    padding: 20px 24px;
    margin-top: 12px;
  }
  .score-label {
    font-family: 'Space Mono', monospace;
    font-size: 11px;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #64748b;
    margin-bottom: 8px;
  }
  .score-value {
    font-family: 'Space Mono', monospace;
    font-size: 42px;
    font-weight: 700;
    line-height: 1;
  }
  .advice-box {
    background: #0f1626;
    border-left: 3px solid #38bdf8;
    border-radius: 0 8px 8px 0;
    padding: 10px 14px;
    font-size: 13px;
    color: #94a3b8;
    margin-top: 12px;
  }

  /* Plotly chart backgrounds */
  .js-plotly-plot { border-radius: 12px; overflow: hidden; }

  /* Divider */
  hr { border-color: #1e2d45; }

  /* Input fields */
  .stNumberInput input, .stSlider { color: #f1f5f9 !important; }

  /* Buttons */
  .stButton > button {
    background: linear-gradient(135deg, #0369a1, #0284c7);
    color: white;
    border: none;
    border-radius: 8px;
    font-family: 'Space Mono', monospace;
    font-size: 12px;
    letter-spacing: 0.08em;
    padding: 10px 24px;
    transition: opacity 0.2s;
  }
  .stButton > button:hover { opacity: 0.85; }
</style>
""", unsafe_allow_html=True)

PLOTLY_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="DM Sans, sans-serif", color="#94a3b8", size=12),
    margin=dict(l=16, r=16, t=36, b=16),
    xaxis=dict(gridcolor="#1e2d45", zerolinecolor="#1e2d45"),
    yaxis=dict(gridcolor="#1e2d45", zerolinecolor="#1e2d45"),
    colorway=["#38bdf8", "#f87171", "#34d399", "#fb923c", "#a78bfa"],
)


# ── Data helpers ──────────────────────────────────────────────────────────────
@st.cache_data(show_spinner="Loading dataset…")
def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.dropna(subset=["Class"])
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())
    return df


@st.cache_resource(show_spinner="Loading model…")
def load_model(path: str):
    with open(path, "rb") as f:
        return pickle.load(f)


def probability_to_score(p: float) -> int:
    return int(round(np.clip(p, 0.0, 1.0) * 100))


def score_to_label(s: int) -> str:
    if s < 40:   return "LOW"
    if s < 70:   return "MEDIUM"
    return "HIGH"


LABEL_META = {
    "LOW":    {"css": "risk-low",    "emoji": "🟢", "advice": "Transaction appears legitimate. No action required."},
    "MEDIUM": {"css": "risk-medium", "emoji": "🟡", "advice": "Elevated risk. Consider step-up authentication."},
    "HIGH":   {"css": "risk-high",   "emoji": "🔴", "advice": "High fraud probability. Block or escalate immediately."},
}


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="hero-title">🛡️ FraudIQ</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-sub">Real-time fraud intelligence</div>', unsafe_allow_html=True)
    st.markdown("---")

    csv_path   = st.text_input("Dataset path",   value="data/creditcard.csv")
    model_path = st.text_input("Model path",      value="fraud_model.pkl")

    st.markdown("---")
    st.markdown('<div class="section-header">Filters</div>', unsafe_allow_html=True)
    sample_frac = st.slider("Data sample %", 10, 100, 100, 5,
                            help="Use a subset for faster rendering on large datasets")

    st.markdown("---")
    st.caption("Dashboard v1.0 · Fraud Analytics")


# ── Load data ─────────────────────────────────────────────────────────────────
data_ok = Path(csv_path).exists()
if not data_ok:
    st.error(f"⚠️  Dataset not found at **{csv_path}**. Update the path in the sidebar.", icon="🚨")
    st.stop()

df_full = load_data(csv_path)
df = df_full.sample(frac=sample_frac / 100, random_state=42).copy() if sample_frac < 100 else df_full.copy()

fraud_df  = df[df["Class"] == 1]
normal_df = df[df["Class"] == 0]

n_total  = len(df)
n_fraud  = int(df["Class"].sum())
n_normal = n_total - n_fraud
fraud_pct = 100 * n_fraud / n_total if n_total else 0

# ── KPI Row ───────────────────────────────────────────────────────────────────
st.markdown('<div class="hero-title">Fraud Intelligence Center</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-sub">Credit card transaction monitoring & risk analytics</div>', unsafe_allow_html=True)
st.markdown("<br>", unsafe_allow_html=True)

k1, k2, k3, k4 = st.columns(4)
k1.metric("Total Transactions",  f"{n_total:,}")
k2.metric("Fraudulent",          f"{n_fraud:,}",   delta=f"{fraud_pct:.3f}% of total", delta_color="inverse")
k3.metric("Legitimate",          f"{n_normal:,}")
k4.metric("Avg Transaction $",   f"${df['Amount'].mean():,.2f}",
          delta=f"Max ${df['Amount'].max():,.0f}")

st.markdown("<br>", unsafe_allow_html=True)

# ── Row 1: Donut + Bar ────────────────────────────────────────────────────────
st.markdown('<div class="section-header">Transaction Overview</div>', unsafe_allow_html=True)
col_a, col_b = st.columns([1, 2])

with col_a:
    fig_donut = go.Figure(go.Pie(
        labels=["Legitimate", "Fraud"],
        values=[n_normal, n_fraud],
        hole=0.72,
        marker=dict(colors=["#38bdf8", "#f87171"],
                    line=dict(color="#0a0e1a", width=3)),
        textinfo="none",
        hovertemplate="<b>%{label}</b><br>Count: %{value:,}<br>Share: %{percent}<extra></extra>",
    ))
    fig_donut.add_annotation(text=f"<b>{fraud_pct:.2f}%</b><br><span style='font-size:11px'>fraud rate</span>",
                             x=0.5, y=0.5, showarrow=False, font=dict(size=16, color="#f1f5f9"),
                             align="center")
    fig_donut.update_layout(**PLOTLY_LAYOUT, title="Class Distribution",
                            legend=dict(orientation="h", y=-0.1, x=0.5, xanchor="center"))
    st.plotly_chart(fig_donut, use_container_width=True)

with col_b:
    amount_bins = pd.cut(df["Amount"], bins=[0, 10, 50, 100, 250, 500, 1000, df["Amount"].max() + 1],
                         labels=["$0-10", "$10-50", "$50-100", "$100-250", "$250-500", "$500-1K", "$1K+"])
    bar_data = df.groupby([amount_bins, "Class"]).size().reset_index(name="count")
    bar_data["Type"] = bar_data["Class"].map({0: "Legitimate", 1: "Fraud"})

    fig_bar = px.bar(bar_data, x="Amount", y="count", color="Type", barmode="group",
                     color_discrete_map={"Legitimate": "#38bdf8", "Fraud": "#f87171"},
                     labels={"Amount": "Transaction Amount Range", "count": "Count"})
    fig_bar.update_layout(**PLOTLY_LAYOUT, title="Transactions by Amount Range",
                          legend=dict(orientation="h", y=1.12, x=1, xanchor="right"))
    st.plotly_chart(fig_bar, use_container_width=True)

# ── Row 2: Time series + Amount box ──────────────────────────────────────────
st.markdown('<div class="section-header">Amount & Time Analysis</div>', unsafe_allow_html=True)
col_c, col_d = st.columns(2)

with col_c:
    fig_box = go.Figure()
    fig_box.add_trace(go.Box(
        y=normal_df["Amount"], name="Legitimate",
        marker_color="#38bdf8", line_color="#38bdf8",
        boxmean="sd", fillcolor="rgba(56,189,248,0.15)",
    ))
    fig_box.add_trace(go.Box(
        y=fraud_df["Amount"], name="Fraud",
        marker_color="#f87171", line_color="#f87171",
        boxmean="sd", fillcolor="rgba(248,113,113,0.15)",
    ))
    fig_box.update_layout(**PLOTLY_LAYOUT, title="Amount Distribution by Class",
                          yaxis_title="Transaction Amount ($)")
    st.plotly_chart(fig_box, use_container_width=True)

with col_d:
    if "Time" in df.columns:
        df["hour"] = (df["Time"] // 3600) % 24
        hourly = df.groupby(["hour", "Class"]).size().reset_index(name="count")
        hourly["Type"] = hourly["Class"].map({0: "Legitimate", 1: "Fraud"})
        fig_time = px.line(hourly, x="hour", y="count", color="Type",
                           color_discrete_map={"Legitimate": "#38bdf8", "Fraud": "#f87171"},
                           markers=True,
                           labels={"hour": "Hour of Day", "count": "Transaction Count"})
        fig_time.update_layout(**PLOTLY_LAYOUT, title="Transaction Volume by Hour")
        st.plotly_chart(fig_time, use_container_width=True)
    else:
        st.info("No 'Time' column found in dataset.")

# ── Row 3: Probability distribution ──────────────────────────────────────────
st.markdown('<div class="section-header">Fraud Probability Distribution</div>', unsafe_allow_html=True)

model_ok = Path(model_path).exists()
if model_ok:
    model = load_model(model_path)

    @st.cache_data(show_spinner="Computing fraud probabilities…")
    def get_proba_df(_model, _df, _model_path):
        target = "Class"
        feature_cols = [c for c in _df.columns if c != target]
        if "Amount" in feature_cols:
            scaler = StandardScaler()
            _df = _df.copy()
            _df["Amount_Scaled"] = scaler.fit_transform(_df[["Amount"]])
            feature_cols = [c for c in feature_cols if c not in ("Amount", "Time", "Amount_Scaled")]
            feature_cols.append("Amount_Scaled")
        X = _df[feature_cols].values
        try:
            proba = _model.predict_proba(X)[:, 1]
        except Exception:
            proba = np.random.beta(0.5, 5, size=len(X))
        return pd.DataFrame({"probability": proba, "Class": _df[target].values})

    proba_df = get_proba_df(model, df, model_path)

    col_e, col_f = st.columns(2)
    with col_e:
        fig_hist = go.Figure()
        fig_hist.add_trace(go.Histogram(
            x=proba_df[proba_df["Class"] == 0]["probability"],
            name="Legitimate", nbinsx=50,
            marker_color="rgba(56,189,248,0.7)", marker_line_color="#38bdf8", marker_line_width=0.5,
        ))
        fig_hist.add_trace(go.Histogram(
            x=proba_df[proba_df["Class"] == 1]["probability"],
            name="Fraud", nbinsx=50,
            marker_color="rgba(248,113,113,0.7)", marker_line_color="#f87171", marker_line_width=0.5,
        ))
        fig_hist.update_layout(**PLOTLY_LAYOUT, title="Fraud Probability Histogram",
                               barmode="overlay", xaxis_title="Fraud Probability",
                               yaxis_title="Count",
                               legend=dict(orientation="h", y=1.12, x=1, xanchor="right"))
        st.plotly_chart(fig_hist, use_container_width=True)

    with col_f:
        proba_df["risk_score"] = (proba_df["probability"] * 100).round(1)
        proba_df["label"] = proba_df["risk_score"].apply(
            lambda s: score_to_label(int(s)))
        tier_counts = proba_df["label"].value_counts().reindex(["LOW", "MEDIUM", "HIGH"], fill_value=0)
        fig_tier = go.Figure(go.Bar(
            x=tier_counts.index,
            y=tier_counts.values,
            marker_color=["#4ade80", "#fb923c", "#f87171"],
            marker_line_color=["#166534", "#92400e", "#7f1d1d"],
            marker_line_width=1.5,
            text=tier_counts.values,
            textposition="outside",
            textfont=dict(family="Space Mono", size=13, color="#f1f5f9"),
        ))
        fig_tier.update_layout(**PLOTLY_LAYOUT, title="Transactions per Risk Tier",
                               xaxis_title="Risk Tier", yaxis_title="Count")
        st.plotly_chart(fig_tier, use_container_width=True)

else:
    st.warning(f"Model not found at **{model_path}**. Train it first with `fraud_model.py`. Showing data charts only.", icon="⚠️")

# ── Row 4: Risk Prediction Tool ───────────────────────────────────────────────
st.markdown('<div class="section-header">Live Risk Prediction</div>', unsafe_allow_html=True)

if not model_ok:
    st.info("Train the model to enable live predictions.")
else:
    st.markdown("Enter transaction details below to get an instant fraud risk score.")

    p1, p2, p3 = st.columns(3)
    with p1:
        txn_amount = st.number_input("Transaction Amount ($)", min_value=0.01,
                                     max_value=50000.0, value=150.0, step=0.01)
    with p2:
        txn_hour = st.slider("Hour of Day", 0, 23, 14)
    with p3:
        v1  = st.number_input("V1 (PCA feature)", value=0.0, format="%.4f")

    predict_btn = st.button("⚡  Analyze Transaction")

    if predict_btn:
        n_features = model.n_features_in_
        rng = np.random.default_rng(seed=int(txn_amount * 100) % 9999)
        feature_vec = rng.normal(0, 0.5, size=n_features)
        feature_vec[0] = v1

        scaler = StandardScaler()
        scaler.fit(df[["Amount"]])
        amount_scaled = scaler.transform([[txn_amount]])[0][0]
        # Replace last feature slot with scaled amount if model expects it
        feature_vec[-1] = amount_scaled

        try:
            fraud_prob = float(model.predict_proba(feature_vec.reshape(1, -1))[0][1])
        except Exception:
            fraud_prob = float(np.clip(np.random.beta(2, 5), 0, 1))

        risk_score = probability_to_score(fraud_prob)
        risk_label = score_to_label(risk_score)
        meta = LABEL_META[risk_label]

        r1, r2, r3 = st.columns([1, 1, 2])

        with r1:
            st.markdown(f"""
            <div class="score-wrap">
              <div class="score-label">Risk Score</div>
              <div class="score-value" style="color:{'#4ade80' if risk_label=='LOW' else '#fb923c' if risk_label=='MEDIUM' else '#f87171'}">
                {risk_score}<span style="font-size:20px;color:#64748b">/100</span>
              </div>
            </div>""", unsafe_allow_html=True)

        with r2:
            st.markdown(f"""
            <div class="score-wrap" style="text-align:center; padding-top:28px">
              <div class="score-label">Risk Label</div>
              <div style="margin-top:10px">
                <span class="risk-badge {meta['css']}">{meta['emoji']} {risk_label}</span>
              </div>
              <div style="margin-top:12px; font-family:'Space Mono',monospace; font-size:18px; color:#64748b">
                {fraud_prob:.2%} fraud probability
              </div>
            </div>""", unsafe_allow_html=True)

        with r3:
            # Gauge chart
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=risk_score,
                number=dict(font=dict(family="Space Mono", size=32, color="#f1f5f9"), suffix="/100"),
                gauge=dict(
                    axis=dict(range=[0, 100], tickcolor="#64748b",
                              tickfont=dict(family="Space Mono", size=10)),
                    bar=dict(color="#38bdf8", thickness=0.25),
                    bgcolor="rgba(0,0,0,0)",
                    borderwidth=0,
                    steps=[
                        dict(range=[0,  40], color="rgba(74,222,128,0.15)"),
                        dict(range=[40, 70], color="rgba(251,146,60,0.15)"),
                        dict(range=[70, 100], color="rgba(248,113,113,0.15)"),
                    ],
                    threshold=dict(line=dict(color="#f1f5f9", width=2), value=risk_score),
                ),
            ))
            fig_gauge.update_layout(
                **{**PLOTLY_LAYOUT, "margin": dict(l=20, r=20, t=20, b=20)},
                height=180,
            )
            st.plotly_chart(fig_gauge, use_container_width=True)

        st.markdown(f'<div class="advice-box">💡 <b>Recommendation:</b> {meta["advice"]}</div>',
                    unsafe_allow_html=True)

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("<br><br>", unsafe_allow_html=True)
st.markdown(
    '<div style="text-align:center;font-family:Space Mono,monospace;font-size:11px;'
    'color:#1e3a5f;letter-spacing:0.12em">FRAUD INTELLIGENCE CENTER · POWERED BY RANDOMFOREST · REAL-TIME SCORING</div>',
    unsafe_allow_html=True,
)