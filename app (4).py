import os
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split

# ---------------------------------------------------------
# 1. PAGE CONFIG & ADAPTIVE FINTECH STYLING
# ---------------------------------------------------------
st.set_page_config(
    page_title="CreditGuard AI | Loan Default Analytics",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .hero-box {
            background: linear-gradient(135deg, #0b1120 0%, #172554 55%, #1d4ed8 100%);
            padding: 1.65rem 2rem;
            border-radius: 16px;
            color: #f8fafc;
            margin-bottom: 1.15rem;
            border: 1px solid rgba(148, 163, 184, 0.25);
            box-shadow: 0 12px 30px rgba(2, 6, 23, 0.28);
        }
        .hero-box h1 {
            margin: 0;
            font-size: 2rem;
            font-weight: 750;
            color: #ffffff;
            letter-spacing: -0.02em;
        }
        .hero-box p {
            margin: 0.4rem 0 0 0;
            font-size: 0.98rem;
            color: #cbd5e1;
        }
        .kpi-card {
            background: var(--secondary-background-color);
            border: 1px solid rgba(148, 163, 184, 0.22);
            border-top: 4px solid #3b82f6;
            border-radius: 12px;
            padding: 1rem 1.2rem;
            height: 100%;
        }
        .kpi-card.risk-high { border-top-color: #ef4444; }
        .kpi-card.risk-med  { border-top-color: #f59e0b; }
        .kpi-card.risk-low  { border-top-color: #22c55e; }
        .kpi-label {
            font-size: 0.78rem;
            opacity: 0.75;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }
        .kpi-value {
            font-size: 1.75rem;
            font-weight: 750;
            margin-top: 0.2rem;
        }
        .kpi-sub {
            font-size: 0.82rem;
            opacity: 0.78;
            margin-top: 0.15rem;
        }
        .banner {
            padding: 1rem 1.25rem;
            border-radius: 12px;
            margin-bottom: 1rem;
            font-size: 0.96rem;
        }
        .banner-high {
            background: rgba(239, 68, 68, 0.12);
            border-left: 6px solid #ef4444;
        }
        .banner-med {
            background: rgba(245, 158, 11, 0.12);
            border-left: 6px solid #f59e0b;
        }
        .banner-low {
            background: rgba(34, 197, 94, 0.12);
            border-left: 6px solid #22c55e;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------
# 2. LOAD MODEL & TRAINING DATASET (WITH IMPUTER PATCH)
# ---------------------------------------------------------
@st.cache_resource
def load_model(path="loan_default_model.pkl"):
    loaded = joblib.load(path)
    steps = getattr(loaded, "named_steps", None) or dict(getattr(loaded, "steps", []))
    imputer = steps.get("imputer")
    if imputer is not None and not hasattr(imputer, "_fill_dtype"):
        stats = getattr(imputer, "statistics_", None)
        imputer._fill_dtype = stats.dtype if stats is not None else np.float64
    return loaded


@st.cache_data
def load_training_data():
    for candidate in ["cs-training.csv", "cs-training.csv.zip"]:
        if os.path.exists(candidate):
            df = pd.read_csv(candidate)
            if "Unnamed: 0" in df.columns:
                df = df.drop(columns=["Unnamed: 0"])
            return df, candidate
    return None, None


try:
    model = load_model()
except Exception as e:
    st.error(f"Could not load `loan_default_model.pkl`: {e}")
    st.stop()

train_df, data_source_name = load_training_data()
TARGET_COL = "SeriousDlqin2yrs"

FEATURE_ORDER = list(model.named_steps["imputer"].feature_names_in_)
TRAIN_MEDIANS = dict(zip(FEATURE_ORDER, model.named_steps["imputer"].statistics_))

FRIENDLY_NAMES = {
    "RevolvingUtilizationOfUnsecuredLines": "Credit Utilization",
    "age": "Borrower Age",
    "NumberOfTime30-59DaysPastDueNotWorse": "30-59 Days Late",
    "DebtRatio": "Debt Ratio",
    "MonthlyIncome": "Monthly Income",
    "NumberOfOpenCreditLinesAndLoans": "Open Credit Lines",
    "NumberOfTimes90DaysLate": "90+ Days Late",
    "NumberRealEstateLoansOrLines": "Real Estate Loans",
    "NumberOfTime60-89DaysPastDueNotWorse": "60-89 Days Late",
    "NumberOfDependents": "Dependents",
}

PRESETS = {
    "Low Risk": {
        "utilization": 0.14,
        "age": 50,
        "late_30_59": 0,
        "debt_ratio": 0.21,
        "income": 9200,
        "credit_lines": 9,
        "late_90": 0,
        "late_60_89": 0,
        "dependents": 1,
        "real_estate": 2,
    },
    "Borderline": {
        "utilization": 0.68,
        "age": 34,
        "late_30_59": 1,
        "debt_ratio": 0.48,
        "income": 4200,
        "credit_lines": 6,
        "late_90": 0,
        "late_60_89": 1,
        "dependents": 2,
        "real_estate": 1,
    },
    "High Risk": {
        "utilization": 0.98,
        "age": 26,
        "late_30_59": 3,
        "debt_ratio": 0.88,
        "income": 2100,
        "credit_lines": 4,
        "late_90": 2,
        "late_60_89": 1,
        "dependents": 3,
        "real_estate": 0,
    },
}

defaults = {
    "utilization": 0.45,
    "age": 45,
    "late_30_59": 0,
    "debt_ratio": 0.35,
    "income": 6000,
    "credit_lines": 8,
    "late_90": 0,
    "late_60_89": 0,
    "dependents": 1,
    "real_estate": 2,
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v


def apply_preset(name):
    for k, v in PRESETS[name].items():
        st.session_state[k] = v


def build_input_df(values_dict):
    return pd.DataFrame([values_dict])[FEATURE_ORDER]


def predict_probability(df):
    return model.predict_proba(df)[:, 1]


@st.cache_data(show_spinner="Scoring evaluation sample...")
def compute_eval_predictions(_model, df, sample_size):
    clean = df.dropna(subset=[TARGET_COL]).copy()
    if sample_size and len(clean) > sample_size:
        _, eval_df = train_test_split(
            clean,
            test_size=sample_size,
            stratify=clean[TARGET_COL],
            random_state=42,
        )
    else:
        eval_df = clean
    y_true = eval_df[TARGET_COL].astype(int).values
    y_prob = _model.predict_proba(eval_df[FEATURE_ORDER])[:, 1]
    return y_true, y_prob


# ---------------------------------------------------------
# 3. SIDEBAR CONTROLS
# ---------------------------------------------------------
with st.sidebar:
    st.markdown("## 🎛️ Applicant Controls")
    st.caption("Test quick presets or fine-tune borrower inputs in real time.")

    p1, p2, p3 = st.columns(3)
    if p1.button("🟢 Low", use_container_width=True):
        apply_preset("Low Risk")
        st.rerun()
    if p2.button("🟡 Mid", use_container_width=True):
        apply_preset("Borderline")
        st.rerun()
    if p3.button("🔴 High", use_container_width=True):
        apply_preset("High Risk")
        st.rerun()

    st.divider()

    with st.expander("👤 Demographics & Income", expanded=True):
        age = st.slider("Borrower Age", min_value=18, max_value=95, key="age")
        income = st.number_input("Monthly Income ($)", min_value=0, step=250, key="income")
        dependents = st.number_input("Number of Dependents", min_value=0, max_value=20, key="dependents")

    with st.expander("💳 Credit & Debt Profile", expanded=True):
        utilization = st.slider(
            "Credit Utilization Ratio",
            min_value=0.0,
            max_value=2.0,
            step=0.01,
            key="utilization",
            help="Revolving balance divided by total credit limit (0.45 = 45%).",
        )
        debt_ratio = st.slider(
            "Debt-to-Income Ratio",
            min_value=0.0,
            max_value=2.5,
            step=0.01,
            key="debt_ratio",
        )
        credit_lines = st.number_input("Open Credit Lines & Loans", min_value=0, max_value=50, key="credit_lines")
        real_estate = st.number_input("Real Estate Loans / Lines", min_value=0, max_value=20, key="real_estate")

    with st.expander("⏰ Delinquency History", expanded=True):
        late_30_59 = st.number_input("30-59 Days Past Due", min_value=0, max_value=30, key="late_30_59")
        late_60_89 = st.number_input("60-89 Days Past Due", min_value=0, max_value=30, key="late_60_89")
        late_90 = st.number_input("90+ Days Late", min_value=0, max_value=30, key="late_90")

    st.divider()
    threshold = st.slider(
        "⚖️ Decision Risk Threshold",
        min_value=0.10,
        max_value=0.90,
        value=0.50,
        step=0.05,
        help="Applies to the single predictor, ROC/PR operating points, Confusion Matrix, and Batch Scoring.",
    )

    if data_source_name:
        st.success(f"Dataset linked: `{data_source_name}` ({len(train_df):,} rows)")
    else:
        st.warning("Place `cs-training.csv.zip` or `cs-training.csv` in this folder to unlock EDA & Model Evaluation.")

# Compute live single prediction
current_values = {
    "RevolvingUtilizationOfUnsecuredLines": utilization,
    "age": age,
    "NumberOfTime30-59DaysPastDueNotWorse": late_30_59,
    "DebtRatio": debt_ratio,
    "MonthlyIncome": income,
    "NumberOfOpenCreditLinesAndLoans": credit_lines,
    "NumberOfTimes90DaysLate": late_90,
    "NumberRealEstateLoansOrLines": real_estate,
    "NumberOfTime60-89DaysPastDueNotWorse": late_60_89,
    "NumberOfDependents": dependents,
}
input_df = build_input_df(current_values)
prob = float(predict_probability(input_df)[0])
total_late = late_30_59 + late_60_89 + late_90

if prob >= threshold:
    risk_tier, card_cls, banner_cls = "High Risk", "risk-high", "banner-high"
    banner_msg = (
        f"<strong>⚠️ High Default Risk ({prob:.1%})</strong> — "
        f"Exceeds your {threshold:.0%} decision cutoff. Recommend manual underwriting, lower credit limit, or collateral."
    )
elif prob >= threshold * 0.65:
    risk_tier, card_cls, banner_cls = "Watchlist", "risk-med", "banner-med"
    banner_msg = (
        f"<strong>⚡ Moderate / Watchlist Risk ({prob:.1%})</strong> — "
        f"Below the {threshold:.0%} cutoff, but elevated indicators merit secondary verification."
    )
else:
    risk_tier, card_cls, banner_cls = "Low Risk", "risk-low", "banner-low"
    banner_msg = (
        f"<strong>✅ Low Default Risk ({prob:.1%})</strong> — "
        f"Applicant sits safely below the {threshold:.0%} threshold."
    )

# ---------------------------------------------------------
# 4. HEADER & KPI STRIP
# ---------------------------------------------------------
st.markdown(
    """
    <div class="hero-box">
        <h1>🏦 CreditGuard AI — Loan Default Risk & Model Analytics</h1>
        <p>Live credit scoring, counterfactual risk drivers, sensitivity simulations, dataset EDA, and threshold-aware model diagnostics.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(f'<div class="banner {banner_cls}">{banner_msg}</div>', unsafe_allow_html=True)

k1, k2, k3, k4 = st.columns(4)
with k1:
    st.markdown(
        f"""
        <div class="kpi-card {card_cls}">
            <div class="kpi-label">Default Probability</div>
            <div class="kpi-value">{prob:.2%}</div>
            <div class="kpi-sub">Classification: {risk_tier}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with k2:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">Credit Utilization</div>
            <div class="kpi-value">{utilization:.0%}</div>
            <div class="kpi-sub">Dataset median: {TRAIN_MEDIANS['RevolvingUtilizationOfUnsecuredLines']:.0%}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with k3:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">Debt-to-Income</div>
            <div class="kpi-value">{debt_ratio:.2f}</div>
            <div class="kpi-sub">Dataset median: {TRAIN_MEDIANS['DebtRatio']:.2f}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with k4:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">Total Delinquencies</div>
            <div class="kpi-value">{total_late}</div>
            <div class="kpi-sub">90+ days late: {late_90}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.write("")

# ---------------------------------------------------------
# 5. FIVE ANALYTICS TABS
# ---------------------------------------------------------
tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "🎯 Risk Overview",
        "📈 What-If Simulator",
        "📊 Dataset EDA",
        "🧪 Model Evaluation",
        "📁 Batch Portfolio",
    ]
)

# ======================== TAB 1: RISK OVERVIEW ========================
with tab1:
    c1, c2 = st.columns([1.05, 1.15])

    with c1:
        st.subheader("Default Risk Gauge")
        gauge_fig = go.Figure(
            go.Indicator(
                mode="gauge+number+delta",
                value=prob * 100,
                number={"suffix": "%", "valueformat": ".1f"},
                delta={
                    "reference": threshold * 100,
                    "increasing": {"color": "#ef4444"},
                    "decreasing": {"color": "#22c55e"},
                    "suffix": "% vs cutoff",
                },
                gauge={
                    "axis": {"range": [0, 100], "tickwidth": 1},
                    "bar": {"color": "#3b82f6", "thickness": 0.28},
                    "steps": [
                        {"range": [0, threshold * 65], "color": "rgba(34,197,94,0.22)"},
                        {"range": [threshold * 65, threshold * 100], "color": "rgba(245,158,11,0.25)"},
                        {"range": [threshold * 100, 100], "color": "rgba(239,68,68,0.25)"},
                    ],
                    "threshold": {
                        "line": {"color": "#ef4444", "width": 4},
                        "thickness": 0.8,
                        "value": threshold * 100,
                    },
                },
            )
        )
        gauge_fig.update_layout(
            height=355,
            margin=dict(l=20, r=20, t=30, b=10),
            paper_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(gauge_fig, use_container_width=True)

    with c2:
        st.subheader("Local Risk Drivers (Counterfactual Impact)")
        st.caption("How many percentage points each input adds or removes compared to the dataset median.")

        impacts = []
        for feat in FEATURE_ORDER:
            cf = current_values.copy()
            cf[feat] = TRAIN_MEDIANS[feat]
            cf_prob = float(predict_probability(build_input_df(cf))[0])
            impacts.append({"Feature": FRIENDLY_NAMES[feat], "Impact (pp)": (prob - cf_prob) * 100})

        impact_df = pd.DataFrame(impacts).sort_values("Impact (pp)")
        colors = ["#22c55e" if x < 0 else "#ef4444" for x in impact_df["Impact (pp)"]]

        bar_fig = go.Figure(
            go.Bar(
                x=impact_df["Impact (pp)"],
                y=impact_df["Feature"],
                orientation="h",
                marker_color=colors,
                text=[f"{v:+.2f} pp" for v in impact_df["Impact (pp)"]],
                textposition="outside",
            )
        )
        bar_fig.update_layout(
            height=355,
            xaxis_title="Impact on Default Probability (percentage points)",
            yaxis_title="",
            margin=dict(l=10, r=40, t=10, b=30),
            xaxis=dict(zeroline=True, zerolinewidth=1.5, zerolinecolor="#64748b"),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(bar_fig, use_container_width=True)

    st.divider()

    r1, r2 = st.columns([1.1, 1.1])
    with r1:
        st.subheader("Risk Profile Radar vs. Dataset Median")
        radar_features = [
            ("RevolvingUtilizationOfUnsecuredLines", "Credit Util.", 1.5),
            ("DebtRatio", "Debt Ratio", 1.5),
            ("NumberOfTime30-59DaysPastDueNotWorse", "30-59d Late", 5.0),
            ("NumberOfTime60-89DaysPastDueNotWorse", "60-89d Late", 5.0),
            ("NumberOfTimes90DaysLate", "90+d Late", 5.0),
            ("NumberOfOpenCreditLinesAndLoans", "Credit Lines", 20.0),
        ]
        labels = [item[1] for item in radar_features]
        applicant_norm = [min(current_values[f] / s, 1.0) * 100 for f, _, s in radar_features]
        median_norm = [min(TRAIN_MEDIANS[f] / s, 1.0) * 100 for f, _, s in radar_features]

        radar_fig = go.Figure()
        radar_fig.add_trace(
            go.Scatterpolar(
                r=applicant_norm + [applicant_norm[0]],
                theta=labels + [labels[0]],
                fill="toself",
                name="Current Applicant",
                line_color="#3b82f6",
            )
        )
        radar_fig.add_trace(
            go.Scatterpolar(
                r=median_norm + [median_norm[0]],
                theta=labels + [labels[0]],
                fill="toself",
                name="Dataset Median",
                line_color="#94a3b8",
                opacity=0.55,
            )
        )
        radar_fig.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
            height=390,
            margin=dict(l=40, r=40, t=20, b=20),
            paper_bgcolor="rgba(0,0,0,0)",
            legend=dict(orientation="h", yanchor="bottom", y=-0.14, xanchor="center", x=0.5),
        )
        st.plotly_chart(radar_fig, use_container_width=True)

    with r2:
        st.subheader("Applicant Benchmark & Dataset Percentiles")
        comp_rows = []
        for feat in FEATURE_ORDER:
            row_info = {
                "Attribute": FRIENDLY_NAMES[feat],
                "Applicant": round(float(current_values[feat]), 2),
                "Median": round(float(TRAIN_MEDIANS[feat]), 2),
            }
            if train_df is not None and feat in train_df.columns:
                pct = (train_df[feat].dropna() <= current_values[feat]).mean() * 100
                row_info["Dataset Percentile"] = f"{pct:.1f}th"
            comp_rows.append(row_info)
        st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True, height=385)

# ======================== TAB 2: WHAT-IF SIMULATOR ========================
with tab2:
    st.subheader("Interactive Sensitivity Curves")
    st.caption(
        "Sweeps one variable across its range while holding all other borrower attributes fixed. Red dot = current applicant."
    )

    def plot_sensitivity(feature_key, x_grid, x_label, color):
        rows = []
        for val in x_grid:
            row = current_values.copy()
            row[feature_key] = val
            rows.append(row)
        probs = predict_probability(pd.DataFrame(rows)[FEATURE_ORDER]) * 100

        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=x_grid,
                y=probs,
                mode="lines",
                fill="tozeroy",
                line=dict(color=color, width=3),
                name="Default Prob (%)",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=[current_values[feature_key]],
                y=[prob * 100],
                mode="markers",
                marker=dict(size=12, color="#ef4444", line=dict(color="#ffffff", width=2)),
                name="Current Applicant",
            )
        )
        fig.add_hline(
            y=threshold * 100,
            line_dash="dash",
            line_color="#ef4444",
            annotation_text=f"Cutoff ({threshold:.0%})",
        )
        fig.update_layout(
            height=300,
            xaxis_title=x_label,
            yaxis_title="Default Probability (%)",
            yaxis=dict(range=[0, 100]),
            margin=dict(l=20, r=20, t=20, b=30),
            showlegend=False,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        return fig

    s1, s2 = st.columns(2)
    with s1:
        st.markdown("**Credit Utilization Sensitivity**")
        st.plotly_chart(
            plot_sensitivity("RevolvingUtilizationOfUnsecuredLines", np.linspace(0.0, 1.5, 35), "Credit Utilization Ratio", "#3b82f6"),
            use_container_width=True,
        )
        st.markdown("**Monthly Income Sensitivity**")
        st.plotly_chart(
            plot_sensitivity("MonthlyIncome", np.linspace(500, max(20000, income * 1.5), 35), "Monthly Income ($)", "#10b981"),
            use_container_width=True,
        )
    with s2:
        st.markdown("**Debt Ratio Sensitivity**")
        st.plotly_chart(
            plot_sensitivity("DebtRatio", np.linspace(0.0, 2.0, 35), "Debt-to-Income Ratio", "#8b5cf6"),
            use_container_width=True,
        )
        st.markdown("**Age Sensitivity**")
        st.plotly_chart(
            plot_sensitivity("age", np.linspace(18, 85, 35), "Borrower Age (Years)", "#f97316"),
            use_container_width=True,
        )

    st.divider()
    st.subheader("Delinquency Escalation Simulator")
    late_counts = list(range(0, 6))
    delinq_rows = []
    for col_name, label in [
        ("NumberOfTime30-59DaysPastDueNotWorse", "30-59 Days Late"),
        ("NumberOfTime60-89DaysPastDueNotWorse", "60-89 Days Late"),
        ("NumberOfTimes90DaysLate", "90+ Days Late"),
    ]:
        batch = []
        for cnt in late_counts:
            row = current_values.copy()
            row[col_name] = cnt
            batch.append(row)
        p_vals = predict_probability(pd.DataFrame(batch)[FEATURE_ORDER]) * 100
        for cnt, pv in zip(late_counts, p_vals):
            delinq_rows.append({"Late Count": cnt, "Category": label, "Default Probability (%)": pv})

    delinq_fig = px.bar(
        pd.DataFrame(delinq_rows),
        x="Late Count",
        y="Default Probability (%)",
        color="Category",
        barmode="group",
        color_discrete_sequence=["#f59e0b", "#f97316", "#ef4444"],
    )
    delinq_fig.add_hline(y=threshold * 100, line_dash="dash", line_color="#94a3b8")
    delinq_fig.update_layout(
        height=330,
        margin=dict(l=20, r=20, t=20, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(delinq_fig, use_container_width=True)

# ======================== TAB 3: DATASET EDA ========================
with tab3:
    if train_df is None:
        st.info("Place `cs-training.csv.zip` or `cs-training.csv` in the app directory to view Dataset EDA.")
    else:
        st.subheader(f"Training Dataset Analytics (`{data_source_name}`)")

        default_rate = train_df[TARGET_COL].mean()
        missing_cells = int(train_df[FEATURE_ORDER].isna().sum().sum())

        e1, e2, e3, e4 = st.columns(4)
        e1.metric("Total Borrowers", f"{len(train_df):,}")
        e2.metric("Historical Default Rate", f"{default_rate:.2%}")
        e3.metric("Non-Default Borrowers", f"{int((train_df[TARGET_COL] == 0).sum()):,}")
        e4.metric("Missing Feature Values", f"{missing_cells:,}")

        st.divider()

        eda_col1, eda_col2 = st.columns([1.0, 1.35])
        with eda_col1:
            st.markdown("**Class Imbalance Breakdown**")
            cls_counts = train_df[TARGET_COL].map({0: "No Default (0)", 1: "Default (1)"}).value_counts().reset_index()
            cls_counts.columns = ["Outcome", "Count"]
            imb_fig = px.pie(
                cls_counts,
                names="Outcome",
                values="Count",
                hole=0.55,
                color="Outcome",
                color_discrete_map={"No Default (0)": "#22c55e", "Default (1)": "#ef4444"},
            )
            imb_fig.update_layout(height=360, margin=dict(l=10, r=10, t=20, b=10), paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(imb_fig, use_container_width=True)

        with eda_col2:
            st.markdown("**Feature Distribution Explorer (Default vs. Non-Default)**")
            chosen_feat = st.selectbox(
                "Select feature to inspect",
                options=FEATURE_ORDER,
                format_func=lambda f: FRIENDLY_NAMES[f],
                label_visibility="collapsed",
            )
            eda_sample = train_df[[chosen_feat, TARGET_COL]].dropna()
            if len(eda_sample) > 10000:
                eda_sample = eda_sample.sample(10000, random_state=42)
            upper_cap = eda_sample[chosen_feat].quantile(0.98)
            eda_plot_df = eda_sample[eda_sample[chosen_feat] <= upper_cap].copy()
            eda_plot_df["Status"] = eda_plot_df[TARGET_COL].map({0: "No Default", 1: "Default"})

            dist_fig = px.histogram(
                eda_plot_df,
                x=chosen_feat,
                color="Status",
                histnorm="probability density",
                barmode="overlay",
                nbins=35,
                opacity=0.62,
                color_discrete_map={"No Default": "#3b82f6", "Default": "#ef4444"},
            )
            dist_fig.add_vline(
                x=min(current_values[chosen_feat], upper_cap),
                line_dash="dash",
                line_color="#f59e0b",
                annotation_text="Applicant",
            )
            dist_fig.update_layout(
                height=315,
                xaxis_title=f"{FRIENDLY_NAMES[chosen_feat]} (clipped at 98th pct)",
                yaxis_title="Density",
                margin=dict(l=10, r=10, t=10, b=20),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(dist_fig, use_container_width=True)

        st.divider()

        seg1, seg2 = st.columns(2)
        with seg1:
            st.markdown("**Default Rate by Age Group**")
            age_df = train_df[["age", TARGET_COL]].dropna().copy()
            age_df = age_df[(age_df["age"] >= 18) & (age_df["age"] <= 95)]
            age_df["Age Group"] = pd.cut(
                age_df["age"],
                bins=[18, 25, 35, 45, 55, 65, 95],
                labels=["18-25", "26-35", "36-45", "46-55", "56-65", "65+"],
            )
            age_rate = age_df.groupby("Age Group", observed=False)[TARGET_COL].mean().reset_index()
            age_rate["Default Rate (%)"] = age_rate[TARGET_COL] * 100
            age_fig = px.bar(
                age_rate,
                x="Age Group",
                y="Default Rate (%)",
                color="Default Rate (%)",
                color_continuous_scale="Reds",
                text_auto=".1f",
            )
            age_fig.update_layout(
                height=340,
                coloraxis_showscale=False,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(age_fig, use_container_width=True)

        with seg2:
            st.markdown("**Default Rate by Credit Utilization Tier**")
            util_df = train_df[["RevolvingUtilizationOfUnsecuredLines", TARGET_COL]].dropna().copy()
            util_df["Utilization Tier"] = pd.cut(
                util_df["RevolvingUtilizationOfUnsecuredLines"],
                bins=[-0.01, 0.2, 0.5, 0.8, 1.0, 1e9],
                labels=["0-20%", "20-50%", "50-80%", "80-100%", ">100%"],
            )
            util_rate = util_df.groupby("Utilization Tier", observed=False)[TARGET_COL].mean().reset_index()
            util_rate["Default Rate (%)"] = util_rate[TARGET_COL] * 100
            util_fig = px.bar(
                util_rate,
                x="Utilization Tier",
                y="Default Rate (%)",
                color="Default Rate (%)",
                color_continuous_scale="OrRd",
                text_auto=".1f",
            )
            util_fig.update_layout(
                height=340,
                coloraxis_showscale=False,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(util_fig, use_container_width=True)

        st.divider()
        st.markdown("**Feature Correlation Heatmap (Spearman Rank)**")
        corr_cols = [TARGET_COL] + FEATURE_ORDER
        corr_sample = train_df[corr_cols].sample(min(10000, len(train_df)), random_state=42)
        corr_mat = corr_sample.corr(method="spearman")
        pretty_labels = ["Default Target"] + [FRIENDLY_NAMES[f] for f in FEATURE_ORDER]
        corr_mat.index = pretty_labels
        corr_mat.columns = pretty_labels

        heat_fig = px.imshow(
            corr_mat,
            text_auto=".2f",
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            aspect="auto",
        )
        heat_fig.update_layout(height=500, margin=dict(l=20, r=20, t=20, b=20), paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(heat_fig, use_container_width=True)

# ======================== TAB 4: MODEL EVALUATION ========================
with tab4:
    estimator_name, estimator = model.steps[-1]

    if train_df is not None and TARGET_COL in train_df.columns:
        eval_header_l, eval_header_r = st.columns([2.2, 1.0])
        eval_header_l.subheader("Live Threshold-Aware Model Diagnostics")
        sample_choice = eval_header_r.selectbox(
            "Evaluation Sample Size",
            options=[2000, 5000, 10000],
            index=0,
            format_func=lambda n: f"Stratified {n:,} rows",
        )

        y_true, y_prob = compute_eval_predictions(model, train_df, sample_choice)
        y_pred = (y_prob >= threshold).astype(int)

        roc_auc = roc_auc_score(y_true, y_prob)
        pr_auc = average_precision_score(y_true, y_prob)
        acc = accuracy_score(y_true, y_pred)
        prec = precision_score(y_true, y_pred, zero_division=0)
        rec = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)

        m1, m2, m3, m4, m5, m6 = st.columns(6)
        m1.metric("ROC-AUC", f"{roc_auc:.4f}")
        m2.metric("PR-AUC", f"{pr_auc:.4f}")
        m3.metric("Accuracy", f"{acc:.2%}")
        m4.metric("Precision", f"{prec:.2%}")
        m5.metric("Recall (Default)", f"{rec:.2%}")
        m6.metric("F1 Score", f"{f1:.4f}")

        st.divider()

        ev1, ev2 = st.columns(2)
        with ev1:
            fpr, tpr, roc_thresh = roc_curve(y_true, y_prob)
            step = max(1, len(fpr) // 300)
            idx_op = int(np.argmin(np.abs(roc_thresh - threshold)))

            roc_fig = go.Figure()
            roc_fig.add_trace(
                go.Scatter(
                    x=fpr[::step],
                    y=tpr[::step],
                    mode="lines",
                    name=f"ROC (AUC = {roc_auc:.3f})",
                    line=dict(color="#3b82f6", width=3),
                    fill="tozeroy",
                    fillcolor="rgba(59, 130, 246, 0.14)",
                )
            )
            roc_fig.add_trace(
                go.Scatter(
                    x=[0, 1],
                    y=[0, 1],
                    mode="lines",
                    name="Random Baseline",
                    line=dict(color="#94a3b8", dash="dash"),
                )
            )
            roc_fig.add_trace(
                go.Scatter(
                    x=[fpr[idx_op]],
                    y=[tpr[idx_op]],
                    mode="markers",
                    name=f"Threshold {threshold:.2f}",
                    marker=dict(size=12, color="#ef4444", line=dict(color="#ffffff", width=2)),
                )
            )
            roc_fig.update_layout(
                title="ROC Curve (with Active Threshold Point)",
                xaxis_title="False Positive Rate",
                yaxis_title="True Positive Rate (Recall)",
                height=370,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                legend=dict(yanchor="bottom", y=0.02, xanchor="right", x=0.98),
            )
            st.plotly_chart(roc_fig, use_container_width=True)

        with ev2:
            prec_curve, rec_curve, pr_thresh = precision_recall_curve(y_true, y_prob)
            step_pr = max(1, len(rec_curve) // 300)
            idx_pr = int(np.argmin(np.abs(pr_thresh - threshold)))

            pr_fig = go.Figure()
            pr_fig.add_trace(
                go.Scatter(
                    x=rec_curve[::step_pr],
                    y=prec_curve[::step_pr],
                    mode="lines",
                    name=f"PR Curve (AP = {pr_auc:.3f})",
                    line=dict(color="#8b5cf6", width=3),
                    fill="tozeroy",
                    fillcolor="rgba(139, 92, 246, 0.14)",
                )
            )
            pr_fig.add_trace(
                go.Scatter(
                    x=[rec_curve[idx_pr]],
                    y=[prec_curve[idx_pr]],
                    mode="markers",
                    name=f"Threshold {threshold:.2f}",
                    marker=dict(size=12, color="#ef4444", line=dict(color="#ffffff", width=2)),
                )
            )
            pr_fig.update_layout(
                title="Precision-Recall Curve (Imbalanced Class View)",
                xaxis_title="Recall",
                yaxis_title="Precision",
                height=370,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                legend=dict(yanchor="top", y=0.98, xanchor="right", x=0.98),
            )
            st.plotly_chart(pr_fig, use_container_width=True)

        ev3, ev4 = st.columns([1.0, 1.25])
        with ev3:
            cm = confusion_matrix(y_true, y_pred)
            cm_pct = cm / cm.sum() * 100
            cm_text = [[f"{cm[i][j]:,}<br>({cm_pct[i][j]:.1f}%)" for j in range(2)] for i in range(2)]

            cm_fig = go.Figure(
                go.Heatmap(
                    z=cm,
                    x=["Pred: No Default", "Pred: Default"],
                    y=["Actual: No Default", "Actual: Default"],
                    text=cm_text,
                    texttemplate="%{text}",
                    colorscale="Blues",
                    showscale=False,
                )
            )
            cm_fig.update_layout(
                title=f"Confusion Matrix @ Threshold {threshold:.2f}",
                height=360,
                yaxis=dict(autorange="reversed"),
                paper_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(cm_fig, use_container_width=True)

        with ev4:
            sep_df = pd.DataFrame(
                {
                    "Predicted Default Probability": y_prob,
                    "Actual Outcome": np.where(y_true == 1, "Actual Default", "Actual Non-Default"),
                }
            )
            sep_fig = px.histogram(
                sep_df,
                x="Predicted Default Probability",
                color="Actual Outcome",
                histnorm="probability density",
                barmode="overlay",
                nbins=35,
                opacity=0.62,
                title="Predicted Score Separation by Actual Outcome",
                color_discrete_map={"Actual Non-Default": "#22c55e", "Actual Default": "#ef4444"},
            )
            sep_fig.add_vline(x=threshold, line_dash="dash", line_color="#f59e0b", annotation_text="Cutoff")
            sep_fig.update_layout(
                height=360,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(sep_fig, use_container_width=True)

        st.divider()

    # Global Feature Importance + Pipeline Details
    fi_col, pipe_col = st.columns([1.3, 1.0])
    with fi_col:
        st.subheader("Global Feature Importance")
        if hasattr(estimator, "feature_importances_"):
            imp_vals, imp_label = estimator.feature_importances_, "Importance Score"
        elif hasattr(estimator, "coef_"):
            imp_vals, imp_label = np.abs(estimator.coef_[0]), "|Coefficient|"
        else:
            imp_vals, imp_label = None, ""

        if imp_vals is not None:
            fi_df = pd.DataFrame(
                {"Feature": [FRIENDLY_NAMES[f] for f in FEATURE_ORDER], imp_label: imp_vals}
            ).sort_values(imp_label, ascending=True)
            fi_fig = px.bar(
                fi_df,
                x=imp_label,
                y="Feature",
                orientation="h",
                color=imp_label,
                color_continuous_scale="Blues",
            )
            fi_fig.update_layout(
                height=390,
                coloraxis_showscale=False,
                margin=dict(l=10, r=20, t=10, b=20),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fi_fig, use_container_width=True)
        else:
            st.info(f"`{type(estimator).__name__}` does not expose native feature importances.")

    with pipe_col:
        st.subheader("Pipeline Architecture")
        steps_df = pd.DataFrame(
            [
                {"Step": i + 1, "Stage": name, "Component": type(step).__name__}
                for i, (name, step) in enumerate(model.steps)
            ]
        )
        st.dataframe(steps_df, use_container_width=True, hide_index=True)
        st.write(f"- **Final Estimator:** `{type(estimator).__name__}`")
        st.write(f"- **Feature Count:** {len(FEATURE_ORDER)}")
        st.write("- **Missing Value Handling:** Median `SimpleImputer`")
        st.write("- **Class Imbalance Handling:** `SMOTE` oversampling")

# ======================== TAB 5: BATCH PORTFOLIO ========================
with tab5:
    st.subheader("Batch Portfolio Screening")
    st.write("Upload a CSV with the 10 borrower features, or sample real records directly from `cs-training.csv` to score a portfolio.")

    b1, b2 = st.columns([2, 1])
    uploaded_file = b1.file_uploader("Upload Borrower CSV", type=["csv"])
    sample_real = b2.button("🎲 Score 150 Random Real Borrowers", use_container_width=True)

    batch_df = None
    if uploaded_file is not None:
        raw_df = pd.read_csv(uploaded_file)
        missing_cols = [c for c in FEATURE_ORDER if c not in raw_df.columns]
        if missing_cols:
            st.error(f"Uploaded CSV is missing required columns: {missing_cols}")
        else:
            batch_df = raw_df.copy()
    elif sample_real:
        if train_df is not None:
            batch_df = train_df[FEATURE_ORDER].sample(min(150, len(train_df)), random_state=None).reset_index(drop=True)
        else:
            st.warning("Dataset not found locally. Upload a CSV file above.")

    if batch_df is not None:
        batch_probs = predict_probability(batch_df[FEATURE_ORDER])
        batch_df["Default_Probability"] = batch_probs
        batch_df["Risk_Status"] = np.where(batch_probs >= threshold, "High Risk", "Low Risk")

        high_count = int((batch_df["Risk_Status"] == "High Risk").sum())
        p_m1, p_m2, p_m3 = st.columns(3)
        p_m1.metric("Applicants Scored", f"{len(batch_df):,}")
        p_m2.metric("Flagged High Risk", f"{high_count:,} ({high_count / len(batch_df):.1%})")
        p_m3.metric("Portfolio Mean Risk", f"{batch_probs.mean():.2%}")

        pg1, pg2 = st.columns(2)
        with pg1:
            hist_fig = px.histogram(
                batch_df,
                x="Default_Probability",
                color="Risk_Status",
                nbins=25,
                title="Portfolio Default Risk Distribution",
                color_discrete_map={"Low Risk": "#22c55e", "High Risk": "#ef4444"},
            )
            hist_fig.add_vline(x=threshold, line_dash="dash", line_color="#f59e0b")
            hist_fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(hist_fig, use_container_width=True)

        with pg2:
            pie_fig = px.pie(
                batch_df,
                names="Risk_Status",
                hole=0.55,
                title="Approval vs. High-Risk Flag Ratio",
                color="Risk_Status",
                color_discrete_map={"Low Risk": "#22c55e", "High Risk": "#ef4444"},
            )
            pie_fig.update_layout(paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(pie_fig, use_container_width=True)

        plot_batch = batch_df.copy()
        plot_batch["Util_Plot"] = plot_batch["RevolvingUtilizationOfUnsecuredLines"].clip(0, 1.5)
        plot_batch["Debt_Plot"] = plot_batch["DebtRatio"].clip(0, 2.0)
        plot_batch["Income_Plot"] = plot_batch["MonthlyIncome"].fillna(TRAIN_MEDIANS["MonthlyIncome"]).clip(500, 25000)

        scatter_fig = px.scatter(
            plot_batch,
            x="Util_Plot",
            y="Debt_Plot",
            size="Income_Plot",
            color="Default_Probability",
            color_continuous_scale="RdYlGn_r",
            hover_data=["age", "NumberOfTimes90DaysLate", "Risk_Status"],
            labels={"Util_Plot": "Credit Utilization (clipped ≤ 1.5)", "Debt_Plot": "Debt Ratio (clipped ≤ 2.0)"},
            title="Credit Utilization vs. Debt Ratio (Bubble Size = Monthly Income)",
        )
        scatter_fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(scatter_fig, use_container_width=True)

        st.dataframe(batch_df.sort_values("Default_Probability", ascending=False), use_container_width=True)
        st.download_button(
            "⬇️ Download Scored Portfolio CSV",
            data=batch_df.to_csv(index=False).encode("utf-8"),
            file_name="scored_loan_portfolio.csv",
            mime="text/csv",
        )

st.divider()
st.caption("Disclaimer: Predictions are generated by a machine learning model for analytical demonstration and do not constitute real financial underwriting.") machine learning model for analytical demonstration and do not constitute real financial underwriting.")
