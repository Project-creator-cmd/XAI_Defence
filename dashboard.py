# ============================================================
# Phase 6 - Interactive XAI Defence Dashboard
# XAI Defence Project
# Run with: streamlit run dashboard.py
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import shap
from lime.lime_tabular import LimeTabularExplainer
import warnings
warnings.filterwarnings('ignore')

# ── Page Configuration ─────────────────────────────────────
st.set_page_config(
    page_title = "XAI Defence Dashboard",
    page_icon  = "🛡️",
    layout     = "wide"
)

# ── Load Model and Data (cached so it loads once only) ─────
@st.cache_resource
def load_model():
    with open('model.pkl', 'rb') as f:
        model = pickle.load(f)
    return model

@st.cache_resource
def load_data():
    with open('feature_names.pkl', 'rb') as f:
        feature_names = pickle.load(f)
    X_test = pd.read_csv('X_test_clean.csv')
    y_test = pd.read_csv('y_test_clean.csv')
    return feature_names, X_test, y_test

@st.cache_resource
def load_explainers(_model, _X_test, _feature_names):
    shap_explainer = shap.TreeExplainer(_model)
    lime_explainer = LimeTabularExplainer(
        training_data = _X_test.values,
        feature_names = _feature_names,
        class_names   = ['Safe', 'Threat'],
        mode          = 'classification',
        random_state  = 42
    )
    return shap_explainer, lime_explainer

model         = load_model()
feature_names, X_test, y_test = load_data()
shap_explainer, lime_explainer = load_explainers(
    model, X_test, feature_names)

# ── Header ─────────────────────────────────────────────────
st.markdown("""
<div style='background: linear-gradient(90deg, #0d1117, #1a2332);
            padding: 20px; border-radius: 10px;
            border-left: 5px solid #00d4ff; margin-bottom: 20px;'>
    <h1 style='color: #00d4ff; margin:0;'>
        🛡️ XAI Defence Threat Intelligence Dashboard
    </h1>
    <p style='color: #8b9ab0; margin:5px 0 0 0;'>
        Explainable AI for Mission-Critical Defence Applications
        — Every decision comes with a reason.
    </p>
</div>
""", unsafe_allow_html=True)

# ── Sidebar ────────────────────────────────────────────────
st.sidebar.title("⚙️ Control Panel")
st.sidebar.markdown("---")

# Event selector
st.sidebar.subheader("📡 Select Event to Analyse")
event_idx = st.sidebar.number_input(
    "Event Index (0 to {})".format(len(X_test)-1),
    min_value = 0,
    max_value = len(X_test) - 1,
    value     = 0,
    step      = 1
)

# Random event buttons
col1, col2 = st.sidebar.columns(2)
if col1.button("🎲 Random Threat"):
    threat_indices = y_test[y_test['label'] == 1].index.tolist()
    event_idx = int(np.random.choice(threat_indices))
    st.sidebar.success(f"Loaded threat event #{event_idx}")

if col2.button("✅ Random Safe"):
    safe_indices = y_test[y_test['label'] == 0].index.tolist()
    event_idx = int(np.random.choice(safe_indices))
    st.sidebar.success(f"Loaded safe event #{event_idx}")

st.sidebar.markdown("---")
st.sidebar.subheader("🔬 Analysis Options")
show_shap = st.sidebar.checkbox("Show SHAP Explanation", value=True)
show_lime = st.sidebar.checkbox("Show LIME Explanation", value=True)
show_raw  = st.sidebar.checkbox("Show Raw Feature Values", value=False)
n_features = st.sidebar.slider(
    "Number of features to display", 5, 20, 10)

# ── Get Selected Event ─────────────────────────────────────
selected_row   = X_test.iloc[event_idx]
actual_label   = int(y_test.iloc[event_idx]['label'])
proba          = model.predict_proba([selected_row.values])[0]
predicted_label = int(proba[1] > 0.5)
threat_pct     = proba[1] * 100
safe_pct       = proba[0] * 100

# ── TOP METRICS ROW ────────────────────────────────────────
st.markdown("### 📊 Threat Assessment")
m1, m2, m3, m4 = st.columns(4)

with m1:
    color = "🔴" if predicted_label == 1 else "🟢"
    decision = "THREAT" if predicted_label == 1 else "SAFE"
    st.metric("AI Decision", f"{color} {decision}")

with m2:
    st.metric("Threat Confidence",
              f"{threat_pct:.1f}%",
              delta=f"{threat_pct-50:.1f}% above threshold"
              if threat_pct > 50 else f"{50-threat_pct:.1f}% below threshold")

with m3:
    actual_text = "⚠️ THREAT" if actual_label == 1 else "✅ SAFE"
    st.metric("Actual Label", actual_text)

with m4:
    correct = predicted_label == actual_label
    st.metric("Prediction", "✅ Correct" if correct else "❌ Wrong")

# ── CONFIDENCE BAR ─────────────────────────────────────────
st.markdown("### 🎯 Prediction Confidence")
conf_col1, conf_col2 = st.columns(2)

with conf_col1:
    st.markdown(f"**Safe Probability: {safe_pct:.1f}%**")
    st.progress(float(proba[0]))

with conf_col2:
    st.markdown(f"**Threat Probability: {threat_pct:.1f}%**")
    st.progress(float(proba[1]))

st.markdown("---")

# ── SHAP EXPLANATION ───────────────────────────────────────
if show_shap:
    st.markdown("### 🔍 SHAP Explanation — Feature Contributions")
    st.markdown(
        "SHAP shows exactly **how much each feature contributed** "
        "to this specific decision. "
        "Positive = pushed toward THREAT | Negative = pushed toward SAFE"
    )

    with st.spinner("Computing SHAP values..."):
        shap_vals = shap_explainer.shap_values(
            selected_row.values.reshape(1, -1))[0]

    shap_df = pd.DataFrame({
        'Feature' : feature_names,
        'Value'   : selected_row.values,
        'SHAP'    : shap_vals
    }).reindex(
        pd.Series(shap_vals).abs().sort_values(ascending=False).index
    ).head(n_features)

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ['#ff4444' if x > 0 else '#4488ff'
              for x in shap_df['SHAP']]
    bars = ax.barh(shap_df['Feature'], shap_df['SHAP'],
                   color=colors, edgecolor='white', linewidth=0.5)
    ax.axvline(x=0, color='white', linewidth=1.5, linestyle='-')
    ax.set_xlabel('SHAP Value (impact on prediction)',
                  color='white', fontsize=11)
    ax.set_title(
        f'SHAP — Why AI said {"⚠️ THREAT" if predicted_label==1 else "✅ SAFE"} '
        f'(Confidence: {max(threat_pct, safe_pct):.1f}%)',
        color='white', fontsize=12, fontweight='bold')
    ax.tick_params(colors='white')
    ax.set_facecolor('#0d1117')
    fig.patch.set_facecolor('#0d1117')
    for spine in ax.spines.values():
        spine.set_edgecolor('#333')
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    # SHAP table
    with st.expander("📋 View SHAP Values as Table"):
        display_df = shap_df.copy()
        display_df['Direction'] = display_df['SHAP'].apply(
            lambda x: '⚠️ → THREAT' if x > 0 else '✅ → SAFE')
        display_df['SHAP'] = display_df['SHAP'].round(4)
        display_df['Value'] = display_df['Value'].round(4)
        st.dataframe(display_df, use_container_width=True)

st.markdown("---")

# ── LIME EXPLANATION ───────────────────────────────────────
if show_lime:
    st.markdown("### 🔬 LIME Explanation — Local Decision Rules")
    st.markdown(
        "LIME creates simple **if-then rules** to explain "
        "this specific decision. "
        "It shows which conditions pushed toward THREAT or SAFE."
    )

    with st.spinner("Computing LIME explanation..."):
        lime_exp = lime_explainer.explain_instance(
            data_row   = selected_row.values,
            predict_fn = model.predict_proba,
            num_features = n_features,
            num_samples  = 500
        )

    lime_list = lime_exp.as_list()
    lime_df = pd.DataFrame(lime_list,
                           columns=['Rule', 'Impact'])
    lime_df = lime_df.sort_values('Impact', key=abs, ascending=True)

    fig2, ax2 = plt.subplots(figsize=(10, 6))
    colors2 = ['#ff4444' if x > 0 else '#4488ff'
               for x in lime_df['Impact']]
    ax2.barh(lime_df['Rule'], lime_df['Impact'],
             color=colors2, edgecolor='white', linewidth=0.5)
    ax2.axvline(x=0, color='white', linewidth=1.5)
    ax2.set_xlabel('LIME Impact Score', color='white', fontsize=11)
    ax2.set_title(
        'LIME — Simple Rules Behind This Decision',
        color='white', fontsize=12, fontweight='bold')
    ax2.tick_params(colors='white', labelsize=8)
    ax2.set_facecolor('#0d1117')
    fig2.patch.set_facecolor('#0d1117')
    for spine in ax2.spines.values():
        spine.set_edgecolor('#333')
    plt.tight_layout()
    st.pyplot(fig2)
    plt.close()

    with st.expander("📋 View LIME Rules as Table"):
        lime_df['Direction'] = lime_df['Impact'].apply(
            lambda x: '⚠️ → THREAT' if x > 0 else '✅ → SAFE')
        lime_df['Impact'] = lime_df['Impact'].round(4)
        st.dataframe(lime_df, use_container_width=True)

st.markdown("---")

# ── RAW FEATURE VALUES ─────────────────────────────────────
if show_raw:
    st.markdown("### 📡 Raw Sensor/Feature Values")
    raw_df = pd.DataFrame({
        'Feature' : feature_names,
        'Value'   : selected_row.values
    })
    st.dataframe(raw_df, use_container_width=True)

st.markdown("---")

# ── DATASET OVERVIEW ───────────────────────────────────────
st.markdown("### 📈 Dataset Overview")
d1, d2, d3, d4 = st.columns(4)
total     = len(y_test)
threats   = int((y_test['label'] == 1).sum())
safe      = int((y_test['label'] == 0).sum())
threat_pct_overall = threats / total * 100

d1.metric("Total Events",   f"{total:,}")
d2.metric("Threat Events",  f"{threats:,}")
d3.metric("Safe Events",    f"{safe:,}")
d4.metric("Threat Rate",    f"{threat_pct_overall:.1f}%")

# ── FOOTER ─────────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style='text-align:center; color:#8b9ab0; padding:10px;'>
    🛡️ XAI Defence Threat Intelligence Dashboard |
    Built with XGBoost + SHAP + LIME + Streamlit |
    Final Year Project
</div>
""", unsafe_allow_html=True)