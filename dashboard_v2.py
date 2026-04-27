# ============================================================
# Level 1 Upgrade — Dashboard v2 FINAL
# Binary + Focused 5-Class Multi-Class Models
# Run with: streamlit run dashboard_v2.py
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

# ── Page Config ────────────────────────────────────────────
st.set_page_config(
    page_title = "XAI Defence Dashboard v2",
    page_icon  = "🛡️",
    layout     = "wide"
)

# ── Attack type colours ────────────────────────────────────
ATTACK_COLORS = {
    'Normal'        : '#00cc44',
    'Exploits'      : '#ff0000',
    'DoS'           : '#cc0000',
    'Reconnaissance': '#ff6699',
    'Shellcode'     : '#ff3300',
}

ATTACK_DESCRIPTIONS = {
    'Normal'        : 'Regular network traffic — no threat detected. Entity is cleared.',
    'Exploits'      : 'Attacker is exploiting known software vulnerabilities to gain access.',
    'DoS'           : 'Denial of Service attack — enemy is overwhelming the target to jam communication.',
    'Reconnaissance': 'Enemy scouting activity — mapping your network before a larger attack.',
    'Shellcode'     : 'Malicious code execution attempt — attacker trying to take control of a system.',
}

ATTACK_SEVERITY = {
    'Normal'        : '🟢 No Threat',
    'Exploits'      : '🔴 High',
    'DoS'           : '🔴 Critical',
    'Reconnaissance': '🟠 Medium',
    'Shellcode'     : '🔴 High',
}

ATTACK_ACTION = {
    'Normal'        : 'No action required. Continue monitoring.',
    'Exploits'      : 'Isolate affected system immediately. Apply security patches.',
    'DoS'           : 'Activate backup communication channels. Block source IP.',
    'Reconnaissance': 'Increase monitoring. Prepare defences for follow-up attack.',
    'Shellcode'     : 'Shut down affected process immediately. Forensic analysis required.',
}

# ── Load Everything ────────────────────────────────────────
@st.cache_resource
def load_all():
    with open('model.pkl', 'rb') as f:
        model_binary = pickle.load(f)
    with open('model_multiclass.pkl', 'rb') as f:
        model_mc = pickle.load(f)
    with open('target_encoder.pkl', 'rb') as f:
        target_enc = pickle.load(f)
    with open('feature_names.pkl', 'rb') as f:
        feature_names = pickle.load(f)
    X_test = pd.read_csv('X_test_clean.csv')
    y_test = pd.read_csv('y_test_clean.csv')
    return (model_binary, model_mc, target_enc,
            feature_names, X_test, y_test)

@st.cache_resource
def load_explainers(_model_binary, _X_test, _feature_names):
    shap_exp = shap.TreeExplainer(_model_binary)
    lime_exp = LimeTabularExplainer(
        training_data = _X_test.values,
        feature_names = _feature_names,
        class_names   = ['Safe', 'Threat'],
        mode          = 'classification',
        random_state  = 42
    )
    return shap_exp, lime_exp

(model_binary, model_mc, target_enc,
 feature_names, X_test, y_test) = load_all()

shap_exp, lime_exp = load_explainers(
    model_binary, X_test, feature_names)

# ── Header ─────────────────────────────────────────────────
st.markdown("""
<div style='background: linear-gradient(135deg, #0d1117,
            #1a2332, #0d2137); padding:25px; border-radius:12px;
            border-left:6px solid #00d4ff; margin-bottom:25px;'>
    <h1 style='color:#00d4ff; margin:0; font-size:2rem;'>
        🛡️ XAI Defence Threat Intelligence Dashboard
    </h1>
    <p style='color:#8b9ab0; margin:8px 0 0 0; font-size:1rem;'>
        Explainable AI for Mission-Critical Defence Applications
        &nbsp;|&nbsp; Dual-Model Architecture
        &nbsp;|&nbsp; SHAP + LIME Explanations
    </p>
</div>
""", unsafe_allow_html=True)

# ── Sidebar ────────────────────────────────────────────────
st.sidebar.title("⚙️ Control Panel")
st.sidebar.markdown("---")
st.sidebar.subheader("📡 Event Selection")

event_idx = st.sidebar.number_input(
    f"Event Index (0 to {len(X_test)-1})",
    min_value = 0,
    max_value = len(X_test) - 1,
    value     = 0,
    step      = 1
)

col1, col2 = st.sidebar.columns(2)
if col1.button("🎲 Random\nThreat"):
    threat_idx = y_test[y_test['label'] == 1].index.tolist()
    event_idx  = int(np.random.choice(threat_idx))
    st.sidebar.success(f"Threat #{event_idx}")

if col2.button("✅ Random\nSafe"):
    safe_idx  = y_test[y_test['label'] == 0].index.tolist()
    event_idx = int(np.random.choice(safe_idx))
    st.sidebar.success(f"Safe #{event_idx}")

st.sidebar.markdown("---")
st.sidebar.subheader("🔍 Filter by Attack Type")
selected_type = st.sidebar.selectbox(
    "Jump to attack type:",
    ["Any"] + list(target_enc.classes_)
)

if selected_type != "Any" and st.sidebar.button("Find Example"):
    matching = y_test[
        y_test['attack_cat'] == selected_type].index.tolist()
    if matching:
        event_idx = int(np.random.choice(matching))
        st.sidebar.success(f"Loaded {selected_type} #{event_idx}")

st.sidebar.markdown("---")
st.sidebar.subheader("🔬 Display Options")
show_shap  = st.sidebar.checkbox("SHAP Explanation",   True)
show_lime  = st.sidebar.checkbox("LIME Explanation",   True)
show_raw   = st.sidebar.checkbox("Raw Feature Values", False)
n_features = st.sidebar.slider("Features to show", 5, 20, 12)

# ── Get Event Data ─────────────────────────────────────────
row          = X_test.iloc[event_idx]
actual_label = int(y_test.iloc[event_idx]['label'])
actual_cat   = y_test.iloc[event_idx]['attack_cat']

# Binary prediction
proba_bin   = model_binary.predict_proba([row.values])[0]
pred_binary = int(proba_bin[1] > 0.5)
threat_pct  = proba_bin[1] * 100
safe_pct    = proba_bin[0] * 100

# Multi-class prediction
proba_mc     = model_mc.predict_proba([row.values])[0]
pred_mc_idx  = np.argmax(proba_mc)
pred_mc_name = target_enc.classes_[pred_mc_idx]
pred_mc_conf = proba_mc[pred_mc_idx] * 100

# ── THREAT BANNER ──────────────────────────────────────────
if pred_binary == 1:
    st.markdown(f"""
    <div style='background:linear-gradient(90deg,#3d0000,#1a0000);
                border:2px solid #ff0000; border-radius:10px;
                padding:15px; margin-bottom:20px;
                text-align:center;'>
        <h2 style='color:#ff4444; margin:0; font-size:1.8rem;'>
            ⚠️ THREAT DETECTED ⚠️
        </h2>
        <p style='color:#ff9999; margin:5px 0 0 0; font-size:1.1rem;'>
            Attack Type: <b>{pred_mc_name}</b> &nbsp;|&nbsp;
            Confidence: <b>{threat_pct:.1f}%</b> &nbsp;|&nbsp;
            Severity: <b>{ATTACK_SEVERITY.get(pred_mc_name,'Unknown')}</b>
        </p>
    </div>
    """, unsafe_allow_html=True)
else:
    st.markdown(f"""
    <div style='background:linear-gradient(90deg,#003d00,#001a00);
                border:2px solid #00cc44; border-radius:10px;
                padding:15px; margin-bottom:20px;
                text-align:center;'>
        <h2 style='color:#00cc44; margin:0; font-size:1.8rem;'>
            ✅ SAFE — NO THREAT DETECTED
        </h2>
        <p style='color:#99ff99; margin:5px 0 0 0; font-size:1.1rem;'>
            Classification: <b>Normal Traffic</b> &nbsp;|&nbsp;
            Safe Confidence: <b>{safe_pct:.1f}%</b>
        </p>
    </div>
    """, unsafe_allow_html=True)

# ── METRICS ROW ────────────────────────────────────────────
st.markdown("### 📊 Threat Assessment")
m1, m2, m3, m4, m5 = st.columns(5)

with m1:
    decision = "⚠️ THREAT" if pred_binary == 1 else "✅ SAFE"
    st.metric("AI Decision", decision)
with m2:
    st.metric("Threat Confidence", f"{threat_pct:.1f}%")
with m3:
    st.metric("Attack Type", pred_mc_name)
with m4:
    st.metric("Type Confidence", f"{pred_mc_conf:.1f}%")
with m5:
    correct = (pred_binary == actual_label)
    st.metric("Prediction",
              "✅ Correct" if correct else "❌ Wrong")

# ── ATTACK TYPE DETAILS ────────────────────────────────────
if pred_binary == 1:
    st.markdown("### 🎯 Attack Type Intelligence")
    att1, att2, att3 = st.columns([1, 2, 2])

    with att1:
        color = ATTACK_COLORS.get(pred_mc_name, '#ff6600')
        st.markdown(f"""
        <div style='background:{color}22;
                    border:2px solid {color};
                    border-radius:10px; padding:20px;
                    text-align:center;'>
            <h2 style='color:{color}; margin:0;'>
                {pred_mc_name}
            </h2>
            <p style='color:white; margin:5px 0;'>
                {ATTACK_SEVERITY.get(pred_mc_name,'')}
            </p>
            <p style='color:#cccccc; margin:5px 0;
                      font-size:0.9rem;'>
                Confidence: {pred_mc_conf:.1f}%
            </p>
        </div>
        """, unsafe_allow_html=True)

    with att2:
        st.markdown(f"""
        <div style='background:#1a2332; border-radius:10px;
                    padding:20px;'>
            <h4 style='color:#00d4ff; margin:0 0 8px 0;'>
                🔍 What is a {pred_mc_name} attack?
            </h4>
            <p style='color:#cccccc; margin:0; font-size:0.95rem;'>
                {ATTACK_DESCRIPTIONS.get(pred_mc_name,
                 'Unknown attack pattern')}
            </p>
        </div>
        """, unsafe_allow_html=True)

    with att3:
        st.markdown(f"""
        <div style='background:#1a1a2e; border-radius:10px;
                    padding:20px;
                    border-left:4px solid #ff4444;'>
            <h4 style='color:#ff4444; margin:0 0 8px 0;'>
                ⚡ Recommended Action
            </h4>
            <p style='color:#cccccc; margin:0; font-size:0.95rem;'>
                {ATTACK_ACTION.get(pred_mc_name,
                 'Investigate immediately.')}
            </p>
        </div>
        """, unsafe_allow_html=True)

    # All attack type probabilities chart
    st.markdown("#### 📊 All Attack Type Probabilities")
    prob_df = pd.DataFrame({
        'Attack Type': target_enc.classes_,
        'Probability': proba_mc * 100
    }).sort_values('Probability', ascending=True)

    fig_prob, ax_prob = plt.subplots(figsize=(10, 3))
    colors_bar = [
        ATTACK_COLORS.get(name, '#666666')
        for name in prob_df['Attack Type']
    ]
    ax_prob.barh(
        prob_df['Attack Type'],
        prob_df['Probability'],
        color=colors_bar,
        edgecolor='white',
        linewidth=0.5
    )
    for i, (val, name) in enumerate(
            zip(prob_df['Probability'], prob_df['Attack Type'])):
        ax_prob.text(val + 0.5, i, f'{val:.1f}%',
                     va='center', color='white', fontsize=9)
    ax_prob.set_xlabel('Probability (%)',
                        color='white', fontsize=10)
    ax_prob.set_title(
        'AI Confidence for Each Attack Type',
        color='white', fontsize=11, fontweight='bold'
    )
    ax_prob.tick_params(colors='white')
    ax_prob.set_facecolor('#0d1117')
    fig_prob.patch.set_facecolor('#0d1117')
    for spine in ax_prob.spines.values():
        spine.set_edgecolor('#333')
    plt.tight_layout()
    st.pyplot(fig_prob)
    plt.close()

st.markdown("---")

# ── CONFIDENCE BARS ────────────────────────────────────────
st.markdown("### 🎯 Binary Classification Confidence")
c1, c2 = st.columns(2)
with c1:
    st.markdown(f"**✅ Safe Probability: {safe_pct:.1f}%**")
    st.progress(float(proba_bin[0]))
with c2:
    st.markdown(f"**⚠️ Threat Probability: {threat_pct:.1f}%**")
    st.progress(float(proba_bin[1]))

st.markdown("---")

# ── SHAP ───────────────────────────────────────────────────
if show_shap:
    st.markdown("### 🔍 SHAP Explanation — Why This Decision?")
    st.markdown(
        "Each bar shows how much a feature **pushed toward "
        "THREAT 🔴 (red)** or **SAFE 🔵 (blue)**."
    )

    with st.spinner("Computing SHAP values..."):
        shap_vals = shap_exp.shap_values(
            row.values.reshape(1, -1))[0]

    shap_df = pd.DataFrame({
        'Feature': feature_names,
        'Value'  : row.values,
        'SHAP'   : shap_vals
    })
    shap_df['Abs'] = shap_df['SHAP'].abs()
    shap_df = shap_df.sort_values(
        'Abs', ascending=False).head(n_features)

    fig_s, ax_s = plt.subplots(figsize=(10, 6))
    colors_s = ['#ff4444' if x > 0 else '#4488ff'
                for x in shap_df['SHAP']]
    ax_s.barh(
        shap_df['Feature'], shap_df['SHAP'],
        color=colors_s, edgecolor='white', linewidth=0.5
    )
    ax_s.axvline(x=0, color='white', linewidth=1.5)
    ax_s.set_xlabel('SHAP Value', color='white', fontsize=11)
    ax_s.set_title(
        f'SHAP — Why AI said '
        f'{"⚠️ THREAT" if pred_binary==1 else "✅ SAFE"} '
        f'({max(threat_pct, safe_pct):.1f}% confident)',
        color='white', fontsize=12, fontweight='bold'
    )
    ax_s.tick_params(colors='white')
    ax_s.set_facecolor('#0d1117')
    fig_s.patch.set_facecolor('#0d1117')
    for spine in ax_s.spines.values():
        spine.set_edgecolor('#333')
    plt.tight_layout()
    st.pyplot(fig_s)
    plt.close()

    with st.expander("📋 View SHAP Values as Table"):
        disp = shap_df[['Feature', 'Value', 'SHAP']].copy()
        disp['Direction'] = disp['SHAP'].apply(
            lambda x: '⚠️ → THREAT' if x > 0 else '✅ → SAFE')
        disp['SHAP']  = disp['SHAP'].round(4)
        disp['Value'] = disp['Value'].round(4)
        st.dataframe(disp, use_container_width=True)

st.markdown("---")

# ── LIME ───────────────────────────────────────────────────
if show_lime:
    st.markdown("### 🔬 LIME Explanation — Simple Decision Rules")
    st.markdown(
        "LIME creates **if-then rules** to explain "
        "this specific decision in plain language."
    )

    with st.spinner("Computing LIME explanation..."):
        lime_result = lime_exp.explain_instance(
            data_row     = row.values,
            predict_fn   = model_binary.predict_proba,
            num_features = n_features,
            num_samples  = 500
        )

    lime_list = lime_result.as_list()
    lime_df   = pd.DataFrame(lime_list,
                              columns=['Rule', 'Impact'])
    lime_df   = lime_df.sort_values(
        'Impact', key=abs, ascending=True)

    fig_l, ax_l = plt.subplots(figsize=(10, 6))
    colors_l = ['#ff4444' if x > 0 else '#4488ff'
                for x in lime_df['Impact']]
    ax_l.barh(
        lime_df['Rule'], lime_df['Impact'],
        color=colors_l, edgecolor='white', linewidth=0.5
    )
    ax_l.axvline(x=0, color='white', linewidth=1.5)
    ax_l.set_xlabel('LIME Impact Score',
                     color='white', fontsize=11)
    ax_l.set_title(
        'LIME — Simple Rules Behind This Decision',
        color='white', fontsize=12, fontweight='bold'
    )
    ax_l.tick_params(colors='white', labelsize=8)
    ax_l.set_facecolor('#0d1117')
    fig_l.patch.set_facecolor('#0d1117')
    for spine in ax_l.spines.values():
        spine.set_edgecolor('#333')
    plt.tight_layout()
    st.pyplot(fig_l)
    plt.close()

    with st.expander("📋 View LIME Rules as Table"):
        lime_df['Direction'] = lime_df['Impact'].apply(
            lambda x: '⚠️ → THREAT' if x > 0 else '✅ → SAFE')
        lime_df['Impact'] = lime_df['Impact'].round(4)
        st.dataframe(lime_df, use_container_width=True)

st.markdown("---")

# ── RAW FEATURES ───────────────────────────────────────────
if show_raw:
    st.markdown("### 📡 Raw Feature Values")
    raw_df = pd.DataFrame({
        'Feature': feature_names,
        'Value'  : row.values
    })
    st.dataframe(raw_df, use_container_width=True)

st.markdown("---")

# ── DATASET OVERVIEW ───────────────────────────────────────
st.markdown("### 📈 Dataset Overview")
d1, d2, d3, d4, d5 = st.columns(5)
total   = len(y_test)
threats = int((y_test['label'] == 1).sum())
safe    = int((y_test['label'] == 0).sum())
types   = y_test['attack_cat'].nunique()
rate    = threats / total * 100

d1.metric("Total Events",  f"{total:,}")
d2.metric("Threat Events", f"{threats:,}")
d3.metric("Safe Events",   f"{safe:,}")
d4.metric("Attack Types",  f"{types}")
d5.metric("Threat Rate",   f"{rate:.1f}%")

# ── MODEL PERFORMANCE ──────────────────────────────────────
st.markdown("### 🤖 Model Performance Summary")
mp1, mp2, mp3, mp4 = st.columns(4)
mp1.metric("Binary Accuracy",      "90.03%", "Threat vs Safe")
mp2.metric("Multi-Class Accuracy", "81.61%", "5 Attack Types")
mp3.metric("XAI Methods",          "2",      "SHAP + LIME")
mp4.metric("Events Analysed",      f"{total:,}", "Real data")

# ── FOOTER ─────────────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style='text-align:center; color:#8b9ab0; padding:10px;'>
    🛡️ XAI Defence Dashboard v2 &nbsp;|&nbsp;
    XGBoost + SHAP + LIME + Streamlit &nbsp;|&nbsp;
    Binary + Focused 5-Class Architecture &nbsp;|&nbsp;
    Final Year Project
</div>
""", unsafe_allow_html=True)