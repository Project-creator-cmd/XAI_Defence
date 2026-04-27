# ============================================================
# Dashboard v4 FINAL — Login + Role-Based Access Control
# + PDF Generator + Risk Score + SHAP vs LIME Agreement
# Run with: streamlit run dashboard_v4.py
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
from datetime import datetime
import os
import time
import warnings
warnings.filterwarnings('ignore')

# ── Page Config ────────────────────────────────────────────
st.set_page_config(
    page_title = "XAI Defence SOC",
    page_icon  = "🛡️",
    layout     = "wide"
)

# ── Login Credentials ──────────────────────────────────────
USERS = {
    'admin'    : {
        'password': 'admin123',
        'role'    : 'Administrator',
        'name'    : 'System Admin'
    },
    'analyst'  : {
        'password': 'analyst123',
        'role'    : 'Security Analyst',
        'name'    : 'SOC Analyst'
    },
    'commander': {
        'password': 'cmd123',
        'role'    : 'Commander',
        'name'    : 'Field Commander'
    },
}

# ── Session State Init ─────────────────────────────────────
if 'logged_in'      not in st.session_state:
    st.session_state.logged_in      = False
if 'username'       not in st.session_state:
    st.session_state.username       = ''
if 'role'           not in st.session_state:
    st.session_state.role           = ''
if 'name'           not in st.session_state:
    st.session_state.name           = ''
if 'login_time'     not in st.session_state:
    st.session_state.login_time     = None
if 'sim_running'    not in st.session_state:
    st.session_state.sim_running    = False
if 'alert_history'  not in st.session_state:
    st.session_state.alert_history  = []
if 'total_analysed' not in st.session_state:
    st.session_state.total_analysed = 0
if 'total_threats'  not in st.session_state:
    st.session_state.total_threats  = 0
if 'event_idx'      not in st.session_state:
    st.session_state.event_idx      = 0

# ── Constants ──────────────────────────────────────────────
ATTACK_COLORS = {
    'Normal'        : '#00cc44',
    'Exploits'      : '#ff0000',
    'DoS'           : '#cc0000',
    'Reconnaissance': '#ff6699',
    'Shellcode'     : '#ff3300',
}
ATTACK_DESCRIPTIONS = {
    'Normal'        : 'Regular network traffic — no threat detected.',
    'Exploits'      : 'Attacker exploiting known software vulnerabilities.',
    'DoS'           : 'Denial of Service — overwhelming the target.',
    'Reconnaissance': 'Enemy scouting — mapping your network.',
    'Shellcode'     : 'Malicious code execution attempt.',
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
    'Exploits'      : 'Isolate affected system. Apply security patches.',
    'DoS'           : 'Activate backup channels. Block source IP.',
    'Reconnaissance': 'Increase monitoring. Prepare defences.',
    'Shellcode'     : 'Shut down affected process. Forensic analysis required.',
}
AUDIT_FILE = 'audit_log.csv'

# ── Load Models ────────────────────────────────────────────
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

# ── Audit Log ──────────────────────────────────────────────
def save_audit_log(event_idx, decision, attack_type,
                   confidence, top_feature,
                   top_value, actual_label, username):
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    correct   = (
        (decision=='THREAT' and actual_label==1) or
        (decision=='SAFE'   and actual_label==0)
    )
    new_row = pd.DataFrame([{
        'Timestamp'       : timestamp,
        'Analyst'         : username,
        'Event_Index'     : event_idx,
        'AI_Decision'     : decision,
        'Attack_Type'     : attack_type,
        'Confidence_Pct'  : round(confidence, 2),
        'Top_SHAP_Feature': top_feature,
        'Top_SHAP_Value'  : round(top_value, 4),
        'Actual_Label'    : 'THREAT' if actual_label==1
                            else 'SAFE',
        'Correct'         : correct,
        'Severity'        : ATTACK_SEVERITY.get(
                            attack_type, 'Unknown')
    }])
    if os.path.exists(AUDIT_FILE):
        existing = pd.read_csv(AUDIT_FILE)
        updated  = pd.concat([existing, new_row],
                              ignore_index=True)
    else:
        updated = new_row
    updated.to_csv(AUDIT_FILE, index=False)
    return timestamp

def load_audit_log():
    if os.path.exists(AUDIT_FILE):
        return pd.read_csv(AUDIT_FILE)
    return pd.DataFrame()

# ══════════════════════════════════════════════════════════
# LOGIN PAGE
# ══════════════════════════════════════════════════════════
def show_login():
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.markdown("""
        <div style='background:linear-gradient(135deg,
                    #0d1117,#1a2332,#0d2137);
                    padding:40px; border-radius:16px;
                    border:2px solid #00d4ff;
                    margin-top:50px;
                    text-align:center;'>
            <h1 style='color:#00d4ff; font-size:2rem;
                       margin:0;'>
                🛡️ XAI DEFENCE
            </h1>
            <h3 style='color:#8b9ab0; margin:8px 0 0;
                       font-size:1rem;'>
                Threat Intelligence System
            </h3>
            <p style='color:#555; margin:4px 0 20px;
                      font-size:0.85rem;'>
                Security Operations Centre — v4.0
            </p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        with st.form("login_form"):
            st.markdown("### 🔐 Secure Login")
            username = st.text_input(
                "Username",
                placeholder="Enter your username"
            )
            password = st.text_input(
                "Password",
                type="password",
                placeholder="Enter your password"
            )
            submitted = st.form_submit_button(
                "🔓 Login",
                use_container_width=True
            )

            if submitted:
                if username in USERS and \
                   USERS[username]['password'] == password:
                    st.session_state.logged_in  = True
                    st.session_state.username   = username
                    st.session_state.role       = \
                        USERS[username]['role']
                    st.session_state.name       = \
                        USERS[username]['name']
                    st.session_state.login_time = \
                        datetime.now().strftime(
                            '%Y-%m-%d %H:%M:%S')
                    st.success(
                        f"✅ Welcome, "
                        f"{USERS[username]['name']}!")
                    time.sleep(1)
                    st.rerun()
                else:
                    st.error(
                        "❌ Invalid username or password."
                    )

        st.markdown("""
        <div style='background:#1a2332; padding:15px;
                    border-radius:8px; margin-top:15px;'>
            <p style='color:#8b9ab0; margin:0;
                      font-size:0.85rem;
                      text-align:center;'>
                <b style='color:#00d4ff;'>
                Demo Credentials:</b><br>
                admin / admin123 &nbsp;|&nbsp;
                analyst / analyst123 &nbsp;|&nbsp;
                commander / cmd123
            </p>
        </div>
        """, unsafe_allow_html=True)

        # Role access summary
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("""
        <div style='background:#0d1117; padding:15px;
                    border-radius:8px;
                    border:1px solid #333;'>
            <p style='color:#00d4ff; margin:0 0 8px;
                      font-weight:bold;'>
                Role Access Summary:
            </p>
            <p style='color:#8b9ab0; margin:2px 0;
                      font-size:0.82rem;'>
                🎖️ <b style='color:#fff;'>Commander</b>
                — Threat decisions, SHAP+LIME,
                Risk score, PDF reports
            </p>
            <p style='color:#8b9ab0; margin:2px 0;
                      font-size:0.82rem;'>
                🔍 <b style='color:#fff;'>Analyst</b>
                — Everything + Simulation,
                Audit log, Raw data
            </p>
            <p style='color:#8b9ab0; margin:2px 0;
                      font-size:0.82rem;'>
                ⚙️ <b style='color:#fff;'>Admin</b>
                — Full access + System control
            </p>
        </div>
        """, unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════
# MAIN DASHBOARD
# ══════════════════════════════════════════════════════════
def show_dashboard():
    (model_binary, model_mc, target_enc,
     feature_names, X_test, y_test) = load_all()
    shap_exp, lime_exp = load_explainers(
        model_binary, X_test, feature_names)

    role = st.session_state.role

    # ── Header ─────────────────────────────────────────────
    h1, h2 = st.columns([3, 1])
    with h1:
        st.markdown("""
        <div style='background:linear-gradient(135deg,
                    #0d1117,#1a2332,#0d2137);
                    padding:20px; border-radius:12px;
                    border-left:6px solid #00d4ff;
                    margin-bottom:20px;'>
            <h1 style='color:#00d4ff; margin:0;
                       font-size:1.8rem;'>
                🛡️ XAI Defence — Security Operations Centre
            </h1>
            <p style='color:#8b9ab0; margin:6px 0 0;'>
                Real-Time Threat Intelligence &nbsp;|&nbsp;
                Explainable AI &nbsp;|&nbsp;
                SHAP + LIME &nbsp;|&nbsp;
                Role-Based Access Control
            </p>
        </div>
        """, unsafe_allow_html=True)

    with h2:
        role_icon = {
            'Administrator'  : '⚙️',
            'Security Analyst': '🔍',
            'Commander'      : '🎖️'
        }.get(role, '👤')

        st.markdown(f"""
        <div style='background:#1a2332; padding:15px;
                    border-radius:12px;
                    margin-bottom:20px;
                    border:1px solid #00d4ff;
                    text-align:center;'>
            <p style='color:#00d4ff; margin:0;
                      font-size:1rem; font-weight:bold;'>
                {role_icon} {st.session_state.name}
            </p>
            <p style='color:#8b9ab0; margin:3px 0;
                      font-size:0.85rem;'>
                {role}
            </p>
            <p style='color:#555; margin:3px 0;
                      font-size:0.75rem;'>
                🕐 {st.session_state.login_time}
            </p>
        </div>
        """, unsafe_allow_html=True)
        if st.button("🚪 Logout",
                     use_container_width=True):
            for key in list(st.session_state.keys()):
                del st.session_state[key]
            st.rerun()

    # ── Sidebar ────────────────────────────────────────────
    st.sidebar.title("⚙️ SOC Control Panel")
    st.sidebar.markdown(f"""
    <div style='background:#1a2332; padding:10px;
                border-radius:8px; margin-bottom:10px;'>
        <p style='color:#00d4ff; margin:0;
                  font-size:0.85rem; font-weight:bold;'>
            {role_icon} {st.session_state.name}
        </p>
        <p style='color:#8b9ab0; margin:2px 0;
                  font-size:0.8rem;'>
            {role}
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.sidebar.markdown("---")

    # Role-based mode access
    if role == 'Commander':
        available_modes = ["🔍 Manual Analysis"]
        st.sidebar.info(
            "🎖️ Commander access:\n"
            "Manual Analysis mode"
        )
    else:
        available_modes = [
            "🔍 Manual Analysis",
            "⚡ Real-Time Simulation",
            "📋 Audit Log Viewer"
        ]

    mode = st.sidebar.radio(
        "Operating Mode:", available_modes)

    st.sidebar.markdown("---")
    st.sidebar.subheader("🎚️ Alert Threshold")

    if role in ['Security Analyst', 'Administrator']:
        threshold = st.sidebar.slider(
            "Min confidence for alert (%)",
            min_value=50, max_value=99,
            value=70, step=5
        )
    else:
        threshold = 70
        st.sidebar.markdown(
            f"**Alert threshold: {threshold}%**")
        st.sidebar.caption(
            "Contact your analyst to adjust"
        )

    st.sidebar.markdown("---")
    st.sidebar.subheader("🔬 Display Options")

    # SHAP and LIME — ALL roles
    show_shap = st.sidebar.checkbox(
        "SHAP Explanation", True)
    show_lime = st.sidebar.checkbox(
        "LIME Explanation", True)

    # Raw features — Analyst and Admin only
    if role in ['Security Analyst', 'Administrator']:
        show_raw   = st.sidebar.checkbox(
            "Raw Features", False)
        n_features = st.sidebar.slider(
            "Features to show", 5, 20, 10)
    else:
        show_raw   = False
        n_features = 10

    # ── Live Stats ─────────────────────────────────────────
    audit_df      = load_audit_log()
    total_logged  = len(audit_df)
    threat_logged = int(
        (audit_df['AI_Decision']=='THREAT').sum()
    ) if total_logged > 0 else 0
    correct_logged = int(
        audit_df['Correct'].sum()
    ) if total_logged > 0 else 0
    acc_logged = (
        correct_logged/total_logged*100
    ) if total_logged > 0 else 0

    s1,s2,s3,s4,s5 = st.columns(5)
    s1.metric("📡 Events Logged",   f"{total_logged:,}")
    s2.metric("⚠️ Threats Found",   f"{threat_logged:,}")
    s3.metric("✅ Safe Events",
              f"{total_logged-threat_logged:,}")
    s4.metric("🎯 Live Accuracy",   f"{acc_logged:.1f}%")
    s5.metric("🚨 Threshold",       f"{threshold}%")

    st.markdown("---")

    # ══════════════════════════════════════════════════════
    # MODE 1 — MANUAL ANALYSIS
    # ══════════════════════════════════════════════════════
    if mode == "🔍 Manual Analysis":
        st.markdown("## 🔍 Manual Event Analysis")

        ca, cb, cc = st.columns([2,1,1])
        with ca:
            event_idx = st.number_input(
                f"Event Index (0 to {len(X_test)-1})",
                min_value=0,
                max_value=len(X_test)-1,
                value=st.session_state.event_idx,
                step=1
            )
            st.session_state.event_idx = event_idx

        with cb:
            if st.button("🎲 Random Threat",
                         use_container_width=True):
                idx = y_test[
                    y_test['label']==1].index.tolist()
                st.session_state.event_idx = int(
                    np.random.choice(idx))
                st.rerun()

        with cc:
            if st.button("✅ Random Safe",
                         use_container_width=True):
                idx = y_test[
                    y_test['label']==0].index.tolist()
                st.session_state.event_idx = int(
                    np.random.choice(idx))
                st.rerun()

        cd, ce = st.columns([2,1])
        with cd:
            sel_type = st.selectbox(
                "Filter by attack type:",
                ["Any"] + list(target_enc.classes_)
            )
        with ce:
            if sel_type != "Any" and st.button(
                    "🔍 Find", use_container_width=True):
                matching = y_test[
                    y_test['attack_cat']==sel_type
                ].index.tolist()
                if matching:
                    st.session_state.event_idx = int(
                        np.random.choice(matching))
                    st.rerun()

        st.markdown("---")

        # Analyse event
        event_idx    = st.session_state.event_idx
        row          = X_test.iloc[event_idx]
        actual_label = int(y_test.iloc[event_idx]['label'])

        proba_bin   = model_binary.predict_proba(
            [row.values])[0]
        pred_binary = int(proba_bin[1] > 0.5)
        threat_pct  = proba_bin[1] * 100
        safe_pct    = proba_bin[0] * 100

        proba_mc     = model_mc.predict_proba(
            [row.values])[0]
        pred_mc_idx  = np.argmax(proba_mc)
        pred_mc_name = target_enc.classes_[pred_mc_idx]
        pred_mc_conf = proba_mc[pred_mc_idx] * 100

        shap_vals        = shap_exp.shap_values(
            row.values.reshape(1,-1))[0]
        top_shap_idx     = np.argmax(np.abs(shap_vals))
        top_shap_feature = feature_names[top_shap_idx]
        top_shap_value   = shap_vals[top_shap_idx]

        # Risk Score
        risk_score = int(threat_pct)
        if risk_score >= 85:
            risk_color = '#ff0000'
            risk_label = 'CRITICAL'
        elif risk_score >= 60:
            risk_color = '#ff6600'
            risk_label = 'HIGH'
        elif risk_score >= 30:
            risk_color = '#ffaa00'
            risk_label = 'MEDIUM'
        else:
            risk_color = '#00cc44'
            risk_label = 'LOW'

        # Alert banner
        alert_triggered = (pred_binary==1 and
                           threat_pct >= threshold)
        if alert_triggered:
            st.markdown(f"""
            <div style='background:linear-gradient(
                        90deg,#3d0000,#1a0000);
                        border:3px solid #ff0000;
                        border-radius:10px;
                        padding:15px; margin-bottom:15px;
                        text-align:center;'>
                <h2 style='color:#ff4444; margin:0;'>
                    🚨 HIGH CONFIDENCE THREAT ALERT 🚨
                </h2>
                <p style='color:#ff9999; margin:5px 0 0;'>
                    Type: <b>{pred_mc_name}</b>
                    &nbsp;|&nbsp;
                    Confidence: <b>{threat_pct:.1f}%</b>
                    &nbsp;|&nbsp;
                    Risk: <b>{risk_label}</b>
                    &nbsp;|&nbsp;
                    {ATTACK_SEVERITY.get(pred_mc_name,'')}
                </p>
            </div>
            """, unsafe_allow_html=True)
        elif pred_binary == 1:
            st.markdown(f"""
            <div style='background:linear-gradient(
                        90deg,#2d1500,#1a0e00);
                        border:2px solid #ff9900;
                        border-radius:10px;
                        padding:12px; margin-bottom:15px;
                        text-align:center;'>
                <h3 style='color:#ffaa00; margin:0;'>
                    ⚠️ THREAT DETECTED
                    (Below {threshold}% threshold)
                </h3>
                <p style='color:#ffcc88; margin:3px 0 0;'>
                    Type: <b>{pred_mc_name}</b>
                    &nbsp;|&nbsp;
                    Confidence: <b>{threat_pct:.1f}%</b>
                </p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div style='background:linear-gradient(
                        90deg,#003d00,#001a00);
                        border:2px solid #00cc44;
                        border-radius:10px;
                        padding:12px; margin-bottom:15px;
                        text-align:center;'>
                <h3 style='color:#00cc44; margin:0;'>
                    ✅ SAFE — NO THREAT DETECTED
                </h3>
                <p style='color:#99ff99; margin:3px 0 0;'>
                    Normal Traffic &nbsp;|&nbsp;
                    Safe Confidence:
                    <b>{safe_pct:.1f}%</b>
                </p>
            </div>
            """, unsafe_allow_html=True)

        # Metrics
        m1,m2,m3,m4,m5,m6 = st.columns(6)
        m1.metric("Decision",
                  "⚠️ THREAT" if pred_binary==1
                  else "✅ SAFE")
        m2.metric("Threat Confidence",
                  f"{threat_pct:.1f}%")
        m3.metric("Attack Type", pred_mc_name)
        m4.metric("Type Confidence",
                  f"{pred_mc_conf:.1f}%")
        m5.metric("Risk Score",
                  f"{risk_score}/100",
                  delta=risk_label)
        m6.metric("Actual Label",
                  "⚠️ THREAT" if actual_label==1
                  else "✅ SAFE")

        # Risk gauge
        st.markdown("### 🎯 Risk Score")
        st.markdown(f"""
        <div style='background:#1a2332;
                    border-radius:10px; padding:15px;
                    margin-bottom:15px;'>
            <div style='display:flex;
                        align-items:center; gap:15px;'>
                <div style='font-size:2.5rem;
                            font-weight:bold;
                            color:{risk_color};
                            min-width:80px;'>
                    {risk_score}
                </div>
                <div style='flex:1;'>
                    <div style='background:#333;
                                border-radius:10px;
                                height:25px;
                                overflow:hidden;'>
                        <div style='width:{risk_score}%;
                                    height:100%;
                                    background:{risk_color};
                                    border-radius:10px;'>
                        </div>
                    </div>
                    <div style='display:flex;
                                justify-content:space-between;
                                margin-top:4px;'>
                        <span style='color:#00cc44;
                                     font-size:0.8rem;'>
                            0 — Safe
                        </span>
                        <span style='color:#ffaa00;
                                     font-size:0.8rem;'>
                            50 — Medium
                        </span>
                        <span style='color:#ff0000;
                                     font-size:0.8rem;'>
                            100 — Critical
                        </span>
                    </div>
                </div>
                <div style='background:{risk_color}22;
                            border:2px solid {risk_color};
                            border-radius:8px;
                            padding:8px 15px;
                            color:{risk_color};
                            font-weight:bold;
                            font-size:1.1rem;'>
                    {risk_label}
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Attack Intelligence
        if pred_binary == 1:
            st.markdown("### 🎯 Attack Intelligence")
            a1,a2,a3 = st.columns([1,2,2])
            color = ATTACK_COLORS.get(
                pred_mc_name, '#ff6600')

            with a1:
                st.markdown(f"""
                <div style='background:{color}22;
                            border:2px solid {color};
                            border-radius:10px;
                            padding:15px;
                            text-align:center;'>
                    <h2 style='color:{color}; margin:0;'>
                        {pred_mc_name}
                    </h2>
                    <p style='color:white; margin:5px 0;'>
                        {ATTACK_SEVERITY.get(
                         pred_mc_name,'')}
                    </p>
                    <p style='color:#ccc;
                              font-size:0.85rem;'>
                        {pred_mc_conf:.1f}% confident
                    </p>
                </div>
                """, unsafe_allow_html=True)

            with a2:
                st.markdown(f"""
                <div style='background:#1a2332;
                            border-radius:10px;
                            padding:15px;'>
                    <h4 style='color:#00d4ff;
                               margin:0 0 8px;'>
                        🔍 What is {pred_mc_name}?
                    </h4>
                    <p style='color:#ccc; margin:0;'>
                        {ATTACK_DESCRIPTIONS.get(
                         pred_mc_name,'')}
                    </p>
                </div>
                """, unsafe_allow_html=True)

            with a3:
                st.markdown(f"""
                <div style='background:#1a1a2e;
                            border-left:4px solid #ff4444;
                            border-radius:10px;
                            padding:15px;'>
                    <h4 style='color:#ff4444;
                               margin:0 0 8px;'>
                        ⚡ Recommended Action
                    </h4>
                    <p style='color:#ccc; margin:0;'>
                        {ATTACK_ACTION.get(
                         pred_mc_name,'')}
                    </p>
                </div>
                """, unsafe_allow_html=True)

            # Probability chart
            st.markdown("#### 📊 Attack Probabilities")
            prob_df = pd.DataFrame({
                'Attack': target_enc.classes_,
                'Prob'  : proba_mc * 100
            }).sort_values('Prob', ascending=True)

            fig_p, ax_p = plt.subplots(figsize=(10,3))
            colors_p = [ATTACK_COLORS.get(n,'#666')
                        for n in prob_df['Attack']]
            ax_p.barh(prob_df['Attack'],
                      prob_df['Prob'],
                      color=colors_p,
                      edgecolor='white', linewidth=0.5)
            for i,v in enumerate(prob_df['Prob']):
                ax_p.text(v+0.3, i, f'{v:.1f}%',
                          va='center', color='white',
                          fontsize=9)
            ax_p.set_xlabel('Probability (%)',
                             color='white', fontsize=10)
            ax_p.set_title(
                'AI Confidence per Attack Type',
                color='white', fontsize=11,
                fontweight='bold')
            ax_p.tick_params(colors='white')
            ax_p.set_facecolor('#0d1117')
            fig_p.patch.set_facecolor('#0d1117')
            for sp in ax_p.spines.values():
                sp.set_edgecolor('#333')
            plt.tight_layout()
            st.pyplot(fig_p)
            plt.close()

        st.markdown("---")

        # Confidence bars
        st.markdown("### 🎯 Binary Confidence")
        bc1,bc2 = st.columns(2)
        with bc1:
            st.markdown(f"**✅ Safe: {safe_pct:.1f}%**")
            st.progress(float(proba_bin[0]))
        with bc2:
            st.markdown(
                f"**⚠️ Threat: {threat_pct:.1f}%**")
            st.progress(float(proba_bin[1]))

        st.markdown("---")

        # SHAP — ALL roles can see this
        if show_shap:
            st.markdown(
                "### 🔍 SHAP — Why This Decision?")

            # SHAP vs LIME agreement
            lime_quick = lime_exp.explain_instance(
                data_row     = row.values,
                predict_fn   = model_binary.predict_proba,
                num_features = 10,
                num_samples  = 300
            )
            shap_dir   = 'THREAT' \
                         if top_shap_value > 0 else 'SAFE'
            lime_items = lime_quick.as_list()
            agree_pct  = sum(
                1 for _,v in lime_items
                if (v>0)==(top_shap_value>0)
            ) / len(lime_items) * 100
            lime_dir   = 'THREAT' \
                         if lime_items[0][1]>0 else 'SAFE'

            ag1,ag2,ag3 = st.columns(3)
            ag1.metric("SHAP Top Feature",
                       top_shap_feature)
            ag2.metric("SHAP Direction", shap_dir)
            ag3.metric(
                "SHAP vs LIME Agreement",
                f"{agree_pct:.0f}%",
                delta="✅ High" if agree_pct>=70
                       else "⚠️ Low"
            )

            if agree_pct < 70:
                st.warning(
                    f"⚠️ SHAP and LIME only agree "
                    f"{agree_pct:.0f}% — explanation "
                    f"is uncertain. Manual review "
                    f"recommended before taking action."
                )
            else:
                st.success(
                    f"✅ SHAP and LIME agree "
                    f"{agree_pct:.0f}% — explanation "
                    f"is reliable and trustworthy."
                )

            shap_df = pd.DataFrame({
                'Feature': feature_names,
                'Value'  : row.values,
                'SHAP'   : shap_vals
            })
            shap_df['Abs'] = shap_df['SHAP'].abs()
            shap_df = shap_df.sort_values(
                'Abs', ascending=False).head(n_features)

            fig_s, ax_s = plt.subplots(figsize=(10,6))
            colors_s = ['#ff4444' if x>0 else '#4488ff'
                        for x in shap_df['SHAP']]
            ax_s.barh(shap_df['Feature'],
                      shap_df['SHAP'],
                      color=colors_s,
                      edgecolor='white', linewidth=0.5)
            ax_s.axvline(x=0, color='white',
                          linewidth=1.5)
            ax_s.set_xlabel('SHAP Value',
                             color='white', fontsize=11)
            ax_s.set_title(
                f'SHAP — Why '
                f'{"⚠️ THREAT" if pred_binary==1 else "✅ SAFE"}'
                f' ({max(threat_pct,safe_pct):.1f}%)',
                color='white', fontsize=12,
                fontweight='bold')
            ax_s.tick_params(colors='white')
            ax_s.set_facecolor('#0d1117')
            fig_s.patch.set_facecolor('#0d1117')
            for sp in ax_s.spines.values():
                sp.set_edgecolor('#333')
            plt.tight_layout()
            st.pyplot(fig_s)
            plt.close()

            with st.expander("📋 SHAP Values Table"):
                disp = shap_df[
                    ['Feature','Value','SHAP']].copy()
                disp['Direction'] = disp['SHAP'].apply(
                    lambda x: '⚠️→THREAT'
                    if x>0 else '✅→SAFE')
                disp['SHAP']  = disp['SHAP'].round(4)
                disp['Value'] = disp['Value'].round(4)
                st.dataframe(disp,
                             use_container_width=True)

        st.markdown("---")

        # LIME — ALL roles can see this
        if show_lime:
            st.markdown(
                "### 🔬 LIME — Simple Decision Rules")
            with st.spinner("Computing LIME..."):
                lime_full = lime_exp.explain_instance(
                    data_row     = row.values,
                    predict_fn   = model_binary.predict_proba,
                    num_features = n_features,
                    num_samples  = 500
                )
            lime_df = pd.DataFrame(
                lime_full.as_list(),
                columns=['Rule','Impact'])
            lime_df = lime_df.sort_values(
                'Impact', key=abs, ascending=True)

            fig_l, ax_l = plt.subplots(figsize=(10,6))
            colors_l = ['#ff4444' if x>0 else '#4488ff'
                        for x in lime_df['Impact']]
            ax_l.barh(lime_df['Rule'],
                      lime_df['Impact'],
                      color=colors_l,
                      edgecolor='white', linewidth=0.5)
            ax_l.axvline(x=0, color='white',
                          linewidth=1.5)
            ax_l.set_xlabel('LIME Impact',
                             color='white', fontsize=11)
            ax_l.set_title(
                'LIME — Rules Behind This Decision',
                color='white', fontsize=12,
                fontweight='bold')
            ax_l.tick_params(colors='white', labelsize=8)
            ax_l.set_facecolor('#0d1117')
            fig_l.patch.set_facecolor('#0d1117')
            for sp in ax_l.spines.values():
                sp.set_edgecolor('#333')
            plt.tight_layout()
            st.pyplot(fig_l)
            plt.close()

            with st.expander("📋 LIME Rules Table"):
                lime_df['Direction'] = lime_df[
                    'Impact'].apply(
                    lambda x: '⚠️→THREAT'
                    if x>0 else '✅→SAFE')
                lime_df['Impact'] = \
                    lime_df['Impact'].round(4)
                st.dataframe(lime_df,
                             use_container_width=True)

        # Raw features — Analyst & Admin only
        if show_raw:
            st.markdown("### 📡 Raw Feature Values")
            st.dataframe(pd.DataFrame({
                'Feature': feature_names,
                'Value'  : row.values
            }), use_container_width=True)

        st.markdown("---")

        # Actions
        st.markdown("### 📋 Actions")
        ac1, ac2 = st.columns(2)

        with ac1:
            if role in ['Security Analyst',
                        'Administrator']:
                if st.button("💾 Save to Audit Log",
                             use_container_width=True):
                    ts = save_audit_log(
                        event_idx,
                        'THREAT' if pred_binary==1
                        else 'SAFE',
                        pred_mc_name,
                        max(threat_pct, safe_pct),
                        top_shap_feature,
                        top_shap_value,
                        actual_label,
                        st.session_state.username
                    )
                    st.success(f"✅ Saved at {ts}")
            else:
                st.info(
                    "💡 Contact your SOC Analyst "
                    "to save this decision to "
                    "the audit log."
                )

        with ac2:
            if st.button("📄 Generate PDF Report",
                         use_container_width=True):
                with st.spinner(
                    "Generating PDF... "
                    "(30-60 seconds)"):
                    try:
                        from report_generator import \
                            generate_pdf_report
                        out = (f'report_event'
                               f'{event_idx}.pdf')
                        generate_pdf_report(
                            event_idx, out)
                        with open(out, 'rb') as f:
                            pdf_bytes = f.read()
                        st.download_button(
                            label = "⬇️ Download PDF",
                            data  = pdf_bytes,
                            file_name = out,
                            mime = "application/pdf",
                            use_container_width=True
                        )
                        st.success("✅ PDF ready!")
                    except Exception as e:
                        st.error(f"Error: {e}")

    # ══════════════════════════════════════════════════════
    # MODE 2 — REAL TIME SIMULATION
    # ══════════════════════════════════════════════════════
    elif mode == "⚡ Real-Time Simulation":
        st.markdown("## ⚡ Real-Time Threat Monitoring")
        st.markdown(
            "Events stream automatically, simulating "
            "a live Security Operations Centre."
        )

        ctrl1,ctrl2,ctrl3 = st.columns(3)
        with ctrl1:
            sim_speed = st.selectbox(
                "Speed:",
                ["Slow (3s)","Normal (2s)","Fast (1s)"],
                index=1
            )
            delay = {
                "Slow (3s)" : 3,
                "Normal (2s)": 2,
                "Fast (1s)" : 1
            }[sim_speed]
        with ctrl2:
            if st.button("▶️ Start",
                         use_container_width=True):
                st.session_state.sim_running = True
        with ctrl3:
            if st.button("⏹️ Stop",
                         use_container_width=True):
                st.session_state.sim_running = False

        st.markdown("---")

        banner_area  = st.empty()
        metrics_area = st.empty()
        chart_area   = st.empty()
        table_area   = st.empty()

        if st.session_state.sim_running:
            idx      = np.random.randint(0, len(X_test))
            row_sim  = X_test.iloc[idx]
            actual_s = int(y_test.iloc[idx]['label'])
            proba_s  = model_binary.predict_proba(
                [row_sim.values])[0]
            pred_s   = int(proba_s[1] > 0.5)
            threat_s = proba_s[1] * 100
            safe_s   = proba_s[0] * 100
            proba_mc_s = model_mc.predict_proba(
                [row_sim.values])[0]
            pred_mc_s  = target_enc.classes_[
                np.argmax(proba_mc_s)]

            st.session_state.total_analysed += 1
            if pred_s == 1:
                st.session_state.total_threats += 1

            st.session_state.alert_history.append({
                'idx'       : idx,
                'decision'  : 'THREAT' if pred_s==1
                              else 'SAFE',
                'type'      : pred_mc_s,
                'confidence': threat_s,
                'timestamp' : datetime.now().strftime(
                              '%H:%M:%S')
            })
            if len(st.session_state.alert_history) > 20:
                st.session_state.alert_history = \
                    st.session_state.alert_history[-20:]

            # Auto save
            shap_sim  = shap_exp.shap_values(
                row_sim.values.reshape(1,-1))[0]
            top_s_idx = np.argmax(np.abs(shap_sim))
            save_audit_log(
                idx,
                'THREAT' if pred_s==1 else 'SAFE',
                pred_mc_s,
                max(threat_s, safe_s),
                feature_names[top_s_idx],
                shap_sim[top_s_idx],
                actual_s,
                st.session_state.username
            )

            if pred_s==1 and threat_s>=threshold:
                banner_area.markdown(f"""
                <div style='background:linear-gradient(
                            90deg,#3d0000,#1a0000);
                            border:3px solid #ff0000;
                            border-radius:10px;
                            padding:15px;
                            text-align:center;'>
                    <h2 style='color:#ff4444; margin:0;'>
                        🚨 {pred_mc_s} DETECTED 🚨
                    </h2>
                    <p style='color:#ff9999;
                              margin:5px 0 0;'>
                        Event #{idx} &nbsp;|&nbsp;
                        {threat_s:.1f}% &nbsp;|&nbsp;
                        {ATTACK_ACTION.get(pred_mc_s,'')}
                    </p>
                </div>
                """, unsafe_allow_html=True)
            else:
                banner_area.markdown(f"""
                <div style='background:linear-gradient(
                            90deg,#003d00,#001a00);
                            border:2px solid #00cc44;
                            border-radius:10px;
                            padding:10px;
                            text-align:center;'>
                    <h3 style='color:#00cc44; margin:0;'>
                        ✅ Event #{idx} — SAFE
                        ({safe_s:.1f}%)
                    </h3>
                </div>
                """, unsafe_allow_html=True)

            with metrics_area.container():
                lm1,lm2,lm3,lm4 = st.columns(4)
                lm1.metric("Processed",
                           st.session_state.total_analysed)
                lm2.metric("Threats",
                           st.session_state.total_threats)
                lm3.metric("Safe",
                           st.session_state.total_analysed
                           - st.session_state.total_threats)
                rate = (
                    st.session_state.total_threats /
                    st.session_state.total_analysed * 100
                ) if st.session_state.total_analysed>0 \
                  else 0
                lm4.metric("Threat Rate", f"{rate:.1f}%")

            if len(st.session_state.alert_history) > 1:
                hist_df = pd.DataFrame(
                    st.session_state.alert_history)
                fig_t, ax_t = plt.subplots(
                    figsize=(12,3))
                colors_t = [
                    '#ff4444' if d=='THREAT'
                    else '#00cc44'
                    for d in hist_df['decision']
                ]
                ax_t.bar(range(len(hist_df)),
                         hist_df['confidence'],
                         color=colors_t,
                         edgecolor='white', linewidth=0.3)
                ax_t.axhline(
                    y=threshold, color='yellow',
                    linewidth=2, linestyle='--',
                    label=f'Threshold ({threshold}%)')
                ax_t.set_ylim(0, 100)
                ax_t.set_xlabel('Events', color='white')
                ax_t.set_ylabel('Confidence %',
                                 color='white')
                ax_t.set_title(
                    'Live Threat Stream — '
                    'Red=Threat | Green=Safe',
                    color='white', fontsize=10,
                    fontweight='bold')
                ax_t.tick_params(colors='white')
                ax_t.set_facecolor('#0d1117')
                fig_t.patch.set_facecolor('#0d1117')
                for sp in ax_t.spines.values():
                    sp.set_edgecolor('#333')
                ax_t.legend(facecolor='#1a2332',
                             labelcolor='white',
                             fontsize=8)
                plt.tight_layout()
                chart_area.pyplot(fig_t)
                plt.close()

            with table_area.container():
                st.markdown("#### 📋 Recent Events")
                show_h = pd.DataFrame(
                    st.session_state.alert_history[::-1]
                )[['timestamp','idx','decision',
                   'type','confidence']]
                show_h.columns = [
                    'Time','Event','Decision',
                    'Type','Confidence%']
                show_h['Confidence%'] = \
                    show_h['Confidence%'].round(1)
                st.dataframe(show_h,
                             use_container_width=True)

            time.sleep(delay)
            st.rerun()
        else:
            st.info(
                "Click ▶️ Start to begin "
                "real-time monitoring."
            )

    # ══════════════════════════════════════════════════════
    # MODE 3 — AUDIT LOG
    # ══════════════════════════════════════════════════════
    elif mode == "📋 Audit Log Viewer":
        st.markdown("## 📋 Decision Audit Log")

        audit_data = load_audit_log()

        if len(audit_data) == 0:
            st.warning(
                "No audit log yet. Analyse events "
                "or run simulation first."
            )
        else:
            al1,al2,al3,al4 = st.columns(4)
            total_a   = len(audit_data)
            threats_a = (
                audit_data['AI_Decision']=='THREAT'
            ).sum()
            correct_a = audit_data['Correct'].sum()
            acc_a     = correct_a/total_a*100

            al1.metric("Total Logged", f"{total_a:,}")
            al2.metric("Threats",
                       f"{int(threats_a):,}")
            al3.metric("Correct",
                       f"{int(correct_a):,}")
            al4.metric("Log Accuracy",
                       f"{acc_a:.1f}%")

            st.markdown("---")

            type_counts = audit_data[
                audit_data['AI_Decision']=='THREAT'
            ]['Attack_Type'].value_counts()

            if len(type_counts) > 0:
                fig_a, ax_a = plt.subplots(
                    figsize=(8,4))
                colors_a = [
                    ATTACK_COLORS.get(n,'#666')
                    for n in type_counts.index]
                ax_a.bar(type_counts.index,
                         type_counts.values,
                         color=colors_a,
                         edgecolor='white',
                         linewidth=0.5)
                ax_a.set_ylabel('Count', color='white')
                ax_a.set_title(
                    'Threats by Type',
                    color='white', fontweight='bold')
                ax_a.tick_params(colors='white')
                ax_a.set_facecolor('#0d1117')
                fig_a.patch.set_facecolor('#0d1117')
                for sp in ax_a.spines.values():
                    sp.set_edgecolor('#333')
                plt.tight_layout()
                st.pyplot(fig_a)
                plt.close()

            st.markdown("---")
            st.markdown("### 📋 Full Log")

            fa1,fa2 = st.columns(2)
            with fa1:
                filter_dec = st.selectbox(
                    "Filter by Decision:",
                    ["All","THREAT","SAFE"])
            with fa2:
                filter_cor = st.selectbox(
                    "Filter by Correctness:",
                    ["All","Correct Only","Wrong Only"])

            disp_audit = audit_data.copy()
            if filter_dec != "All":
                disp_audit = disp_audit[
                    disp_audit['AI_Decision']==filter_dec]
            if filter_cor == "Correct Only":
                disp_audit = disp_audit[
                    disp_audit['Correct']==True]
            elif filter_cor == "Wrong Only":
                disp_audit = disp_audit[
                    disp_audit['Correct']==False]

            st.dataframe(
                disp_audit.sort_index(ascending=False),
                use_container_width=True)

            csv_data = audit_data.to_csv(index=False)
            st.download_button(
                label     = "⬇️ Download Audit Log CSV",
                data      = csv_data,
                file_name = "xai_defence_audit_log.csv",
                mime      = "text/csv",
                use_container_width=True)

            # Clear — Admin only
            if role == 'Administrator':
                if st.button("🗑️ Clear Audit Log",
                             use_container_width=True):
                    if os.path.exists(AUDIT_FILE):
                        os.remove(AUDIT_FILE)
                    st.success("✅ Audit log cleared!")
                    st.rerun()
            else:
                st.info(
                    "🔒 Only Administrators can "
                    "clear the audit log."
                )

    # Footer
    st.markdown("---")
    st.markdown(f"""
    <div style='text-align:center;
                color:#8b9ab0; padding:8px;'>
        🛡️ XAI Defence SOC v4 &nbsp;|&nbsp;
        {role_icon} {st.session_state.name}
        ({role}) &nbsp;|&nbsp;
        Session: {st.session_state.login_time}
    </div>
    """, unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════
# ENTRY POINT
# ══════════════════════════════════════════════════════════
if not st.session_state.logged_in:
    show_login()
else:
    show_dashboard()