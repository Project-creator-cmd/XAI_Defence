# ============================================================
# Level 3 — PDF Report Generator (FINAL FIXED VERSION)
# Generates a professional threat analysis report
# ============================================================

import pandas as pd
import numpy as np
import pickle
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import shap
from lime.lime_tabular import LimeTabularExplainer
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch, cm
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer,
                                 Table, TableStyle, Image, HRFlowable,
                                 PageBreak)
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
from datetime import datetime
import os
import warnings
warnings.filterwarnings('ignore')

# ── Attack Info ────────────────────────────────────────────
ATTACK_DESCRIPTIONS = {
    'Normal'        : 'Regular network traffic — no threat detected.',
    'Exploits'      : 'Attacker exploiting known software vulnerabilities to gain unauthorized access.',
    'DoS'           : 'Denial of Service attack — overwhelming the target system to jam communication.',
    'Reconnaissance': 'Enemy scouting activity — mapping the network before a larger attack.',
    'Shellcode'     : 'Malicious code execution attempt — attacker trying to take control of a system.',
}

ATTACK_SEVERITY = {
    'Normal'        : 'No Threat',
    'Exploits'      : 'HIGH',
    'DoS'           : 'CRITICAL',
    'Reconnaissance': 'MEDIUM',
    'Shellcode'     : 'HIGH',
}

ATTACK_ACTION = {
    'Normal'        : 'No action required. Continue monitoring.',
    'Exploits'      : 'Isolate affected system immediately. Apply security patches.',
    'DoS'           : 'Activate backup communication channels. Block source IP.',
    'Reconnaissance': 'Increase monitoring. Prepare defences for follow-up attack.',
    'Shellcode'     : 'Shut down affected process immediately. Forensic analysis required.',
}

# ── Load Models ────────────────────────────────────────────
print("Loading models and data...")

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

shap_exp = shap.TreeExplainer(model_binary)
lime_exp = LimeTabularExplainer(
    training_data = X_test.values,
    feature_names = feature_names,
    class_names   = ['Safe', 'Threat'],
    mode          = 'classification',
    random_state  = 42
)

print("✅ Models loaded!")

# ── Chart Generation ───────────────────────────────────────
def generate_shap_chart(row, shap_vals, pred_binary,
                         threat_pct, n=12):
    shap_df = pd.DataFrame({
        'Feature': feature_names,
        'SHAP'   : shap_vals
    })
    shap_df['Abs'] = shap_df['SHAP'].abs()
    shap_df = shap_df.sort_values(
        'Abs', ascending=False).head(n)

    fig, ax = plt.subplots(figsize=(8, 5))
    colors_s = ['#ff4444' if x > 0 else '#4488ff'
                for x in shap_df['SHAP']]
    ax.barh(shap_df['Feature'], shap_df['SHAP'],
            color=colors_s, edgecolor='white', linewidth=0.5)
    ax.axvline(x=0, color='white', linewidth=1.5)
    ax.set_xlabel('SHAP Value', color='white', fontsize=10)
    ax.set_title(
        f'SHAP — Why AI said '
        f'{"THREAT" if pred_binary==1 else "SAFE"} '
        f'({threat_pct:.1f}% confident)',
        color='white', fontsize=11, fontweight='bold'
    )
    ax.tick_params(colors='white')
    ax.set_facecolor('#0d1117')
    fig.patch.set_facecolor('#0d1117')
    for sp in ax.spines.values():
        sp.set_edgecolor('#333')
    plt.tight_layout()
    path = 'temp_shap_chart.png'
    plt.savefig(path, dpi=150, bbox_inches='tight',
                facecolor='#0d1117')
    plt.close()
    return path

def generate_lime_chart(lime_result):
    lime_list = lime_result.as_list()
    lime_df   = pd.DataFrame(lime_list,
                              columns=['Rule', 'Impact'])
    lime_df   = lime_df.sort_values(
        'Impact', key=abs, ascending=True)

    fig, ax = plt.subplots(figsize=(8, 5))
    colors_l = ['#ff4444' if x > 0 else '#4488ff'
                for x in lime_df['Impact']]
    ax.barh(lime_df['Rule'], lime_df['Impact'],
            color=colors_l, edgecolor='white', linewidth=0.5)
    ax.axvline(x=0, color='white', linewidth=1.5)
    ax.set_xlabel('LIME Impact Score',
                   color='white', fontsize=10)
    ax.set_title('LIME — Simple Rules Behind This Decision',
                  color='white', fontsize=11,
                  fontweight='bold')
    ax.tick_params(colors='white', labelsize=7)
    ax.set_facecolor('#0d1117')
    fig.patch.set_facecolor('#0d1117')
    for sp in ax.spines.values():
        sp.set_edgecolor('#333')
    plt.tight_layout()
    path = 'temp_lime_chart.png'
    plt.savefig(path, dpi=150, bbox_inches='tight',
                facecolor='#0d1117')
    plt.close()
    return path

def generate_prob_chart(proba_mc, target_enc):
    prob_df = pd.DataFrame({
        'Attack': target_enc.classes_,
        'Prob'  : proba_mc * 100
    }).sort_values('Prob', ascending=True)

    COLORS = {
        'Normal'        : '#00cc44',
        'Exploits'      : '#ff0000',
        'DoS'           : '#cc0000',
        'Reconnaissance': '#ff6699',
        'Shellcode'     : '#ff3300',
    }

    fig, ax = plt.subplots(figsize=(7, 3))
    colors_p = [COLORS.get(n, '#666')
                for n in prob_df['Attack']]
    ax.barh(prob_df['Attack'], prob_df['Prob'],
            color=colors_p, edgecolor='white', linewidth=0.5)
    for i, v in enumerate(prob_df['Prob']):
        ax.text(v+0.5, i, f'{v:.1f}%',
                va='center', color='white', fontsize=9)
    ax.set_xlabel('Probability (%)',
                   color='white', fontsize=10)
    ax.set_title('Attack Type Probabilities',
                  color='white', fontsize=11,
                  fontweight='bold')
    ax.tick_params(colors='white')
    ax.set_facecolor('#0d1117')
    fig.patch.set_facecolor('#0d1117')
    for sp in ax.spines.values():
        sp.set_edgecolor('#333')
    plt.tight_layout()
    path = 'temp_prob_chart.png'
    plt.savefig(path, dpi=150, bbox_inches='tight',
                facecolor='#0d1117')
    plt.close()
    return path

# ── PDF Generation ─────────────────────────────────────────
def generate_pdf_report(event_idx, output_path=None):
    print(f"\nGenerating report for Event #{event_idx}...")

    # ── Get event data ─────────────────────────────────────
    row          = X_test.iloc[event_idx]
    actual_label = int(y_test.iloc[event_idx]['label'])
    actual_cat   = y_test.iloc[event_idx]['attack_cat']

    proba_bin    = model_binary.predict_proba([row.values])[0]
    pred_binary  = int(proba_bin[1] > 0.5)
    threat_pct   = proba_bin[1] * 100
    safe_pct     = proba_bin[0] * 100

    proba_mc     = model_mc.predict_proba([row.values])[0]
    pred_mc_idx  = np.argmax(proba_mc)
    pred_mc_name = target_enc.classes_[pred_mc_idx]
    pred_mc_conf = proba_mc[pred_mc_idx] * 100

    shap_vals        = shap_exp.shap_values(
        row.values.reshape(1, -1))[0]
    shap_abs         = np.abs(shap_vals)
    top_shap_idx     = np.argmax(shap_abs)
    top_shap_feature = feature_names[top_shap_idx]
    top_shap_value   = shap_vals[top_shap_idx]

    lime_result = lime_exp.explain_instance(
        data_row     = row.values,
        predict_fn   = model_binary.predict_proba,
        num_features = 12,
        num_samples  = 500
    )

    shap_direction = 'THREAT' if top_shap_value > 0 else 'SAFE'
    lime_top       = lime_result.as_list()[0]
    lime_direction = 'THREAT' if lime_top[1] > 0 else 'SAFE'
    agree_pct      = sum(
        1 for _, v in lime_result.as_list()
        if (v > 0) == (top_shap_value > 0)
    ) / len(lime_result.as_list()) * 100

    print("  Generating charts...")
    shap_chart = generate_shap_chart(
        row, shap_vals, pred_binary, threat_pct)
    lime_chart = generate_lime_chart(lime_result)
    prob_chart = generate_prob_chart(proba_mc, target_enc)

    # ── PDF Setup ──────────────────────────────────────────
    timestamp   = datetime.now().strftime('%Y%m%d_%H%M%S')
    if output_path is None:
        output_path = f'threat_report_event{event_idx}_{timestamp}.pdf'

    doc = SimpleDocTemplate(
        output_path,
        pagesize     = A4,
        rightMargin  = 2*cm,
        leftMargin   = 2*cm,
        topMargin    = 2*cm,
        bottomMargin = 2*cm
    )

    # ── Styles ─────────────────────────────────────────────
    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        'CustomTitle',
        parent    = styles['Title'],
        fontSize  = 22,
        textColor = colors.HexColor('#00d4ff'),
        spaceAfter= 6,
        alignment = TA_CENTER,
        fontName  = 'Helvetica-Bold'
    )
    subtitle_style = ParagraphStyle(
        'Subtitle',
        parent    = styles['Normal'],
        fontSize  = 10,
        textColor = colors.HexColor('#444444'),
        spaceAfter= 4,
        alignment = TA_CENTER
    )
    heading_style = ParagraphStyle(
        'Heading',
        parent      = styles['Heading1'],
        fontSize    = 14,
        textColor   = colors.HexColor('#00d4ff'),
        spaceBefore = 16,
        spaceAfter  = 8,
        fontName    = 'Helvetica-Bold'
    )
    subheading_style = ParagraphStyle(
        'SubHeading',
        parent      = styles['Heading2'],
        fontSize    = 11,
        textColor   = colors.HexColor('#1a2332'),
        spaceBefore = 10,
        spaceAfter  = 6,
        fontName    = 'Helvetica-Bold'
    )
    body_style = ParagraphStyle(
        'Body',
        parent    = styles['Normal'],
        fontSize  = 10,
        textColor = colors.black,
        spaceAfter= 6,
        leading   = 14
    )
    dark_head = ParagraphStyle(
        'DarkHead',
        parent      = styles['Normal'],
        fontSize    = 12,
        textColor   = colors.black,
        spaceBefore = 10,
        spaceAfter  = 6,
        fontName    = 'Helvetica-Bold'
    )
    dark_body = ParagraphStyle(
        'DarkBody',
        parent    = styles['Normal'],
        fontSize  = 10,
        textColor = colors.black,
        spaceAfter= 6,
        leading   = 14
    )
    alert_style = ParagraphStyle(
        'Alert',
        parent    = styles['Normal'],
        fontSize  = 16,
        textColor = colors.red if pred_binary == 1
                    else colors.HexColor('#00cc44'),
        alignment = TA_CENTER,
        fontName  = 'Helvetica-Bold',
        spaceAfter= 6
    )
    footer_style = ParagraphStyle(
        'Footer',
        parent    = styles['Normal'],
        fontSize  = 8,
        textColor = colors.black,
        alignment = TA_CENTER
    )

    # ── Shared Table Style Helper ──────────────────────────
    def dark_table_style():
        return TableStyle([
            ('BACKGROUND', (0,0), (-1,0),
             colors.HexColor('#00d4ff')),
            ('TEXTCOLOR',  (0,0), (-1,0), colors.black),
            ('FONTNAME',   (0,0), (-1,0), 'Helvetica-Bold'),
            ('FONTSIZE',   (0,0), (-1,-1), 9),
            ('ROWBACKGROUNDS', (0,1), (-1,-1),
             [colors.HexColor('#0d1117'),
              colors.HexColor('#1a2332')]),
            ('TEXTCOLOR',  (0,1), (-1,-1), colors.white),
            ('GRID', (0,0), (-1,-1), 0.5,
             colors.HexColor('#333333')),
            ('PADDING', (0,0), (-1,-1), 7),
        ])

    def light_table_style():
        return TableStyle([
            ('BACKGROUND', (0,0), (-1,0),
             colors.HexColor('#00d4ff')),
            ('TEXTCOLOR',  (0,0), (-1,0), colors.black),
            ('FONTNAME',   (0,0), (-1,0), 'Helvetica-Bold'),
            ('FONTSIZE',   (0,0), (-1,-1), 9),
            ('ROWBACKGROUNDS', (0,1), (-1,-1),
             [colors.white,
              colors.HexColor('#f0f4f8')]),
            ('TEXTCOLOR',  (0,1), (-1,-1), colors.black),
            ('FONTNAME',   (0,1), (0,-1), 'Helvetica-Bold'),
            ('TEXTCOLOR',  (0,1), (0,-1),
             colors.HexColor('#333333')),
            ('GRID', (0,0), (-1,-1), 0.5,
             colors.HexColor('#cccccc')),
            ('PADDING', (0,0), (-1,-1), 7),
        ])

    # ── Build Story ────────────────────────────────────────
    story = []
    now   = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

    # ══════════════════════════════════════════════════════
    # PAGE 1 — COVER + SUMMARY
    # ══════════════════════════════════════════════════════
    story.append(Spacer(1, 0.5*cm))
    story.append(Paragraph(
        "XAI DEFENCE THREAT INTELLIGENCE",
        title_style
    ))
    story.append(Paragraph(
        "Explainable AI Analysis Report — Mission Critical",
        subtitle_style
    ))
    story.append(HRFlowable(
        width="100%", thickness=2,
        color=colors.HexColor('#00d4ff'),
        spaceAfter=12
    ))

    # Metadata table (dark theme — page 1)
    meta_data = [
        ['Report Generated', now],
        ['Event Index',      str(event_idx)],
        ['Dataset',          'UNSW-NB15 Network Intrusion'],
        ['Classification',   'UNCLASSIFIED — DEMONSTRATION'],
        ['AI System',        'XGBoost + SHAP + LIME'],
        ['Report Version',   'v3.0'],
    ]
    meta_table = Table(meta_data, colWidths=[4*cm, 12*cm])
    meta_table.setStyle(dark_table_style())
    story.append(meta_table)
    story.append(Spacer(1, 0.5*cm))

    story.append(HRFlowable(
        width="100%", thickness=1,
        color=colors.HexColor('#333333'),
        spaceAfter=12
    ))

    # Verdict
    verdict = "THREAT DETECTED" if pred_binary == 1 \
              else "NO THREAT — SAFE"
    story.append(Paragraph(verdict, alert_style))

    # Verdict table (dark theme)
    correct = (pred_binary == actual_label)
    verdict_data = [
        ['FIELD',           'VALUE'],
        ['AI Decision',
         'THREAT' if pred_binary==1 else 'SAFE'],
        ['Threat Confidence',  f'{threat_pct:.2f}%'],
        ['Safe Confidence',    f'{safe_pct:.2f}%'],
        ['Attack Type',        pred_mc_name],
        ['Type Confidence',    f'{pred_mc_conf:.2f}%'],
        ['Severity Level',
         ATTACK_SEVERITY.get(pred_mc_name, 'Unknown')],
        ['Actual Label',
         'THREAT' if actual_label==1 else 'SAFE'],
        ['AI Correct?',
         'YES' if correct else 'NO'],
        ['SHAP Top Feature',   top_shap_feature],
        ['SHAP Top Value',     f'{top_shap_value:.4f}'],
        ['XAI Agreement',
         f'{agree_pct:.0f}% '
         f'({shap_direction} vs {lime_direction})'],
    ]
    vt = Table(verdict_data, colWidths=[6*cm, 10*cm])
    vt.setStyle(dark_table_style())
    story.append(vt)
    story.append(Spacer(1, 0.4*cm))

    # Attack Intelligence (dark theme)
    story.append(Paragraph("Attack Intelligence",
                            heading_style))
    desc_data = [
        ['Attack Type',
         pred_mc_name],
        ['Description',
         ATTACK_DESCRIPTIONS.get(pred_mc_name, 'Unknown')],
        ['Severity',
         ATTACK_SEVERITY.get(pred_mc_name, 'Unknown')],
        ['Recommended Action',
         ATTACK_ACTION.get(pred_mc_name, 'Investigate.')],
    ]
    dt = Table(desc_data, colWidths=[4*cm, 12*cm])
    dt.setStyle(dark_table_style())
    story.append(dt)

    # ══════════════════════════════════════════════════════
    # PAGE 2 — XAI CHARTS
    # ══════════════════════════════════════════════════════
    story.append(PageBreak())

    story.append(Paragraph("Explainability Analysis",
                            heading_style))
    story.append(Paragraph(
        "The following charts show WHY the AI made this "
        "decision using two independent XAI methods: "
        "SHAP and LIME. Both methods are applied to the "
        "same event and their agreement is measured.",
        body_style
    ))

    story.append(Paragraph(
        "Attack Type Probability Distribution",
        subheading_style
    ))
    story.append(Paragraph(
        "Shows AI confidence for each possible attack "
        "type. The highest bar is the predicted class.",
        body_style
    ))
    story.append(Image(prob_chart, width=14*cm, height=6*cm))
    story.append(Spacer(1, 0.3*cm))

    story.append(Paragraph(
        "SHAP Feature Contributions", subheading_style))
    story.append(Paragraph(
        "SHAP shows exactly how much each feature "
        "contributed to this decision. Red bars push "
        "toward THREAT, blue bars push toward SAFE.",
        body_style
    ))
    story.append(Image(shap_chart, width=14*cm, height=7*cm))
    story.append(Spacer(1, 0.3*cm))

    story.append(Paragraph(
        "LIME Decision Rules", subheading_style))
    story.append(Paragraph(
        "LIME generates simple if-then rules to explain "
        "this specific decision. Red bars indicate "
        "threat conditions, blue indicate safe conditions.",
        body_style
    ))
    story.append(Image(lime_chart, width=14*cm, height=7*cm))

    # ══════════════════════════════════════════════════════
    # PAGE 3 — DETAILED TABLES
    # ══════════════════════════════════════════════════════
    story.append(PageBreak())

    # SHAP table (dark)
    story.append(Paragraph(
        "SHAP Values — Detailed Breakdown", heading_style))

    shap_df = pd.DataFrame({
        'Feature': feature_names,
        'Value'  : row.values,
        'SHAP'   : shap_vals
    })
    shap_df['Abs'] = shap_df['SHAP'].abs()
    shap_df = shap_df.sort_values(
        'Abs', ascending=False).head(15)

    shap_table_data = [
        ['Rank', 'Feature', 'Value',
         'SHAP Score', 'Direction']
    ]
    for i, (_, r) in enumerate(shap_df.iterrows(), 1):
        direction = '→ THREAT' if r['SHAP'] > 0 else '→ SAFE'
        shap_table_data.append([
            str(i), r['Feature'],
            f"{r['Value']:.4f}",
            f"{r['SHAP']:.4f}", direction
        ])

    st_tbl = Table(
        shap_table_data,
        colWidths=[1.2*cm, 5*cm, 3*cm, 3*cm, 3.8*cm]
    )
    st_tbl.setStyle(dark_table_style())
    story.append(st_tbl)
    story.append(Spacer(1, 0.4*cm))

    # LIME table (dark)
    story.append(Paragraph(
        "LIME Rules — Detailed Breakdown", heading_style))

    lime_table_d = [
        ['Rank', 'Rule/Condition', 'Impact', 'Direction']
    ]
    for i, (rule, impact) in enumerate(
            lime_result.as_list(), 1):
        direction = '→ THREAT' if impact > 0 else '→ SAFE'
        lime_table_d.append([
            str(i), rule, f"{impact:.4f}", direction
        ])

    lt_tbl = Table(
        lime_table_d,
        colWidths=[1.2*cm, 8*cm, 3*cm, 3.8*cm]
    )
    lt_tbl.setStyle(dark_table_style())
    story.append(lt_tbl)

    # ══════════════════════════════════════════════════════
    # PAGE 4 — MODEL INFO (LIGHT THEME — FULLY READABLE)
    # ══════════════════════════════════════════════════════
    story.append(PageBreak())

    story.append(Paragraph(
        "Model Information & System Details",
        heading_style
    ))

    model_data = [
        ['Parameter',         'Value'],
        ['Binary Model',      'XGBoost Classifier'],
        ['Binary Accuracy',   '90.03%'],
        ['Multi-Class Model', 'XGBoost + SMOTE'],
        ['Multi-Class Acc.',  '81.61% (5 classes)'],
        ['Attack Classes',
         'Normal, DoS, Exploits, Reconnaissance, Shellcode'],
        ['XAI Method 1',      'SHAP (TreeExplainer)'],
        ['XAI Method 2',      'LIME (LimeTabularExplainer)'],
        ['Training Dataset',  'UNSW-NB15'],
        ['Training Samples',  '82,332'],
        ['Test Samples',      '113,281'],
        ['Features Used',     '42'],
        ['SHAP vs LIME Agree',f'{agree_pct:.0f}%'],
    ]

    mt = Table(model_data, colWidths=[6*cm, 10*cm])
    mt.setStyle(light_table_style())  # ← light theme here
    story.append(mt)
    story.append(Spacer(1, 0.5*cm))

    # Divider
    story.append(HRFlowable(
        width="100%", thickness=1,
        color=colors.HexColor('#cccccc'),
        spaceAfter=12
    ))

    # Disclaimer — black text
    story.append(Paragraph("DISCLAIMER", dark_head))
    story.append(Paragraph(
        "This report was generated by an AI system for "
        "demonstration and research purposes only. "
        "All data used is simulated from the publicly "
        "available UNSW-NB15 academic dataset. "
        "This system is a final year academic project "
        "and is NOT intended for operational military "
        "or security use without further validation, "
        "testing, and regulatory approval.",
        dark_body
    ))

    story.append(Spacer(1, 0.3*cm))

    # References — black text
    story.append(Paragraph("REFERENCES", dark_head))
    story.append(Paragraph(
        "1. Moustafa, N. & Slay, J. (2015). UNSW-NB15: "
        "A comprehensive data set for network intrusion "
        "detection systems. MilCIS 2015.<br/>"
        "2. Lundberg, S. & Lee, S.I. (2017). A unified "
        "approach to interpreting model predictions. "
        "NeurIPS 2017.<br/>"
        "3. Ribeiro, M.T. et al. (2016). "
        "Why should I trust you? Explaining the "
        "predictions of any classifier. KDD 2016.",
        dark_body
    ))

    # Footer
    story.append(Spacer(1, 0.5*cm))
    story.append(HRFlowable(
        width="100%", thickness=2,
        color=colors.HexColor('#00d4ff'),
        spaceAfter=8
    ))
    story.append(Paragraph(
        f"XAI Defence Threat Intelligence System  |  "
        f"Generated: {now}  |  "
        f"Event #{event_idx}  |  Final Year Project",
        footer_style
    ))

    # ── Build PDF ──────────────────────────────────────────
    print("  Building PDF...")
    doc.build(story)

    for f in [shap_chart, lime_chart, prob_chart]:
        if os.path.exists(f):
            os.remove(f)

    print(f"✅ PDF saved → {output_path}")
    return output_path

# ── MAIN ───────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("XAI DEFENCE — PDF REPORT GENERATOR")
    print("=" * 60)

    test_events = [
        y_test[y_test['label'] == 1].index[0],
        y_test[y_test['label'] == 0].index[0],
        y_test[y_test['attack_cat'] == 'DoS'].index[0],
    ]

    for idx in test_events:
        path = generate_pdf_report(int(idx))
        print(f"   → {path}")

    print("\n" + "=" * 60)
    print("🎉 All reports generated!")
    print("=" * 60)
    print("\nOpen the PDF files in your XAI_Defence folder!")