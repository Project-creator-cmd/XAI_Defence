# ============================================================
# Phase 5 - LIME Explanations
# XAI Defence Project
# ============================================================

import pandas as pd
import numpy as np
import pickle
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from lime.lime_tabular import LimeTabularExplainer
import warnings
warnings.filterwarnings('ignore')

print("=" * 50)
print("PHASE 5 - LIME Explanations")
print("=" * 50)

# ── STEP 1 - Load everything ───────────────────────────────
print("\nSTEP 1 - Loading model and data...")

with open('model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('feature_names.pkl', 'rb') as f:
    feature_names = pickle.load(f)

X_test = pd.read_csv('X_test_clean.csv')
y_test = pd.read_csv('y_test_clean.csv')

print(f"✅ Model loaded")
print(f"✅ Test data loaded: {X_test.shape[0]:,} rows")

# ── STEP 2 - Create LIME Explainer ────────────────────────
# LIME works by creating thousands of slightly modified
# versions of one data point and seeing how the model reacts
# It then builds a simple rule to explain that ONE decision
print("\nSTEP 2 - Setting up LIME explainer...")

explainer = LimeTabularExplainer(
    training_data  = X_test.values,
    feature_names  = feature_names,
    class_names    = ['Safe', 'Threat'],
    mode           = 'classification',
    random_state   = 42
)
print("✅ LIME explainer ready!")

# ── STEP 3 - Explain a THREAT event ───────────────────────
print("\nSTEP 3 - Explaining a THREAT event...")

# Find first actual threat in test data
threat_idx = y_test[y_test['label'] == 1].index[0]
threat_row = X_test.iloc[threat_idx].values

# Generate LIME explanation for this threat
lime_exp_threat = explainer.explain_instance(
    data_row       = threat_row,
    predict_fn     = model.predict_proba,
    num_features   = 15,    # show top 15 features
    num_samples    = 1000   # how many variations LIME tries
)

# Get prediction probability
proba = model.predict_proba([threat_row])[0]
print(f"\n🔍 THREAT EVENT ANALYSIS:")
print(f"   AI Confidence → Safe  : {proba[0]*100:.1f}%")
print(f"   AI Confidence → Threat: {proba[1]*100:.1f}%")
print(f"   Final Decision        : {'⚠️  THREAT' if proba[1] > 0.5 else '✅ SAFE'}")

# Print LIME explanation in text
print(f"\n📋 LIME Explanation (why THREAT?):")
print("-" * 55)
print(f"{'Feature Rule':<35} {'Impact':>10} {'Direction':>12}")
print("-" * 55)
for feature, impact in lime_exp_threat.as_list():
    direction = "→ THREAT ⚠️" if impact > 0 else "→ SAFE  ✅"
    print(f"{feature:<35} {impact:>10.4f}  {direction}")

# Save THREAT explanation chart
fig_threat = lime_exp_threat.as_pyplot_figure()
plt.title("LIME Explanation — Why is this a THREAT?\n"
          "Green bars push toward THREAT | Red bars push toward SAFE",
          fontsize=11, fontweight='bold')
plt.tight_layout()
plt.savefig('lime_threat_explanation.png', dpi=150, bbox_inches='tight')
plt.close()
print("\n✅ Saved → lime_threat_explanation.png")

# ── STEP 4 - Explain a SAFE event ─────────────────────────
print("\nSTEP 4 - Explaining a SAFE event...")

# Find first actual safe event
safe_idx = y_test[y_test['label'] == 0].index[0]
safe_row = X_test.iloc[safe_idx].values

# Generate LIME explanation
lime_exp_safe = explainer.explain_instance(
    data_row       = safe_row,
    predict_fn     = model.predict_proba,
    num_features   = 15,
    num_samples    = 1000
)

proba_safe = model.predict_proba([safe_row])[0]
print(f"\n🔍 SAFE EVENT ANALYSIS:")
print(f"   AI Confidence → Safe  : {proba_safe[0]*100:.1f}%")
print(f"   AI Confidence → Threat: {proba_safe[1]*100:.1f}%")
print(f"   Final Decision        : {'⚠️  THREAT' if proba_safe[1] > 0.5 else '✅ SAFE'}")

print(f"\n📋 LIME Explanation (why SAFE?):")
print("-" * 55)
print(f"{'Feature Rule':<35} {'Impact':>10} {'Direction':>12}")
print("-" * 55)
for feature, impact in lime_exp_safe.as_list():
    direction = "→ THREAT ⚠️" if impact > 0 else "→ SAFE  ✅"
    print(f"{feature:<35} {impact:>10.4f}  {direction}")

# Save SAFE explanation chart
fig_safe = lime_exp_safe.as_pyplot_figure()
plt.title("LIME Explanation — Why is this SAFE?\n"
          "Green bars push toward SAFE | Red bars push toward THREAT",
          fontsize=11, fontweight='bold')
plt.tight_layout()
plt.savefig('lime_safe_explanation.png', dpi=150, bbox_inches='tight')
plt.close()
print("\n✅ Saved → lime_safe_explanation.png")

# ── STEP 5 - Compare SHAP vs LIME ─────────────────────────
print("\n" + "=" * 50)
print("STEP 5 - SHAP vs LIME Comparison")
print("=" * 50)
print("""
┌─────────────────┬──────────────────────┬──────────────────────┐
│                 │        SHAP          │        LIME          │
├─────────────────┼──────────────────────┼──────────────────────┤
│ What it does    │ Scores every feature │ Builds simple rules  │
│ Scope           │ Global + Local       │ Local only           │
│ Speed           │ Faster               │ Slower               │
│ Output          │ Numbers + charts     │ If-then rules        │
│ Best for        │ Overall analysis     │ Single decisions     │
└─────────────────┴──────────────────────┴──────────────────────┘
""")

print("=" * 50)
print("🎉 Phase 5 Complete! LIME Explanations Generated!")
print("=" * 50)
print("\nFiles created:")
print("  📊 lime_threat_explanation.png  - Why AI flagged a threat")
print("  📊 lime_safe_explanation.png    - Why AI cleared a safe event")
print("\nOpen these PNG files to see your LIME charts!")