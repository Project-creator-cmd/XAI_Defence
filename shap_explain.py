# ============================================================
# Phase 4 - SHAP Explanations
# XAI Defence Project
# ============================================================

import pandas as pd
import numpy as np
import shap
import pickle
import matplotlib
matplotlib.use('Agg')  # Save charts as files instead of popup
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

print("=" * 50)
print("PHASE 4 - SHAP Explanations")
print("=" * 50)

# ── STEP 1 - Load saved model and data ────────────────────
# We saved these in Phase 3 so we don't retrain every time
print("\nSTEP 1 - Loading model and data...")

with open('model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('feature_names.pkl', 'rb') as f:
    feature_names = pickle.load(f)

X_test = pd.read_csv('X_test_clean.csv')
y_test = pd.read_csv('y_test_clean.csv')

print(f"✅ Model loaded")
print(f"✅ Test data loaded: {X_test.shape[0]:,} rows")

# ── STEP 2 - Create SHAP Explainer ────────────────────────
# TreeExplainer is designed specifically for XGBoost
# It calculates how much each feature contributed to
# each prediction — positively or negatively
print("\nSTEP 2 - Creating SHAP explainer...")
print("(This may take 2-3 minutes for large data...)")

explainer = shap.TreeExplainer(model)

# Use a sample of 500 rows to keep it fast
# (SHAP on 175k rows would take very long)
sample_size = 500
X_sample = X_test.sample(n=sample_size, random_state=42)

print(f"Computing SHAP values for {sample_size} samples...")
shap_values = explainer.shap_values(X_sample)

print("✅ SHAP values computed!")

# ── STEP 3 - Global Feature Importance Chart ───────────────
# This chart shows WHICH FEATURES matter most
# ACROSS ALL predictions — the big picture view
print("\nSTEP 3 - Generating Global Feature Importance chart...")

plt.figure(figsize=(12, 8))
shap.summary_plot(
    shap_values,
    X_sample,
    feature_names=feature_names,
    plot_type="bar",       # bar chart style
    show=False,
    max_display=20         # show top 20 features
)
plt.title("TOP 20 FEATURES - Global Threat Detection\n"
          "(How much each feature influences the AI decision)",
          fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('shap_global_importance.png', dpi=150, bbox_inches='tight')
plt.close()
print("✅ Saved → shap_global_importance.png")

# ── STEP 4 - SHAP Dot Plot ────────────────────────────────
# This is more detailed — shows not just WHICH features matter
# but HOW they affect the prediction
# Red dots = high feature value pushed toward THREAT
# Blue dots = low feature value pushed toward SAFE
print("\nSTEP 4 - Generating SHAP dot plot...")

plt.figure(figsize=(12, 8))
shap.summary_plot(
    shap_values,
    X_sample,
    feature_names=feature_names,
    show=False,
    max_display=20
)
plt.title("SHAP Feature Impact — Threat vs Safe\n"
          "Red = pushes toward THREAT | Blue = pushes toward SAFE",
          fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('shap_dot_plot.png', dpi=150, bbox_inches='tight')
plt.close()
print("✅ Saved → shap_dot_plot.png")

# ── STEP 5 - Single Decision Explanation ──────────────────
# Pick one specific threat event and explain
# exactly WHY the AI said it was a threat
print("\nSTEP 5 - Explaining a single threat decision...")

# Find a row that is actually a threat (label=1)
y_sample = y_test.iloc[X_sample.index]
threat_indices = y_sample[y_sample['label'] == 1].index
first_threat_idx = threat_indices[0]
threat_row_position = list(X_sample.index).index(first_threat_idx)

# Get SHAP values for just that one row
single_shap = shap_values[threat_row_position]
single_row  = X_sample.iloc[threat_row_position]

print(f"\n📋 EXPLAINING THREAT EVENT (row {first_threat_idx}):")
print("-" * 50)

# Show top 10 features that pushed this toward THREAT
shap_df = pd.DataFrame({
    'Feature'      : feature_names,
    'Value'        : single_row.values,
    'SHAP_Impact'  : single_shap
})

# Sort by absolute impact
shap_df['Abs_Impact'] = shap_df['SHAP_Impact'].abs()
shap_df = shap_df.sort_values('Abs_Impact', ascending=False).head(10)

print("\nTop 10 features that drove this THREAT decision:")
print(f"{'Feature':<25} {'Value':>12} {'Impact':>12} {'Direction':>12}")
print("-" * 65)
for _, row in shap_df.iterrows():
    direction = "→ THREAT ⚠️" if row['SHAP_Impact'] > 0 else "→ SAFE  ✅"
    print(f"{row['Feature']:<25} {row['Value']:>12.4f} "
          f"{row['SHAP_Impact']:>12.4f}  {direction}")

# ── STEP 6 - Save single explanation as chart ─────────────
print("\nSTEP 6 - Saving single decision waterfall chart...")

plt.figure(figsize=(12, 6))
shap.waterfall_plot(
    shap.Explanation(
        values         = single_shap,
        base_values    = explainer.expected_value,
        data           = single_row.values,
        feature_names  = feature_names
    ),
    show=False,
    max_display=15
)
plt.title("WHY did AI flag this as a THREAT?\n"
          "Each bar shows one feature's contribution",
          fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('shap_single_decision.png', dpi=150, bbox_inches='tight')
plt.close()
print("✅ Saved → shap_single_decision.png")

print("\n" + "=" * 50)
print("🎉 Phase 4 Complete! SHAP Explanations Generated!")
print("=" * 50)
print("\nFiles created:")
print("  📊 shap_global_importance.png  - Top features overall")
print("  📊 shap_dot_plot.png           - Feature impact direction")
print("  📊 shap_single_decision.png    - Single threat explained")
print("\nOpen these PNG files to see your XAI charts!")