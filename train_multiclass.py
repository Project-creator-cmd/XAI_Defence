# ============================================================
# Level 1 Upgrade — Multi-Class Threat Classification
# Instead of THREAT/SAFE → identifies exact attack type
# ============================================================

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix)
from sklearn.utils.class_weight import compute_sample_weight
import xgboost as xgb
import pickle
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

print("=" * 60)
print("LEVEL 1 UPGRADE — Multi-Class Threat Classification")
print("=" * 60)

# ── STEP 1 - Load Data ─────────────────────────────────────
print("\nSTEP 1 - Loading data...")
train_df = pd.read_csv('UNSW_NB15_training-set.csv')
test_df  = pd.read_csv('UNSW_NB15_testing-set.csv')
print(f"Training rows : {len(train_df):,}")
print(f"Testing rows  : {len(test_df):,}")

# ── STEP 2 - Show attack distribution ─────────────────────
print("\nSTEP 2 - Attack type distribution:")
print("-" * 40)
print(train_df['attack_cat'].value_counts())

# ── STEP 3 - Clean attack category names ──────────────────
# Strip whitespace from attack_cat (common issue)
train_df['attack_cat'] = train_df['attack_cat'].str.strip()
test_df['attack_cat']  = test_df['attack_cat'].str.strip()

# ── STEP 4 - Prepare features ─────────────────────────────
print("\nSTEP 3 - Preparing features...")

drop_cols = ['id', 'label']  # keep attack_cat as our target
train_df = train_df.drop(columns=drop_cols)
test_df  = test_df.drop(columns=drop_cols)

# Encode text columns
text_columns = ['proto', 'service', 'state']
encoders = {}

for col in text_columns:
    le = LabelEncoder()
    combined = pd.concat([train_df[col], test_df[col]])
    le.fit(combined)
    train_df[col] = le.transform(train_df[col])
    test_df[col]  = le.transform(test_df[col])
    encoders[col] = le
    print(f"  Encoded '{col}' → numbers")

# ── STEP 5 - Encode target (attack_cat) ───────────────────
# We need to convert attack names to numbers for the AI
# Normal=0, Generic=1, Exploits=2, etc.
print("\nSTEP 4 - Encoding attack categories...")

target_encoder = LabelEncoder()
combined_targets = pd.concat([
    train_df['attack_cat'], test_df['attack_cat']])
target_encoder.fit(combined_targets)

y_train = target_encoder.transform(train_df['attack_cat'])
y_test  = target_encoder.transform(test_df['attack_cat'])

# Show the mapping
print("\nAttack Category → Number mapping:")
for i, name in enumerate(target_encoder.classes_):
    count = (train_df['attack_cat'] == name).sum()
    print(f"  {i} = {name:<20} ({count:,} training samples)")

# ── STEP 6 - Split features ───────────────────────────────
X_train = train_df.drop(columns=['attack_cat'])
X_test  = test_df.drop(columns=['attack_cat'])
feature_names = list(X_train.columns)

print(f"\nFeature count : {len(feature_names)}")
print(f"Classes       : {len(target_encoder.classes_)}")

# ── STEP 7 - Handle class imbalance ───────────────────────
# Some attack types have very few samples (Worms=44)
# We give rare classes more weight so AI pays attention to them
print("\nSTEP 5 - Computing class weights for imbalanced data...")
sample_weights = compute_sample_weight(
    class_weight='balanced',
    y=y_train
)
print("✅ Class weights computed — rare attacks get more attention")

# ── STEP 8 - Train Upgraded XGBoost ───────────────────────
print("\nSTEP 6 - Training Multi-Class XGBoost model...")
print("(This may take 2-3 minutes...)")

model_mc = xgb.XGBClassifier(
    n_estimators    = 300,       # more trees = better accuracy
    max_depth       = 8,         # deeper trees = catches more patterns
    learning_rate   = 0.05,      # slower learning = more precise
    subsample       = 0.8,       # use 80% of data per tree
    colsample_bytree= 0.8,       # use 80% of features per tree
    min_child_weight= 3,         # prevents overfitting
    random_state    = 42,
    eval_metric     = 'mlogloss',# multi-class log loss
    verbosity       = 0,
    n_jobs          = -1         # use all CPU cores
)

model_mc.fit(
    X_train, y_train,
    sample_weight = sample_weights  # apply class weights
)
print("✅ Model trained successfully!")

# ── STEP 9 - Evaluate ─────────────────────────────────────
print("\nSTEP 7 - Evaluating model...")

y_pred    = model_mc.predict(X_test)
accuracy  = accuracy_score(y_test, y_pred)

print(f"\n🎯 Overall Accuracy: {accuracy * 100:.2f}%")
print(f"   (Previous binary model: 90.03%)")
print(f"   (Improvement: {(accuracy - 0.9003) * 100:+.2f}%)")

print("\nDetailed Report per Attack Type:")
print("-" * 60)
print(classification_report(
    y_test, y_pred,
    target_names=target_encoder.classes_
))

# ── STEP 10 - Confusion Matrix ────────────────────────────
print("\nSTEP 8 - Generating Confusion Matrix...")

cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(12, 10))
sns.heatmap(
    cm,
    annot       = True,
    fmt         = 'd',
    cmap        = 'Blues',
    xticklabels = target_encoder.classes_,
    yticklabels = target_encoder.classes_
)
plt.title(
    'Multi-Class Confusion Matrix\n'
    'Each row = Actual Type | Each column = Predicted Type',
    fontsize=13, fontweight='bold'
)
plt.ylabel('Actual Attack Type',    fontsize=11)
plt.xlabel('Predicted Attack Type', fontsize=11)
plt.xticks(rotation=45, ha='right')
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig('multiclass_confusion_matrix.png',
            dpi=150, bbox_inches='tight')
plt.close()
print("✅ Saved → multiclass_confusion_matrix.png")

# ── STEP 11 - Per-class accuracy ──────────────────────────
print("\nSTEP 9 - Per Attack Type Accuracy:")
print("-" * 50)
for i, class_name in enumerate(target_encoder.classes_):
    mask     = y_test == i
    if mask.sum() > 0:
        acc  = accuracy_score(y_test[mask], y_pred[mask])
        total = mask.sum()
        print(f"  {class_name:<20} : {acc*100:>6.1f}%  "
              f"({total:,} test samples)")

# ── STEP 12 - Feature Importance ──────────────────────────
print("\nSTEP 10 - Top 15 Most Important Features:")
print("-" * 50)

importances = model_mc.feature_importances_
feat_imp_df = pd.DataFrame({
    'Feature'    : feature_names,
    'Importance' : importances
}).sort_values('Importance', ascending=False).head(15)

print(feat_imp_df.to_string(index=False))

# Plot feature importance
plt.figure(figsize=(10, 7))
plt.barh(
    feat_imp_df['Feature'][::-1],
    feat_imp_df['Importance'][::-1],
    color='steelblue', edgecolor='white'
)
plt.xlabel('Feature Importance Score', fontsize=11)
plt.title(
    'Top 15 Features — Multi-Class Threat Detection\n'
    'Higher = More Important for Attack Classification',
    fontsize=12, fontweight='bold'
)
plt.tight_layout()
plt.savefig('multiclass_feature_importance.png',
            dpi=150, bbox_inches='tight')
plt.close()
print("\n✅ Saved → multiclass_feature_importance.png")

# ── STEP 13 - Save Everything ─────────────────────────────
print("\nSTEP 11 - Saving upgraded model...")

with open('model_multiclass.pkl', 'wb') as f:
    pickle.dump(model_mc, f)
print("✅ Saved → model_multiclass.pkl")

with open('target_encoder.pkl', 'wb') as f:
    pickle.dump(target_encoder, f)
print("✅ Saved → target_encoder.pkl")

with open('encoders.pkl', 'wb') as f:
    pickle.dump(encoders, f)
print("✅ Saved → encoders.pkl")

with open('feature_names.pkl', 'wb') as f:
    pickle.dump(feature_names, f)
print("✅ Saved → feature_names.pkl")

# Save clean test data with attack labels
X_test.to_csv('X_test_clean.csv', index=False)
y_test_df = pd.DataFrame({
    'label'      : y_test,
    'attack_cat' : target_encoder.inverse_transform(y_test)
})
y_test_df.to_csv('y_test_clean.csv', index=False)
print("✅ Saved → y_test_clean.csv (with attack categories)")

# ── FINAL SUMMARY ─────────────────────────────────────────
print("\n" + "=" * 60)
print("🎉 LEVEL 1 UPGRADE COMPLETE!")
print("=" * 60)
print(f"\n  Old model : Binary (Threat/Safe)     — 90.03% accuracy")
print(f"  New model : 9-class (Attack type)    — {accuracy*100:.2f}% accuracy")
print(f"\n  New model can now identify:")
for name in target_encoder.classes_:
    print(f"    ✅ {name}")
print("\nFiles saved:")
print("  model_multiclass.pkl          ← upgraded AI model")
print("  target_encoder.pkl            ← attack name converter")
print("  multiclass_confusion_matrix.png")
print("  multiclass_feature_importance.png")