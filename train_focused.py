# ============================================================
# Level 1 Final — Focused 5-Class Threat Detection
# Only the most distinct and militarily meaningful attacks
# ============================================================

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (accuracy_score,
                             classification_report,
                             confusion_matrix)
from imblearn.over_sampling import SMOTE
import xgboost as xgb
import pickle
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

print("=" * 60)
print("LEVEL 1 FINAL — Focused 5-Class Threat Detection")
print("=" * 60)

# ── STEP 1 - Load Data ─────────────────────────────────────
print("\nSTEP 1 - Loading data...")
train_df = pd.read_csv('UNSW_NB15_training-set.csv')
test_df  = pd.read_csv('UNSW_NB15_testing-set.csv')

train_df['attack_cat'] = train_df['attack_cat'].str.strip()
test_df['attack_cat']  = test_df['attack_cat'].str.strip()

# ── STEP 2 - Keep only our 5 focused classes ──────────────
print("\nSTEP 2 - Filtering to 5 focused threat classes...")

KEEP_CLASSES = [
    'Normal',           # safe traffic
    'DoS',              # Denial of Service — jams communication
    'Exploits',         # exploiting vulnerabilities
    'Reconnaissance',   # enemy scouting
    'Shellcode',        # malicious code execution
]

# Filter both train and test
train_df = train_df[
    train_df['attack_cat'].isin(KEEP_CLASSES)].copy()
test_df  = test_df[
    test_df['attack_cat'].isin(KEEP_CLASSES)].copy()

print(f"\nTraining rows after filter : {len(train_df):,}")
print(f"Testing rows after filter  : {len(test_df):,}")
print("\nClass distribution:")
print(train_df['attack_cat'].value_counts())

# ── STEP 3 - Prepare features ─────────────────────────────
print("\nSTEP 3 - Preparing features...")

drop_cols = ['id', 'label']
train_df  = train_df.drop(columns=drop_cols)
test_df   = test_df.drop(columns=drop_cols)

text_cols = ['proto', 'service', 'state']
encoders  = {}

for col in text_cols:
    le       = LabelEncoder()
    combined = pd.concat([train_df[col], test_df[col]])
    le.fit(combined)
    train_df[col] = le.transform(train_df[col])
    test_df[col]  = le.transform(test_df[col])
    encoders[col] = le
    print(f"  Encoded '{col}'")

# ── STEP 4 - Encode target ────────────────────────────────
print("\nSTEP 4 - Encoding targets...")

target_enc = LabelEncoder()
combined_t = pd.concat([
    train_df['attack_cat'],
    test_df['attack_cat']
])
target_enc.fit(combined_t)

y_train = target_enc.transform(train_df['attack_cat'])
y_test  = target_enc.transform(test_df['attack_cat'])

X_train = train_df.drop(columns=['attack_cat'])
X_test  = test_df.drop(columns=['attack_cat'])
feature_names = list(X_train.columns)

print("\nFinal class mapping:")
for i, name in enumerate(target_enc.classes_):
    count = (train_df['attack_cat'] == name).sum()
    print(f"  {i} = {name:<20} ({count:,} samples)")

# ── STEP 5 - SMOTE balancing ──────────────────────────────
print("\nSTEP 5 - Balancing with SMOTE...")

# Find the largest class size
max_count = train_df['attack_cat'].value_counts().max()

# Only oversample classes smaller than largest
strategy = {}
for i, name in enumerate(target_enc.classes_):
    count = (train_df['attack_cat'] == name).sum()
    if count < max_count:
        strategy[i] = min(max_count, count * 5)

smote = SMOTE(
    sampling_strategy = strategy,
    random_state      = 42,
    k_neighbors       = 5
)
X_bal, y_bal = smote.fit_resample(X_train, y_train)

print("After balancing:")
unique, counts = np.unique(y_bal, return_counts=True)
for u, c in zip(unique, counts):
    print(f"  {target_enc.classes_[u]:<20}: {c:,}")

# ── STEP 6 - Train Model ──────────────────────────────────
print("\nSTEP 6 - Training focused model...")
print("(2-3 minutes...)")

model = xgb.XGBClassifier(
    n_estimators     = 400,
    max_depth        = 8,
    learning_rate    = 0.05,
    subsample        = 0.8,
    colsample_bytree = 0.8,
    min_child_weight = 2,
    gamma            = 0.1,
    random_state     = 42,
    eval_metric      = 'mlogloss',
    verbosity        = 0,
    n_jobs           = -1
)

model.fit(X_bal, y_bal)
print("✅ Model trained!")

# ── STEP 7 - Evaluate ─────────────────────────────────────
print("\nSTEP 7 - Evaluating...")

y_pred   = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"\n🎯 Overall Accuracy : {accuracy*100:.2f}%")

print("\nPer Class Accuracy:")
print("-" * 55)
for i, name in enumerate(target_enc.classes_):
    mask  = y_test == i
    if mask.sum() > 0:
        acc   = accuracy_score(y_test[mask], y_pred[mask])
        total = mask.sum()
        bar   = "█" * int(acc * 25)
        print(f"  {name:<20} {acc*100:>6.1f}%  {bar}")

print("\nFull Classification Report:")
print(classification_report(
    y_test, y_pred,
    target_names=target_enc.classes_
))

# ── STEP 8 - Confusion Matrix ─────────────────────────────
print("STEP 8 - Confusion matrix...")

cm     = confusion_matrix(y_test, y_pred)
cm_pct = cm.astype('float') / \
         cm.sum(axis=1)[:, np.newaxis] * 100

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=target_enc.classes_,
            yticklabels=target_enc.classes_,
            ax=axes[0], linewidths=0.5)
axes[0].set_title('Confusion Matrix — Counts',
                   fontweight='bold', fontsize=12)
axes[0].set_ylabel('Actual')
axes[0].set_xlabel('Predicted')
axes[0].tick_params(axis='x', rotation=30)

sns.heatmap(cm_pct, annot=True, fmt='.1f', cmap='Greens',
            xticklabels=target_enc.classes_,
            yticklabels=target_enc.classes_,
            ax=axes[1], linewidths=0.5)
axes[1].set_title('Confusion Matrix — Percentages',
                   fontweight='bold', fontsize=12)
axes[1].set_ylabel('Actual')
axes[1].set_xlabel('Predicted')
axes[1].tick_params(axis='x', rotation=30)

plt.suptitle(
    'Focused 5-Class Threat Detection Results\n'
    'Normal | DoS | Exploits | Reconnaissance | Shellcode',
    fontsize=13, fontweight='bold'
)
plt.tight_layout()
plt.savefig('focused_confusion_matrix.png',
            dpi=150, bbox_inches='tight')
plt.close()
print("✅ Saved → focused_confusion_matrix.png")

# ── STEP 9 - Save ─────────────────────────────────────────
print("\nSTEP 9 - Saving...")

with open('model_multiclass.pkl', 'wb') as f:
    pickle.dump(model, f)

with open('target_encoder.pkl', 'wb') as f:
    pickle.dump(target_enc, f)

with open('encoders.pkl', 'wb') as f:
    pickle.dump(encoders, f)

with open('feature_names.pkl', 'wb') as f:
    pickle.dump(feature_names, f)

X_test.to_csv('X_test_clean.csv', index=False)

# Save test labels
normal_idx = list(target_enc.classes_).index('Normal')
y_test_df  = pd.DataFrame({
    'label'      : (y_test != normal_idx).astype(int),
    'attack_cat' : target_enc.inverse_transform(y_test)
})
y_test_df.to_csv('y_test_clean.csv', index=False)

print("✅ All files saved!")

# ── SUMMARY ───────────────────────────────────────────────
print("\n" + "=" * 60)
print("🎉 LEVEL 1 FINAL COMPLETE!")
print("=" * 60)
print(f"""
  Strategy    : Focused 5-class (removed overlapping classes)
  Accuracy    : {accuracy*100:.2f}%
  Classes     : {', '.join(target_enc.classes_)}

  Defence Meaning:
  ✅ Normal        → Safe traffic, clear the entity
  🟠 DoS           → Communication jamming detected
  🔴 Exploits      → Vulnerability breach attempt
  🟡 Reconnaissance→ Enemy scouting your network
  🔴 Shellcode     → Malicious code execution attempt

  Next → Run: streamlit run dashboard_v2.py
""")