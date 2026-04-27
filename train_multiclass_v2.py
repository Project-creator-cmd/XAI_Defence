# ============================================================
# Level 1 Upgrade v2 — Multi-Class with SMOTE fix
# Fixes class imbalance to improve rare attack detection
# ============================================================

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import xgboost as xgb
import pickle
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

print("=" * 60)
print("LEVEL 1 v2 — Fixing Class Imbalance with SMOTE")
print("=" * 60)

# ── STEP 1 - Install SMOTE if needed ──────────────────────
try:
    from imblearn.over_sampling import SMOTE
    print("✅ SMOTE library found")
except ImportError:
    print("Installing imbalanced-learn...")
    import subprocess
    subprocess.run(['pip', 'install', 'imbalanced-learn'],
                   capture_output=True)
    from imblearn.over_sampling import SMOTE
    print("✅ SMOTE installed and imported")

# ── STEP 2 - Load Data ─────────────────────────────────────
print("\nSTEP 1 - Loading data...")
train_df = pd.read_csv('UNSW_NB15_training-set.csv')
test_df  = pd.read_csv('UNSW_NB15_testing-set.csv')

train_df['attack_cat'] = train_df['attack_cat'].str.strip()
test_df['attack_cat']  = test_df['attack_cat'].str.strip()

# ── STEP 3 - Prepare Features ─────────────────────────────
print("STEP 2 - Preparing features...")

drop_cols = ['id', 'label']
train_df  = train_df.drop(columns=drop_cols)
test_df   = test_df.drop(columns=drop_cols)

text_columns = ['proto', 'service', 'state']
encoders     = {}

for col in text_columns:
    le       = LabelEncoder()
    combined = pd.concat([train_df[col], test_df[col]])
    le.fit(combined)
    train_df[col] = le.transform(train_df[col])
    test_df[col]  = le.transform(test_df[col])
    encoders[col] = le
    print(f"  Encoded '{col}'")

# ── STEP 4 - Encode Target ────────────────────────────────
print("STEP 3 - Encoding attack categories...")

target_encoder = LabelEncoder()
combined_targets = pd.concat([
    train_df['attack_cat'],
    test_df['attack_cat']
])
target_encoder.fit(combined_targets)

y_train = target_encoder.transform(train_df['attack_cat'])
y_test  = target_encoder.transform(test_df['attack_cat'])

X_train = train_df.drop(columns=['attack_cat'])
X_test  = test_df.drop(columns=['attack_cat'])
feature_names = list(X_train.columns)

print("\nClass distribution BEFORE SMOTE:")
unique, counts = np.unique(y_train, return_counts=True)
for u, c in zip(unique, counts):
    print(f"  {target_encoder.classes_[u]:<20}: {c:,}")

# ── STEP 5 - Apply SMOTE ──────────────────────────────────
# SMOTE creates synthetic (artificial) examples of rare classes
# so the AI gets enough examples of each attack type to learn
print("\nSTEP 4 - Applying SMOTE to balance classes...")
print("(Creating synthetic examples of rare attacks...)")
print("(This may take 3-5 minutes...)")

smote = SMOTE(
    sampling_strategy = 'auto',
    random_state      = 42,
    k_neighbors       = 3      # use 3 nearest neighbours
)

X_train_balanced, y_train_balanced = smote.fit_resample(
    X_train, y_train)

print("\nClass distribution AFTER SMOTE:")
unique2, counts2 = np.unique(y_train_balanced, return_counts=True)
for u, c in zip(unique2, counts2):
    name = target_encoder.classes_[u]
    old  = dict(zip(unique, counts)).get(u, 0)
    print(f"  {name:<20}: {old:>6,} → {c:>6,} "
          f"{'(synthetic added)' if c > old else ''}")

print(f"\nTotal training samples: {len(X_train):,} "
      f"→ {len(X_train_balanced):,}")

# ── STEP 6 - Train Model ──────────────────────────────────
print("\nSTEP 5 - Training upgraded model on balanced data...")
print("(This may take 3-4 minutes...)")

model_v2 = xgb.XGBClassifier(
    n_estimators     = 300,
    max_depth        = 8,
    learning_rate    = 0.05,
    subsample        = 0.8,
    colsample_bytree = 0.8,
    min_child_weight = 3,
    random_state     = 42,
    eval_metric      = 'mlogloss',
    verbosity        = 0,
    n_jobs           = -1
)

model_v2.fit(X_train_balanced, y_train_balanced)
print("✅ Model trained on balanced data!")

# ── STEP 7 - Evaluate ─────────────────────────────────────
print("\nSTEP 6 - Evaluating...")

y_pred   = model_v2.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"\n🎯 Overall Accuracy : {accuracy * 100:.2f}%")
print(f"   v1 accuracy     : 76.47%")
print(f"   Improvement     : {(accuracy - 0.7647)*100:+.2f}%")

print("\nPer Attack Type Accuracy:")
print("-" * 55)
for i, name in enumerate(target_encoder.classes_):
    mask = y_test == i
    if mask.sum() > 0:
        acc   = accuracy_score(y_test[mask], y_pred[mask])
        total = mask.sum()
        bar   = "█" * int(acc * 20)
        print(f"  {name:<20} {acc*100:>6.1f}%  {bar}")

print("\nFull Classification Report:")
print(classification_report(
    y_test, y_pred,
    target_names=target_encoder.classes_
))

# ── STEP 8 - Confusion Matrix ─────────────────────────────
print("STEP 7 - Generating confusion matrix...")

cm = confusion_matrix(y_test, y_pred)

# Normalize to percentages
cm_pct = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100

fig, axes = plt.subplots(1, 2, figsize=(20, 8))

# Raw numbers
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=target_encoder.classes_,
            yticklabels=target_encoder.classes_,
            ax=axes[0])
axes[0].set_title('Confusion Matrix — Raw Counts',
                   fontweight='bold', fontsize=12)
axes[0].set_ylabel('Actual')
axes[0].set_xlabel('Predicted')
axes[0].tick_params(axis='x', rotation=45)

# Percentages
sns.heatmap(cm_pct, annot=True, fmt='.1f', cmap='Greens',
            xticklabels=target_encoder.classes_,
            yticklabels=target_encoder.classes_,
            ax=axes[1])
axes[1].set_title('Confusion Matrix — Percentages (%)',
                   fontweight='bold', fontsize=12)
axes[1].set_ylabel('Actual')
axes[1].set_xlabel('Predicted')
axes[1].tick_params(axis='x', rotation=45)

plt.suptitle('Multi-Class Threat Detection — Confusion Matrices\n'
             'Diagonal = Correct | Off-diagonal = Mistakes',
             fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('multiclass_confusion_v2.png',
            dpi=150, bbox_inches='tight')
plt.close()
print("✅ Saved → multiclass_confusion_v2.png")

# ── STEP 9 - Save Everything ──────────────────────────────
print("\nSTEP 8 - Saving upgraded model...")

with open('model_multiclass.pkl', 'wb') as f:
    pickle.dump(model_v2, f)
print("✅ model_multiclass.pkl")

with open('target_encoder.pkl', 'wb') as f:
    pickle.dump(target_encoder, f)
print("✅ target_encoder.pkl")

with open('encoders.pkl', 'wb') as f:
    pickle.dump(encoders, f)
print("✅ encoders.pkl")

with open('feature_names.pkl', 'wb') as f:
    pickle.dump(feature_names, f)
print("✅ feature_names.pkl")

X_test.to_csv('X_test_clean.csv', index=False)
y_test_df = pd.DataFrame({
    'label'      : (y_test != target_encoder.transform(['Normal'])[0]
                    ).astype(int),
    'attack_cat' : target_encoder.inverse_transform(y_test)
})
y_test_df.to_csv('y_test_clean.csv', index=False)
print("✅ y_test_clean.csv")

print("\n" + "=" * 60)
print("🎉 LEVEL 1 v2 COMPLETE!")
print("=" * 60)
print(f"\n  Final Accuracy : {accuracy*100:.2f}%")
print(f"  Attack types   : {len(target_encoder.classes_)}")
print(f"  Training size  : {len(X_train_balanced):,} "
      f"(after SMOTE balancing)")
print("\n✅ Ready for Level 1 Upgrade 2 — Model Comparison!")