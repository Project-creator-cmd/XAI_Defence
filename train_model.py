# ============================================================
# Phase 3 - Data Cleaning + Train XGBoost Model
# XAI Defence Project
# ============================================================

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix)
import xgboost as xgb
import pickle
import warnings
warnings.filterwarnings('ignore')

print("=" * 50)
print("STEP 1 - Loading Data")
print("=" * 50)

train_df = pd.read_csv('UNSW_NB15_training-set.csv')
test_df  = pd.read_csv('UNSW_NB15_testing-set.csv')

print(f"Training rows : {len(train_df):,}")
print(f"Testing rows  : {len(test_df):,}")

# ── STEP 2 - Drop columns we don't need ───────────────────
# 'id' is just a row number - useless for AI
# 'attack_cat' is the text label - we use 'label' instead
print("\n" + "=" * 50)
print("STEP 2 - Cleaning Data")
print("=" * 50)

drop_cols = ['id', 'attack_cat']
train_df = train_df.drop(columns=drop_cols)
test_df  = test_df.drop(columns=drop_cols)
print("Dropped 'id' and 'attack_cat' columns")

# ── STEP 3 - Encode text columns ──────────────────────────
# AI models only understand numbers, not text like "udp" or "INT"
# LabelEncoder converts text → numbers
# e.g. "udp"=2, "tcp"=1, "arp"=0

text_columns = ['proto', 'service', 'state']
encoders = {}  # save encoders to reuse later

for col in text_columns:
    le = LabelEncoder()
    # Fit on combined train+test so no unknown values
    combined = pd.concat([train_df[col], test_df[col]])
    le.fit(combined)
    train_df[col] = le.transform(train_df[col])
    test_df[col]  = le.transform(test_df[col])
    encoders[col] = le
    print(f"Encoded '{col}' → numbers")

# ── STEP 4 - Split into Features and Target ────────────────
# X = all input columns (what the AI looks at)
# y = label column (what the AI tries to predict)

X_train = train_df.drop(columns=['label'])
y_train = train_df['label']

X_test  = test_df.drop(columns=['label'])
y_test  = test_df['label']

print(f"\nTraining features shape : {X_train.shape}")
print(f"Testing features shape  : {X_test.shape}")
print(f"Feature names: {list(X_train.columns)}")

# ── STEP 5 - Train XGBoost Model ──────────────────────────
# XGBoost is like a team of 200 decision trees
# Each tree votes, majority wins
# It learns patterns from X_train to predict y_train

print("\n" + "=" * 50)
print("STEP 3 - Training XGBoost Model")
print("(This may take 1-2 minutes...)")
print("=" * 50)

model = xgb.XGBClassifier(
    n_estimators=200,      # 200 decision trees
    max_depth=6,           # how deep each tree can go
    learning_rate=0.1,     # how fast it learns
    random_state=42,       # for reproducibility
    eval_metric='logloss',
    verbosity=0
)

model.fit(X_train, y_train)
print("✅ Model trained successfully!")

# ── STEP 6 - Evaluate the Model ───────────────────────────
print("\n" + "=" * 50)
print("STEP 4 - Model Performance")
print("=" * 50)

y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"\n🎯 Accuracy: {accuracy * 100:.2f}%")

print("\nDetailed Report:")
print(classification_report(y_test, y_pred,
      target_names=['Safe (0)', 'Threat (1)']))

print("Confusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
print(f"  True Safe    correctly identified : {cm[0][0]:,}")
print(f"  Safe wrongly flagged as Threat    : {cm[0][1]:,}")
print(f"  Threat missed (dangerous!)        : {cm[1][0]:,}")
print(f"  Threat correctly caught           : {cm[1][1]:,}")

# ── STEP 7 - Save the Model ───────────────────────────────
# We save the trained model so other scripts can use it
# without retraining every time
print("\n" + "=" * 50)
print("STEP 5 - Saving Model & Data")
print("=" * 50)

# Save model
with open('model.pkl', 'wb') as f:
    pickle.dump(model, f)
print("✅ Model saved → model.pkl")

# Save encoders
with open('encoders.pkl', 'wb') as f:
    pickle.dump(encoders, f)
print("✅ Encoders saved → encoders.pkl")

# Save feature names (needed for SHAP later)
feature_names = list(X_train.columns)
with open('feature_names.pkl', 'wb') as f:
    pickle.dump(feature_names, f)
print("✅ Feature names saved → feature_names.pkl")

# Save cleaned test data for SHAP/LIME later
X_test.to_csv('X_test_clean.csv', index=False)
y_test.to_csv('y_test_clean.csv', index=False)
print("✅ Clean test data saved → X_test_clean.csv")

print("\n🎉 Phase 3 Complete! Model is trained and ready!")
print(f"   Final Accuracy: {accuracy * 100:.2f}%")