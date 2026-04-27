# ============================================================
# Phase 2 - Data Exploration
# XAI Defence Project
# ============================================================

import pandas as pd

# ── Load the datasets ──────────────────────────────────────
# pd.read_csv reads the CSV file into a table called DataFrame
train_df = pd.read_csv('UNSW_NB15_training-set.csv')
test_df  = pd.read_csv('UNSW_NB15_testing-set.csv')

# ── Basic Info ─────────────────────────────────────────────
print("=" * 50)
print("TRAINING SET INFO")
print("=" * 50)
print(f"Rows    : {train_df.shape[0]:,}")
print(f"Columns : {train_df.shape[1]}")

# ── Show first 5 rows ──────────────────────────────────────
print("\nFirst 5 rows of data:")
print(train_df.head())

# ── Show all column names ──────────────────────────────────
print("\n" + "=" * 50)
print("ALL COLUMN NAMES:")
print("=" * 50)
for col in train_df.columns:
    print(f"  - {col}")

# ── Class Distribution ─────────────────────────────────────
# label: 0 = Normal/Safe,  1 = Attack/Threat
print("\n" + "=" * 50)
print("THREAT vs SAFE COUNT:")
print("=" * 50)
counts = train_df['label'].value_counts()
print(f"  Safe   (0) : {counts.get(0, 0):,}")
print(f"  Threat (1) : {counts.get(1, 0):,}")

# ── Attack Categories ──────────────────────────────────────
print("\n" + "=" * 50)
print("ATTACK TYPES FOUND IN DATASET:")
print("=" * 50)
print(train_df['attack_cat'].value_counts())

# ── Missing Values Check ───────────────────────────────────
print("\n" + "=" * 50)
print("MISSING VALUES CHECK:")
print("=" * 50)
missing = train_df.isnull().sum()
missing_cols = missing[missing > 0]
if len(missing_cols) == 0:
    print("  No missing values found! Dataset is clean.")
else:
    print(missing_cols)

# ── Data Types ─────────────────────────────────────────────
print("\n" + "=" * 50)
print("COLUMN DATA TYPES:")
print("=" * 50)
print(train_df.dtypes)

print("\n✅ Phase 2 exploration complete!")