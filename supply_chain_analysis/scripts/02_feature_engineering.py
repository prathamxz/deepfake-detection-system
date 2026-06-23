"""
Supply Chain Analysis - Phase 2: Data Cleaning & Feature Engineering
"""

import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler

os.makedirs('plots', exist_ok=True)
os.makedirs('data', exist_ok=True)

print("=" * 60)
print("  PHASE 2: DATA CLEANING & FEATURE ENGINEERING")
print("=" * 60)

# ── Load data ──────────────────────────────────────────────────────────────────
df = pd.read_csv('data/supply_chain_data.csv')
print(f"\nLoaded: {df.shape[0]} rows x {df.shape[1]} columns")
df_clean = df.copy()

# ── Step 1: Handle missing values ──────────────────────────────────────────────
print("\n--- Step 1: Handling Missing Values ---")
num_cols = df_clean.select_dtypes(include='number').columns.tolist()
cat_cols = df_clean.select_dtypes(include='object').columns.tolist()

before_missing = df_clean.isnull().sum().sum()
print(f"Missing values before: {before_missing}")

for col in num_cols:
    n_missing = df_clean[col].isnull().sum()
    if n_missing > 0:
        median_val = df_clean[col].median()
        df_clean[col].fillna(median_val, inplace=True)
        print(f"  Filled {col}: {n_missing} nulls -> median ({median_val:.2f})")

for col in cat_cols:
    n_missing = df_clean[col].isnull().sum()
    if n_missing > 0:
        mode_val = df_clean[col].mode()[0]
        df_clean[col].fillna(mode_val, inplace=True)
        print(f"  Filled {col}: {n_missing} nulls -> mode ('{mode_val}')")

after_missing = df_clean.isnull().sum().sum()
print(f"Missing values after: {after_missing}")

# ── Step 2: Remove duplicates ──────────────────────────────────────────────────
print("\n--- Step 2: Removing Duplicates ---")
dupes = df_clean.duplicated().sum()
print(f"Duplicate rows found: {dupes}")
if dupes > 0:
    df_clean.drop_duplicates(inplace=True)
    df_clean.reset_index(drop=True, inplace=True)
    print(f"  Removed {dupes} duplicates. Shape now: {df_clean.shape}")

# ── Step 3: Outlier treatment (IQR capping) ───────────────────────────────────
print("\n--- Step 3: Outlier Treatment (IQR Capping) ---")
outlier_cols = [c for c in ['Revenue generated', 'Shipping costs', 'Costs', 'Manufacturing costs'] if c in df_clean.columns]

for col in outlier_cols:
    Q1 = df_clean[col].quantile(0.25)
    Q3 = df_clean[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    n_outliers = ((df_clean[col] < lower) | (df_clean[col] > upper)).sum()
    df_clean[col] = df_clean[col].clip(lower=lower, upper=upper)
    print(f"  {col}: capped {n_outliers} outliers (range: [{lower:.1f}, {upper:.1f}])")

# ── Step 4: Label Encoding ─────────────────────────────────────────────────────
print("\n--- Step 4: Label Encoding ---")
le = LabelEncoder()
label_encoders = {}

for col in cat_cols:
    df_clean[col + '_enc'] = le.fit_transform(df_clean[col].astype(str))
    label_encoders[col] = le
    print(f"  Encoded: {col} -> {col}_enc  (classes: {list(le.classes_[:5])}{'...' if len(le.classes_) > 5 else ''})")

# ── Step 5: Feature Engineering ───────────────────────────────────────────────
print("\n--- Step 5: Feature Engineering ---")

cols = df_clean.columns

# Profit
if 'Revenue generated' in cols and 'Costs' in cols:
    df_clean['profit'] = df_clean['Revenue generated'] - df_clean['Costs']
    df_clean['profit_margin_pct'] = (df_clean['profit'] / df_clean['Revenue generated'].replace(0, np.nan) * 100).round(2)
    print("  Created: profit, profit_margin_pct")

# Revenue per unit
if 'Revenue generated' in cols and 'Number of products sold' in cols:
    df_clean['revenue_per_unit'] = (df_clean['Revenue generated'] / df_clean['Number of products sold'].replace(0, np.nan)).round(2)
    print("  Created: revenue_per_unit")

# Shipping cost per unit
if 'Shipping costs' in cols and 'Number of products sold' in cols:
    df_clean['shipping_cost_per_unit'] = (df_clean['Shipping costs'] / df_clean['Number of products sold'].replace(0, np.nan)).round(2)
    print("  Created: shipping_cost_per_unit")

# Lead time ratio
if 'Lead times' in cols and 'Lead time' in cols:
    df_clean['lead_time_ratio'] = (df_clean['Lead times'] / (df_clean['Lead time'] + 1)).round(3)
    print("  Created: lead_time_ratio")

# Cost efficiency
if 'Revenue generated' in cols and 'Manufacturing costs' in cols:
    df_clean['cost_efficiency'] = (df_clean['Revenue generated'] / df_clean['Manufacturing costs'].replace(0, np.nan)).round(3)
    print("  Created: cost_efficiency")

# Defect severity flag
if 'Defect rates' in cols:
    threshold = df_clean['Defect rates'].median()
    df_clean['high_defect'] = (df_clean['Defect rates'] > threshold).astype(int)
    print(f"  Created: high_defect (threshold={threshold:.4f})")

# Stock status
if 'Stock levels' in cols:
    df_clean['low_stock_flag'] = (df_clean['Stock levels'] < df_clean['Stock levels'].quantile(0.25)).astype(int)
    print("  Created: low_stock_flag")

# On-time delivery (based on shipping time vs lead time)
if 'Shipping times' in cols and 'Lead times' in cols:
    df_clean['on_time_delivery'] = (df_clean['Shipping times'] <= df_clean['Lead times']).astype(int)
    print("  Created: on_time_delivery")

# ── Step 6: Visualize new features ────────────────────────────────────────────
new_num_feats = [c for c in ['profit', 'profit_margin_pct', 'revenue_per_unit',
                               'shipping_cost_per_unit', 'lead_time_ratio', 'cost_efficiency']
                 if c in df_clean.columns]

if new_num_feats:
    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    axes = axes.flatten()
    colors = ['#2563EB', '#7C3AED', '#059669', '#D97706', '#DC2626', '#0891B2']
    for i, col in enumerate(new_num_feats[:6]):
        axes[i].hist(df_clean[col].dropna(), bins=30, color=colors[i], edgecolor='white', alpha=0.85)
        axes[i].set_title(col, fontsize=10, fontweight='bold')
        axes[i].set_ylabel('Count')
    for j in range(len(new_num_feats), 6):
        axes[j].set_visible(False)
    plt.suptitle('Engineered Features - Distributions', fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig('plots/06_engineered_features.png', dpi=150)
    plt.close()
    print("\n  -> Saved: plots/06_engineered_features.png")

# ── Save cleaned dataset ───────────────────────────────────────────────────────
df_clean.to_csv('data/supply_chain_clean.csv', index=False)
print(f"\nCleaned dataset saved: data/supply_chain_clean.csv")
print(f"Final shape: {df_clean.shape[0]} rows x {df_clean.shape[1]} columns")
print(f"New features added: {df_clean.shape[1] - df.shape[1]}")
print("\nPhase 2 complete!")
