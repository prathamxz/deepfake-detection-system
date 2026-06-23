"""
Supply Chain Analysis - Phase 1: Data Loading & Exploratory Data Analysis
"""

import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

os.makedirs('plots', exist_ok=True)

# ── Style ──────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    'figure.facecolor': 'white',
    'axes.facecolor': '#f8f9fa',
    'axes.grid': True,
    'grid.alpha': 0.4,
    'font.size': 11,
})
PALETTE = '#2563EB'

print("=" * 60)
print("  PHASE 1: DATA LOADING & EDA")
print("=" * 60)

# ── 1. Load data ───────────────────────────────────────────────────────────────
df = pd.read_csv('data/supply_chain_data.csv')
print(f"\nDataset shape: {df.shape[0]} rows x {df.shape[1]} columns")
print("\nColumn names:")
for col in df.columns:
    print(f"  - {col}")

# ── 2. Basic info ──────────────────────────────────────────────────────────────
print("\n--- Data Types ---")
print(df.dtypes)

print("\n--- First 5 Rows ---")
print(df.head().to_string())

print("\n--- Descriptive Statistics ---")
print(df.describe().to_string())

# ── 3. Missing values ──────────────────────────────────────────────────────────
missing = df.isnull().sum()
missing_pct = (df.isnull().sum() / len(df) * 100).round(2)
missing_df = pd.DataFrame({'Count': missing, 'Percentage': missing_pct})
missing_df = missing_df[missing_df['Count'] > 0]

print("\n--- Missing Values ---")
if len(missing_df) > 0:
    print(missing_df)
else:
    print("No missing values found.")

# Plot missing values
if len(missing_df) > 0:
    fig, ax = plt.subplots(figsize=(8, 4))
    missing_df['Percentage'].plot(kind='bar', color='#EF4444', edgecolor='white', ax=ax)
    ax.set_title('Missing Values by Column (%)', fontsize=13, fontweight='bold')
    ax.set_ylabel('Missing %')
    ax.set_xlabel('')
    plt.xticks(rotation=30, ha='right')
    plt.tight_layout()
    plt.savefig('plots/01_missing_values.png', dpi=150)
    plt.close()
    print("  -> Saved: plots/01_missing_values.png")

# ── 4. Numeric distributions ───────────────────────────────────────────────────
num_cols = df.select_dtypes(include='number').columns.tolist()
cat_cols = df.select_dtypes(include='object').columns.tolist()

print(f"\nNumeric columns ({len(num_cols)}): {num_cols}")
print(f"Categorical columns ({len(cat_cols)}): {cat_cols}")

n_plots = min(len(num_cols), 12)
ncols = 3
nrows = (n_plots + ncols - 1) // ncols

fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(16, nrows * 3.5))
axes = axes.flatten()

for i, col in enumerate(num_cols[:n_plots]):
    axes[i].hist(df[col].dropna(), bins=30, color=PALETTE, edgecolor='white', alpha=0.85)
    axes[i].set_title(col, fontsize=10, fontweight='bold')
    axes[i].set_ylabel('Count')
    mean_val = df[col].mean()
    axes[i].axvline(mean_val, color='red', linestyle='--', linewidth=1.2, label=f'Mean={mean_val:.1f}')
    axes[i].legend(fontsize=8)

for j in range(n_plots, len(axes)):
    axes[j].set_visible(False)

plt.suptitle('Numeric Feature Distributions', fontsize=14, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig('plots/02_distributions.png', dpi=150, bbox_inches='tight')
plt.close()
print("  -> Saved: plots/02_distributions.png")

# ── 5. Correlation heatmap ─────────────────────────────────────────────────────
if len(num_cols) > 1:
    corr = df[num_cols].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))

    fig, ax = plt.subplots(figsize=(14, 10))
    sns.heatmap(
        corr, mask=mask, annot=True, fmt='.2f',
        cmap='coolwarm', center=0, linewidths=0.5,
        annot_kws={'size': 9}, ax=ax
    )
    ax.set_title('Feature Correlation Heatmap', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('plots/03_correlation_heatmap.png', dpi=150)
    plt.close()
    print("  -> Saved: plots/03_correlation_heatmap.png")

# ── 6. Categorical value counts ────────────────────────────────────────────────
if cat_cols:
    fig, axes = plt.subplots(nrows=1, ncols=min(len(cat_cols), 3), figsize=(16, 5))
    if len(cat_cols) == 1:
        axes = [axes]

    for i, col in enumerate(cat_cols[:3]):
        vc = df[col].value_counts()
        axes[i].bar(vc.index, vc.values, color='#7C3AED', edgecolor='white', alpha=0.85)
        axes[i].set_title(f'{col}\n(value counts)', fontsize=10, fontweight='bold')
        axes[i].set_ylabel('Count')
        axes[i].tick_params(axis='x', rotation=30)

    plt.tight_layout()
    plt.savefig('plots/04_categorical_counts.png', dpi=150)
    plt.close()
    print("  -> Saved: plots/04_categorical_counts.png")

# ── 7. Box plots for outlier detection ────────────────────────────────────────
key_cols = [c for c in ['Revenue generated', 'Shipping costs', 'Defect rates', 'Lead times'] if c in df.columns]
if key_cols:
    fig, axes = plt.subplots(1, len(key_cols), figsize=(14, 5))
    if len(key_cols) == 1:
        axes = [axes]
    for i, col in enumerate(key_cols):
        axes[i].boxplot(df[col].dropna(), patch_artist=True,
                        boxprops=dict(facecolor='#DBEAFE', color='#1D4ED8'),
                        medianprops=dict(color='#DC2626', linewidth=2))
        axes[i].set_title(col, fontsize=10, fontweight='bold')
        axes[i].set_ylabel('Value')
    plt.suptitle('Outlier Detection - Box Plots', fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig('plots/05_boxplots_outliers.png', dpi=150)
    plt.close()
    print("  -> Saved: plots/05_boxplots_outliers.png")

print("\nPhase 1 complete! All EDA plots saved to plots/")
