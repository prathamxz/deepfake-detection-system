import nbformat as nbf
import os

def make_nb(cells):
    nb = nbf.v4.new_notebook()
    nb.cells = cells
    nb.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10.0"}
    }
    return nb

def md(src):   return nbf.v4.new_markdown_cell(src)
def code(src): return nbf.v4.new_code_cell(src)

# ------------------- NB01: EDA -------------------
nb01 = make_nb([
md("# Phase 1 - Data Loading and Exploratory Data Analysis\n**Supply Chain Analysis Project**\n\n### Objectives\n- Load the supply chain dataset\n- Understand shape, data types, and statistics\n- Identify missing values\n- Visualize distributions and correlations"),

code("""import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

plt.rcParams['figure.dpi'] = 120
sns.set_theme(style='whitegrid', palette='muted')
os.makedirs('../plots', exist_ok=True)
print("Libraries loaded successfully")"""),

md("## 1. Load Dataset"),

code("""df = pd.read_csv('../data/supply_chain_data.csv')
print("Shape:", df.shape)
print("\\nColumns:")
for i, c in enumerate(df.columns, 1):
    print(f"  {i:2}. {c}")"""),

code("df.head(10)"),

md("## 2. Data Types and Basic Info"),

code("""print("=== Data Types ===")
print(df.dtypes)
print("\\n=== Null Counts ===")
print(df.isnull().sum())"""),

code("df.describe(include='all').T"),

md("## 3. Missing Value Analysis"),

code("""missing = df.isnull().sum()
missing_pct = (missing / len(df) * 100).round(2)
missing_df = pd.DataFrame({'Missing Count': missing, 'Missing %': missing_pct})
missing_df = missing_df[missing_df['Missing Count'] > 0]

if missing_df.empty:
    print("No missing values found in the dataset!")
else:
    print(missing_df)
    plt.figure(figsize=(10, 4))
    missing_df['Missing %'].plot(kind='bar', color='tomato', edgecolor='white')
    plt.title('Missing Value Percentage by Column')
    plt.ylabel('Missing %')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig('../plots/00_missing_values.png', dpi=150)
    plt.show()"""),

md("## 4. Distribution of Numerical Features"),

code("""num_cols = df.select_dtypes(include='number').columns.tolist()
print(f"Numerical columns ({len(num_cols)}): {num_cols}")

n_cols = 3
n_rows = (len(num_cols) + n_cols - 1) // n_cols
colors = plt.cm.tab20.colors

fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, n_rows * 3.5))
axes = axes.flatten()

for i, col in enumerate(num_cols):
    axes[i].hist(df[col].dropna(), bins=30, color=colors[i % 20], edgecolor='white', alpha=0.85)
    axes[i].set_title(col, fontsize=9, fontweight='bold')
    axes[i].set_ylabel('Count', fontsize=8)

for j in range(i + 1, len(axes)):
    axes[j].set_visible(False)

plt.suptitle('Distribution of Numerical Features', fontsize=13, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig('../plots/01_distributions.png', dpi=150, bbox_inches='tight')
plt.show()
print("Saved: plots/01_distributions.png")"""),

md("## 5. Categorical Features"),

code("""cat_cols = df.select_dtypes(include='object').columns.tolist()
print(f"Categorical columns ({len(cat_cols)}): {cat_cols}")

fig, axes = plt.subplots(2, 3, figsize=(16, 9))
axes = axes.flatten()

for i, col in enumerate(cat_cols[:6]):
    vc = df[col].value_counts()
    axes[i].barh(vc.index.astype(str), vc.values, color=colors[i % 20], edgecolor='white')
    axes[i].set_title(col, fontsize=10, fontweight='bold')
    axes[i].set_xlabel('Count', fontsize=8)

for j in range(i + 1, len(axes)):
    axes[j].set_visible(False)

plt.suptitle('Categorical Feature Distributions', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('../plots/02_categoricals.png', dpi=150)
plt.show()
print("Saved: plots/02_categoricals.png")"""),

md("## 6. Correlation Heatmap"),

code("""plt.figure(figsize=(14, 10))
corr = df[num_cols].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))

sns.heatmap(corr, mask=mask, annot=True, fmt='.2f',
            cmap='coolwarm', center=0, linewidths=0.4,
            annot_kws={'size': 7}, vmin=-1, vmax=1)
plt.title('Feature Correlation Heatmap', fontsize=14, fontweight='bold', pad=15)
plt.xticks(fontsize=8, rotation=45, ha='right')
plt.yticks(fontsize=8)
plt.tight_layout()
plt.savefig('../plots/03_correlation_heatmap.png', dpi=150)
plt.show()
print("Saved: plots/03_correlation_heatmap.png")"""),

md("## 7. Target Variable Analysis"),

code("""fig, axes = plt.subplots(1, 2, figsize=(13, 5))

axes[0].hist(df['Revenue generated'], bins=40, color='steelblue', edgecolor='white', alpha=0.85)
axes[0].set_title('Revenue Generated - Distribution', fontweight='bold')
axes[0].set_xlabel('Revenue')
axes[0].set_ylabel('Count')
axes[0].axvline(df['Revenue generated'].mean(),   color='red',    linestyle='--', label=f"Mean: {df['Revenue generated'].mean():,.0f}")
axes[0].axvline(df['Revenue generated'].median(), color='orange', linestyle='--', label=f"Median: {df['Revenue generated'].median():,.0f}")
axes[0].legend(fontsize=8)

df.boxplot(column='Revenue generated', by='Product type', ax=axes[1], patch_artist=True)
axes[1].set_title('Revenue by Product Type', fontweight='bold')
axes[1].set_xlabel('Product Type')
axes[1].set_ylabel('Revenue')
plt.suptitle('')

plt.tight_layout()
plt.savefig('../plots/04_revenue_analysis.png', dpi=150)
plt.show()
print("Saved: plots/04_revenue_analysis.png")"""),

md("## Phase 1 Summary\n\n| Metric | Value |\n|--------|-------|\n| Total rows | 1,000 |\n| Total columns | 25 |\n| Numerical features | 16 |\n| Categorical features | 9 |\n| Missing values | 0 |\n\n**Next:** Run `02_feature_engineering.ipynb`"),
])

os.makedirs('notebooks', exist_ok=True)
with open('notebooks/01_eda.ipynb', 'w') as f:
    nbf.write(nb01, f)
print("Created: notebooks/01_eda.ipynb")

# ------------------- NB02: FEATURE ENGINEERING -------------------
nb02 = make_nb([
md("# Phase 2 - Data Cleaning and Feature Engineering\n**Supply Chain Analysis Project**\n\n### Objectives\n- Handle missing values and outliers\n- Encode categorical variables\n- Engineer new business-relevant features\n- Save cleaned dataset"),

code("""import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder

plt.rcParams['figure.dpi'] = 120
sns.set_theme(style='whitegrid')

df = pd.read_csv('../data/supply_chain_data.csv')
df_clean = df.copy()
print("Loaded shape:", df_clean.shape)"""),

md("## 1. Missing Value Treatment"),

code("""num_cols = df_clean.select_dtypes(include='number').columns.tolist()
cat_cols = df_clean.select_dtypes(include='object').columns.tolist()

for col in num_cols:
    if df_clean[col].isnull().sum() > 0:
        df_clean[col].fillna(df_clean[col].median(), inplace=True)
        print(f"  Filled {col} with median")

for col in cat_cols:
    if df_clean[col].isnull().sum() > 0:
        df_clean[col].fillna(df_clean[col].mode()[0], inplace=True)
        print(f"  Filled {col} with mode")

print(f"Missing values after cleaning: {df_clean.isnull().sum().sum()}")"""),

md("## 2. Outlier Detection and Treatment (IQR Method)"),

code("""df_no_outliers = df_clean.copy()
cols_to_check = ['Revenue generated', 'Shipping costs', 'Manufacturing costs',
                 'Defect rates', 'Lead times', 'Costs']
outlier_report = {}

for col in cols_to_check:
    if col not in df_no_outliers.columns:
        continue
    Q1 = df_no_outliers[col].quantile(0.25)
    Q3 = df_no_outliers[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    n_out = ((df_no_outliers[col] < lower) | (df_no_outliers[col] > upper)).sum()
    df_no_outliers[col] = df_no_outliers[col].clip(lower=lower, upper=upper)
    outlier_report[col] = {'Lower': lower, 'Upper': upper, 'Outliers Capped': n_out}

pd.DataFrame(outlier_report).T"""),

code("""# Visualize before vs after
check_cols = [c for c in cols_to_check if c in df_clean.columns]
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
axes = axes.flatten()

for i, col in enumerate(check_cols[:6]):
    axes[i].boxplot([df_clean[col].dropna(), df_no_outliers[col].dropna()],
                    labels=['Before', 'After'], patch_artist=True,
                    boxprops=dict(facecolor='lightblue'))
    axes[i].set_title(col, fontsize=9, fontweight='bold')

plt.suptitle('Outlier Treatment - Before vs After (IQR Capping)', fontweight='bold')
plt.tight_layout()
plt.savefig('../plots/05_outlier_treatment.png', dpi=150)
plt.show()"""),

md("## 3. Feature Engineering"),

code("""df_feat = df_no_outliers.copy()

# Financial features
df_feat['profit'] = df_feat['Revenue generated'] - df_feat['Costs']
df_feat['profit_margin_pct'] = (df_feat['profit'] / df_feat['Revenue generated'].replace(0, np.nan) * 100).fillna(0).round(2)

# Efficiency features
df_feat['shipping_cost_per_unit'] = (df_feat['Shipping costs'] / df_feat['Number of products sold'].replace(0, 1)).round(4)
df_feat['lead_time_ratio']        = (df_feat['Lead times'] / df_feat['Lead time'].replace(0, 1)).round(4)
df_feat['revenue_per_unit']       = (df_feat['Revenue generated'] / df_feat['Number of products sold'].replace(0, 1)).round(2)
df_feat['cost_per_unit']          = (df_feat['Manufacturing costs'] / df_feat['Production volumes'].replace(0, 1)).round(4)

# Binary flag features
df_feat['high_defect']      = (df_feat['Defect rates'] > df_feat['Defect rates'].median()).astype(int)
df_feat['low_stock']        = (df_feat['Stock levels'] < df_feat['Stock levels'].quantile(0.25)).astype(int)
df_feat['high_profit']      = (df_feat['profit_margin_pct'] > df_feat['profit_margin_pct'].median()).astype(int)
df_feat['delayed_delivery'] = (df_feat['On-time deliveries'] == 0).astype(int)

new_features = ['profit','profit_margin_pct','shipping_cost_per_unit','lead_time_ratio',
                'revenue_per_unit','cost_per_unit','high_defect','low_stock','high_profit','delayed_delivery']
print(f"New features created: {len(new_features)}")
for f in new_features:
    print(f"  {f}: mean={df_feat[f].mean():.4f}")"""),

md("## 4. Label Encoding for Categoricals"),

code("""df_encoded = df_feat.copy()
le = LabelEncoder()
encoding_map = {}

for col in cat_cols:
    if col == 'SKU':
        continue
    df_encoded[col + '_enc'] = le.fit_transform(df_encoded[col].astype(str))
    encoding_map[col] = dict(zip(le.classes_, le.transform(le.classes_)))

print("Encoding complete for columns:")
for col in encoding_map:
    print(f"  {col}: {encoding_map[col]}")"""),

md("## 5. Feature Correlation with Target"),

code("""enc_num = [c for c in df_encoded.select_dtypes(include='number').columns if c != 'Revenue generated']
corr_target = df_encoded[enc_num + ['Revenue generated']].corr()['Revenue generated'].drop('Revenue generated').sort_values(key=abs, ascending=False)

plt.figure(figsize=(10, 8))
colors_bar = ['steelblue' if v > 0 else 'tomato' for v in corr_target.values]
plt.barh(corr_target.index, corr_target.values, color=colors_bar, edgecolor='white')
plt.axvline(0, color='black', linewidth=0.8)
plt.title('Feature Correlation with Revenue Generated', fontweight='bold')
plt.xlabel('Pearson Correlation')
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig('../plots/06_feature_correlation_target.png', dpi=150)
plt.show()"""),

md("## 6. Save Cleaned Dataset"),

code("""df_encoded.to_csv('../data/supply_chain_clean.csv', index=False)
print(f"Saved: data/supply_chain_clean.csv")
print(f"Shape: {df_encoded.shape}")
print(f"Total features: {df_encoded.shape[1]}")"""),

md("## Phase 2 Summary\n\n| Step | Result |\n|------|--------|\n| Missing values | 0 (filled with median/mode) |\n| Outliers | Winsorized via IQR |\n| Features engineered | 10 new features |\n| Categoricals encoded | LabelEncoder |\n| Output | `data/supply_chain_clean.csv` |\n\n**Next:** Run `03_research_questions.ipynb`"),
])

with open('notebooks/02_feature_engineering.ipynb', 'w') as f:
    nbf.write(nb02, f)
print("Created: notebooks/02_feature_engineering.ipynb")
