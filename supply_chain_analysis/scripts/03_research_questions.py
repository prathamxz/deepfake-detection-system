"""
Supply Chain Analysis - Phase 3: Domain Research Questions & Analysis
Answers 8 business questions with visualizations.
"""

import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

os.makedirs('plots', exist_ok=True)

plt.rcParams.update({'figure.facecolor': 'white', 'axes.facecolor': '#f8f9fa',
                     'axes.grid': True, 'grid.alpha': 0.4, 'font.size': 11})

print("=" * 60)
print("  PHASE 3: RESEARCH QUESTIONS & ANALYSIS")
print("=" * 60)

df = pd.read_csv('data/supply_chain_clean.csv')
print(f"Loaded: {df.shape[0]} rows x {df.shape[1]} columns\n")

# ── Q1: Which product type generates the most revenue? ────────────────────────
print("Q1: Revenue by Product Type")
if 'Product type' in df.columns and 'Revenue generated' in df.columns:
    rev = df.groupby('Product type')['Revenue generated'].agg(['sum', 'mean', 'count'])
    rev.columns = ['Total Revenue', 'Avg Revenue', 'Count']
    rev = rev.sort_values('Total Revenue', ascending=False)
    print(rev.to_string())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    colors = ['#2563EB', '#7C3AED', '#059669']
    rev['Total Revenue'].plot(kind='bar', ax=ax1, color=colors, edgecolor='white')
    ax1.set_title('Total Revenue by Product Type', fontweight='bold')
    ax1.set_ylabel('Total Revenue')
    ax1.tick_params(axis='x', rotation=30)

    wedge_props = dict(width=0.5, edgecolor='white')
    ax2.pie(rev['Total Revenue'], labels=rev.index, autopct='%1.1f%%',
            colors=colors, wedgeprops=wedge_props)
    ax2.set_title('Revenue Share by Product Type', fontweight='bold')
    plt.tight_layout()
    plt.savefig('plots/07_revenue_by_product.png', dpi=150)
    plt.close()
    print("  -> Saved: plots/07_revenue_by_product.png\n")

# ── Q2: Which supplier has the highest defect rate? ───────────────────────────
print("Q2: Defect Rates by Supplier")
if 'Supplier name' in df.columns and 'Defect rates' in df.columns:
    defect = df.groupby('Supplier name')['Defect rates'].agg(['mean', 'max', 'std']).round(4)
    defect.columns = ['Avg Defect Rate', 'Max Defect Rate', 'Std Dev']
    defect = defect.sort_values('Avg Defect Rate', ascending=False)
    print(defect.to_string())

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(defect.index, defect['Avg Defect Rate'],
                  color=['#EF4444' if i == 0 else '#60A5FA' for i in range(len(defect))],
                  edgecolor='white')
    ax.set_title('Average Defect Rate by Supplier', fontweight='bold')
    ax.set_ylabel('Avg Defect Rate')
    ax.tick_params(axis='x', rotation=30)
    # Threshold line
    avg_defect = df['Defect rates'].mean()
    ax.axhline(avg_defect, color='orange', linestyle='--', linewidth=1.5, label=f'Overall avg: {avg_defect:.4f}')
    ax.legend()
    plt.tight_layout()
    plt.savefig('plots/08_defect_by_supplier.png', dpi=150)
    plt.close()
    print("  -> Saved: plots/08_defect_by_supplier.png\n")

# ── Q3: Which transportation mode is most cost-effective? ─────────────────────
print("Q3: Shipping Cost by Transportation Mode")
if 'Transportation modes' in df.columns and 'Shipping costs' in df.columns:
    transport = df.groupby('Transportation modes')['Shipping costs'].agg(['mean', 'sum', 'count'])
    transport.columns = ['Avg Cost', 'Total Cost', 'Shipments']
    transport = transport.sort_values('Avg Cost', ascending=False)
    print(transport.to_string())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    transport['Avg Cost'].plot(kind='barh', ax=ax1, color='#F59E0B', edgecolor='white')
    ax1.set_title('Avg Shipping Cost by Mode', fontweight='bold')
    ax1.set_xlabel('Avg Shipping Cost')

    transport['Shipments'].plot(kind='bar', ax=ax2, color='#8B5CF6', edgecolor='white')
    ax2.set_title('Number of Shipments by Mode', fontweight='bold')
    ax2.set_ylabel('Count')
    ax2.tick_params(axis='x', rotation=30)
    plt.tight_layout()
    plt.savefig('plots/09_transport_mode_analysis.png', dpi=150)
    plt.close()
    print("  -> Saved: plots/09_transport_mode_analysis.png\n")

# ── Q4: Revenue vs Costs scatter ──────────────────────────────────────────────
print("Q4: Revenue vs Manufacturing Costs")
if 'Revenue generated' in df.columns and 'Costs' in df.columns:
    fig, ax = plt.subplots(figsize=(9, 6))
    cat_col = 'Product type' if 'Product type' in df.columns else None
    if cat_col:
        for i, (grp, grp_df) in enumerate(df.groupby(cat_col)):
            colors = ['#2563EB', '#7C3AED', '#059669']
            ax.scatter(grp_df['Costs'], grp_df['Revenue generated'],
                       alpha=0.5, label=grp, color=colors[i % len(colors)], s=30)
        ax.legend()
    else:
        ax.scatter(df['Costs'], df['Revenue generated'], alpha=0.5, color='#2563EB', s=30)
    # Trend line
    z = np.polyfit(df['Costs'].dropna(), df['Revenue generated'].dropna(), 1)
    p = np.poly1d(z)
    x_line = np.linspace(df['Costs'].min(), df['Costs'].max(), 200)
    ax.plot(x_line, p(x_line), 'r--', linewidth=1.5, label='Trend')
    ax.set_xlabel('Total Costs')
    ax.set_ylabel('Revenue Generated')
    ax.set_title('Revenue vs Costs — By Product Type', fontweight='bold')
    ax.legend()
    plt.tight_layout()
    plt.savefig('plots/10_revenue_vs_cost.png', dpi=150)
    plt.close()
    print("  -> Saved: plots/10_revenue_vs_cost.png\n")

# ── Q5: Sales volume by location ─────────────────────────────────────────────
print("Q5: Sales Volume by Location")
if 'Location' in df.columns and 'Number of products sold' in df.columns:
    location_sales = df.groupby('Location')['Number of products sold'].sum().sort_values(ascending=False)
    print(location_sales.to_string())

    fig, ax = plt.subplots(figsize=(9, 5))
    location_sales.plot(kind='bar', color='#0891B2', edgecolor='white', ax=ax)
    ax.set_title('Total Products Sold by Location', fontweight='bold')
    ax.set_ylabel('Products Sold')
    ax.tick_params(axis='x', rotation=30)
    plt.tight_layout()
    plt.savefig('plots/11_sales_by_location.png', dpi=150)
    plt.close()
    print("  -> Saved: plots/11_sales_by_location.png\n")

# ── Q6: Inspection results distribution ───────────────────────────────────────
print("Q6: Inspection Results")
if 'Inspection results' in df.columns:
    insp = df['Inspection results'].value_counts()
    print(insp.to_string())

    fig, ax = plt.subplots(figsize=(6, 5))
    colors_insp = {'Pass': '#22C55E', 'Fail': '#EF4444', 'Pending': '#F59E0B'}
    bar_colors = [colors_insp.get(x, '#60A5FA') for x in insp.index]
    ax.bar(insp.index, insp.values, color=bar_colors, edgecolor='white')
    ax.set_title('Inspection Results Distribution', fontweight='bold')
    ax.set_ylabel('Count')
    for i, v in enumerate(insp.values):
        ax.text(i, v + 5, str(v), ha='center', fontweight='bold')
    plt.tight_layout()
    plt.savefig('plots/12_inspection_results.png', dpi=150)
    plt.close()
    print("  -> Saved: plots/12_inspection_results.png\n")

# ── Q7: Profit margin by product type ────────────────────────────────────────
print("Q7: Profit Analysis")
if 'profit_margin_pct' in df.columns and 'Product type' in df.columns:
    profit_analysis = df.groupby('Product type')['profit_margin_pct'].agg(['mean', 'median', 'std']).round(2)
    profit_analysis.columns = ['Mean Margin %', 'Median Margin %', 'Std Dev']
    print(profit_analysis.to_string())

    fig, ax = plt.subplots(figsize=(9, 5))
    df.boxplot(column='profit_margin_pct', by='Product type', ax=ax,
               patch_artist=True)
    ax.set_title('Profit Margin % Distribution by Product Type', fontweight='bold')
    plt.suptitle('')
    ax.set_ylabel('Profit Margin %')
    ax.set_xlabel('Product Type')
    plt.tight_layout()
    plt.savefig('plots/13_profit_margin_by_product.png', dpi=150)
    plt.close()
    print("  -> Saved: plots/13_profit_margin_by_product.png\n")

# ── Q8: Customer demographics vs revenue ─────────────────────────────────────
print("Q8: Revenue by Customer Demographics")
if 'Customer demographics' in df.columns and 'Revenue generated' in df.columns:
    demo_rev = df.groupby('Customer demographics')['Revenue generated'].agg(['sum', 'mean']).round(2)
    demo_rev.columns = ['Total Revenue', 'Avg Revenue']
    demo_rev = demo_rev.sort_values('Total Revenue', ascending=False)
    print(demo_rev.to_string())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    demo_rev['Total Revenue'].plot(kind='bar', color='#7C3AED', edgecolor='white', ax=ax1)
    ax1.set_title('Total Revenue by Demographics', fontweight='bold')
    ax1.set_ylabel('Total Revenue')
    ax1.tick_params(axis='x', rotation=30)

    demo_rev['Avg Revenue'].plot(kind='bar', color='#059669', edgecolor='white', ax=ax2)
    ax2.set_title('Avg Revenue per Order by Demographics', fontweight='bold')
    ax2.set_ylabel('Avg Revenue')
    ax2.tick_params(axis='x', rotation=30)
    plt.tight_layout()
    plt.savefig('plots/14_revenue_by_demographics.png', dpi=150)
    plt.close()
    print("  -> Saved: plots/14_revenue_by_demographics.png\n")

print("Phase 3 complete! All research question plots saved to plots/")
