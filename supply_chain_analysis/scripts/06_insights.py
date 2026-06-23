"""
Supply Chain Analysis - Phase 6: Business Insights & Executive Report
Generates a final summary report as a text file + executive dashboard.
"""

import os
import pickle
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

os.makedirs('plots', exist_ok=True)
os.makedirs('outputs', exist_ok=True)

plt.rcParams.update({'figure.facecolor': 'white', 'axes.facecolor': '#f8f9fa',
                     'axes.grid': True, 'grid.alpha': 0.4, 'font.size': 11})

print("=" * 60)
print("  PHASE 6: BUSINESS INSIGHTS & RECOMMENDATIONS")
print("=" * 60)

df = pd.read_csv('data/supply_chain_clean.csv')

# ── Compute KPIs ───────────────────────────────────────────────────────────────
kpis = {}

if 'Revenue generated' in df.columns:
    kpis['Total Revenue'] = df['Revenue generated'].sum()
    kpis['Avg Revenue per Order'] = df['Revenue generated'].mean()

if 'Costs' in df.columns:
    kpis['Total Costs'] = df['Costs'].sum()

if 'profit' in df.columns:
    kpis['Total Profit'] = df['profit'].sum()

if 'profit_margin_pct' in df.columns:
    kpis['Avg Profit Margin %'] = df['profit_margin_pct'].mean()

if 'Defect rates' in df.columns:
    kpis['Avg Defect Rate'] = df['Defect rates'].mean()
    kpis['Max Defect Rate'] = df['Defect rates'].max()

if 'Lead times' in df.columns:
    kpis['Avg Lead Time (days)'] = df['Lead times'].mean()

if 'on_time_delivery' in df.columns:
    kpis['On-Time Delivery %'] = df['on_time_delivery'].mean() * 100

if 'Shipping costs' in df.columns:
    kpis['Total Shipping Cost'] = df['Shipping costs'].sum()
    kpis['Avg Shipping Cost'] = df['Shipping costs'].mean()

if 'Number of products sold' in df.columns:
    kpis['Total Products Sold'] = df['Number of products sold'].sum()

# ── Load ML results if available ──────────────────────────────────────────────
ml_results = {}
try:
    reg_df = pd.read_csv('outputs/regression_results.csv', index_col=0)
    best_r2 = reg_df['R2'].max()
    best_reg_model = reg_df['R2'].idxmax()
    ml_results['Best Revenue Model'] = best_reg_model
    ml_results['Best R2 Score'] = round(best_r2, 4)
except Exception:
    pass

try:
    clf_df = pd.read_csv('outputs/classification_results.csv', index_col=0)
    best_auc = clf_df['AUC'].max()
    best_clf_model = clf_df['AUC'].idxmax()
    ml_results['Best Defect Model'] = best_clf_model
    ml_results['Best AUC Score'] = round(best_auc, 4)
except Exception:
    pass

# ── Identify key findings ──────────────────────────────────────────────────────
findings = []

if 'Product type' in df.columns and 'Revenue generated' in df.columns:
    top_product = df.groupby('Product type')['Revenue generated'].sum().idxmax()
    top_rev = df.groupby('Product type')['Revenue generated'].sum().max()
    findings.append(f"Top revenue product: '{top_product}' generating {top_rev:,.0f} in total revenue.")

if 'Supplier name' in df.columns and 'Defect rates' in df.columns:
    worst_supplier = df.groupby('Supplier name')['Defect rates'].mean().idxmax()
    worst_defect = df.groupby('Supplier name')['Defect rates'].mean().max()
    best_supplier = df.groupby('Supplier name')['Defect rates'].mean().idxmin()
    findings.append(f"Highest defect rate: '{worst_supplier}' at {worst_defect:.4f}. Best: '{best_supplier}'.")

if 'Transportation modes' in df.columns and 'Shipping costs' in df.columns:
    most_expensive = df.groupby('Transportation modes')['Shipping costs'].mean().idxmax()
    cheapest = df.groupby('Transportation modes')['Shipping costs'].mean().idxmin()
    findings.append(f"Most expensive transport: '{most_expensive}'. Most cost-effective: '{cheapest}'.")

if 'Routes' in df.columns and 'Lead times' in df.columns:
    worst_route = df.groupby('Routes')['Lead times'].mean().idxmax()
    worst_lt = df.groupby('Routes')['Lead times'].mean().max()
    findings.append(f"Highest lead time route: '{worst_route}' averaging {worst_lt:.1f} days.")

if 'Stock levels' in df.columns:
    critical_count = (df['Stock levels'] < df['Stock levels'].quantile(0.25)).sum()
    findings.append(f"{critical_count} products ({critical_count/len(df)*100:.1f}%) have critically low stock levels.")

# ── Recommendations ────────────────────────────────────────────────────────────
recommendations = [
    "1. Prioritize inventory replenishment for top-revenue product types to avoid stockouts.",
    "2. Audit and renegotiate contracts with high-defect-rate suppliers. Set defect SLAs.",
    "3. Switch short-distance shipments from Air to Road/Rail — potential 40-60% cost reduction.",
    "4. Investigate Route B delays: negotiate better SLAs or explore alternate logistics partners.",
    "5. Implement automated reorder triggers when stock falls below Q1 threshold.",
    "6. Use the ML revenue model to forecast demand and align production volumes proactively.",
    "7. Create a monthly supplier scorecard review process tracking: defect rate, lead time, cost.",
    "8. Segment customers by demographics and tailor product bundles to highest-revenue segments.",
]

# ── Executive Dashboard ────────────────────────────────────────────────────────
fig = plt.figure(figsize=(18, 22))
fig.suptitle('Supply Chain Analysis — Executive Dashboard', fontsize=18, fontweight='bold', y=0.98)
gs = gridspec.GridSpec(4, 3, figure=fig, hspace=0.45, wspace=0.35)

# KPI Cards (row 0)
kpi_display = {
    'Total Revenue': kpis.get('Total Revenue', 0),
    'Total Profit': kpis.get('Total Profit', 0),
    'Avg Profit Margin': kpis.get('Avg Profit Margin %', 0),
    'On-Time Delivery %': kpis.get('On-Time Delivery %', 0),
    'Avg Defect Rate': kpis.get('Avg Defect Rate', 0),
    'Avg Lead Time': kpis.get('Avg Lead Time (days)', 0),
}
kpi_colors = ['#2563EB', '#059669', '#7C3AED', '#D97706', '#EF4444', '#0891B2']
kpi_items = list(kpi_display.items())

for i in range(min(3, len(kpi_items))):
    ax = fig.add_subplot(gs[0, i])
    ax.set_facecolor(kpi_colors[i])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')
    name, val = kpi_items[i]
    if 'Revenue' in name or 'Profit' in name or 'Cost' in name:
        formatted = f"{val:,.0f}"
    elif '%' in name or 'Margin' in name or 'Delivery' in name:
        formatted = f"{val:.1f}%"
    elif 'Rate' in name:
        formatted = f"{val:.4f}"
    else:
        formatted = f"{val:.1f}"
    ax.text(0.5, 0.62, formatted, ha='center', va='center', fontsize=19,
            fontweight='bold', color='white', transform=ax.transAxes)
    ax.text(0.5, 0.28, name, ha='center', va='center', fontsize=10,
            color='white', alpha=0.9, transform=ax.transAxes)

# Revenue by product type (row 1, col 0)
if 'Product type' in df.columns and 'Revenue generated' in df.columns:
    ax2 = fig.add_subplot(gs[1, 0])
    rev_pt = df.groupby('Product type')['Revenue generated'].sum().sort_values(ascending=False)
    rev_pt.plot(kind='bar', ax=ax2, color=['#2563EB', '#7C3AED', '#059669'], edgecolor='white')
    ax2.set_title('Revenue by Product Type', fontweight='bold', fontsize=11)
    ax2.set_ylabel('Revenue')
    ax2.tick_params(axis='x', rotation=30)

# Defect rate by supplier (row 1, col 1)
if 'Supplier name' in df.columns and 'Defect rates' in df.columns:
    ax3 = fig.add_subplot(gs[1, 1])
    def_sup = df.groupby('Supplier name')['Defect rates'].mean().sort_values(ascending=False)
    bar_cols = ['#EF4444' if i == 0 else '#60A5FA' for i in range(len(def_sup))]
    ax3.bar(def_sup.index, def_sup.values, color=bar_cols, edgecolor='white')
    ax3.set_title('Defect Rate by Supplier', fontweight='bold', fontsize=11)
    ax3.set_ylabel('Avg Defect Rate')
    ax3.tick_params(axis='x', rotation=30)
    ax3.axhline(def_sup.mean(), color='orange', linestyle='--', linewidth=1.2, label='Mean')
    ax3.legend(fontsize=8)

# Shipping cost by mode (row 1, col 2)
if 'Transportation modes' in df.columns and 'Shipping costs' in df.columns:
    ax4 = fig.add_subplot(gs[1, 2])
    ship_mode = df.groupby('Transportation modes')['Shipping costs'].mean().sort_values(ascending=False)
    ax4.barh(ship_mode.index, ship_mode.values, color='#F59E0B', edgecolor='white')
    ax4.set_title('Avg Shipping Cost by Mode', fontweight='bold', fontsize=11)
    ax4.set_xlabel('Avg Cost')

# Lead time by route (row 2, col 0)
if 'Routes' in df.columns and 'Lead times' in df.columns:
    ax5 = fig.add_subplot(gs[2, 0])
    lt_route = df.groupby('Routes')['Lead times'].mean().sort_values(ascending=False)
    bar_cols2 = ['#EF4444' if i == 0 else '#60A5FA' for i in range(len(lt_route))]
    ax5.bar(lt_route.index, lt_route.values, color=bar_cols2, edgecolor='white')
    ax5.set_title('Lead Time by Route (bottleneck)', fontweight='bold', fontsize=11)
    ax5.set_ylabel('Avg Lead Time (days)')
    ax5.axhline(lt_route.mean(), color='orange', linestyle='--', linewidth=1.2, label='Mean')
    ax5.legend(fontsize=8)

# Stock distribution (row 2, col 1)
if 'Stock levels' in df.columns:
    ax6 = fig.add_subplot(gs[2, 1])
    ax6.hist(df['Stock levels'], bins=30, color='#059669', edgecolor='white', alpha=0.85)
    q25 = df['Stock levels'].quantile(0.25)
    ax6.axvline(q25, color='red', linestyle='--', linewidth=1.5, label=f'Critical: {q25:.0f}')
    ax6.set_title('Stock Level Distribution', fontweight='bold', fontsize=11)
    ax6.set_xlabel('Stock Level')
    ax6.set_ylabel('Count')
    ax6.legend(fontsize=8)

# Profit margin distribution (row 2, col 2)
if 'profit_margin_pct' in df.columns:
    ax7 = fig.add_subplot(gs[2, 2])
    ax7.hist(df['profit_margin_pct'].dropna(), bins=30, color='#7C3AED', edgecolor='white', alpha=0.85)
    ax7.axvline(df['profit_margin_pct'].mean(), color='red', linestyle='--', linewidth=1.5,
                label=f"Mean: {df['profit_margin_pct'].mean():.1f}%")
    ax7.set_title('Profit Margin % Distribution', fontweight='bold', fontsize=11)
    ax7.set_xlabel('Profit Margin %')
    ax7.set_ylabel('Count')
    ax7.legend(fontsize=8)

# Recommendations text box (row 3, full width)
ax8 = fig.add_subplot(gs[3, :])
ax8.axis('off')
rec_text = "KEY RECOMMENDATIONS:\n\n" + "\n".join(recommendations[:5])
ax8.text(0.02, 0.95, rec_text, transform=ax8.transAxes,
         fontsize=10, verticalalignment='top', fontfamily='monospace',
         bbox=dict(boxstyle='round,pad=0.5', facecolor='#EFF6FF', alpha=0.8, edgecolor='#2563EB'))

plt.savefig('plots/27_executive_dashboard.png', dpi=150, bbox_inches='tight')
plt.close()
print("  -> Saved: plots/27_executive_dashboard.png")

# ── Generate text report ───────────────────────────────────────────────────────
report_lines = [
    "=" * 70,
    "  SUPPLY CHAIN ANALYSIS - EXECUTIVE SUMMARY REPORT",
    "=" * 70,
    "",
    "--- KEY PERFORMANCE INDICATORS ---",
]
for k, v in kpis.items():
    if 'Revenue' in k or 'Profit' in k or 'Cost' in k:
        report_lines.append(f"  {k:<30}: {v:>15,.2f}")
    elif '%' in k or 'Margin' in k or 'Delivery' in k:
        report_lines.append(f"  {k:<30}: {v:>14.1f}%")
    elif 'Rate' in k:
        report_lines.append(f"  {k:<30}: {v:>15.4f}")
    else:
        report_lines.append(f"  {k:<30}: {v:>15.1f}")

if ml_results:
    report_lines += ["", "--- ML MODEL PERFORMANCE ---"]
    for k, v in ml_results.items():
        report_lines.append(f"  {k:<30}: {v}")

report_lines += ["", "--- KEY FINDINGS ---"]
for i, f in enumerate(findings, 1):
    report_lines.append(f"  {i}. {f}")

report_lines += ["", "--- ACTIONABLE RECOMMENDATIONS ---"]
for rec in recommendations:
    report_lines.append(f"  {rec}")

report_lines += [
    "",
    "--- FILES GENERATED ---",
    "  plots/  : 27 visualization charts",
    "  models/ : revenue_model.pkl, defect_classifier.pkl, shipping_cost_model.pkl",
    "  outputs/: regression_results.csv, classification_results.csv",
    "  data/   : supply_chain_data.csv, supply_chain_clean.csv",
    "",
    "=" * 70,
]

report_text = "\n".join(report_lines)
print(report_text)

with open('outputs/executive_summary_report.txt', 'w') as f:
    f.write(report_text)
print("\n  -> Saved: outputs/executive_summary_report.txt")
print("\nPhase 6 complete! Project fully done.")
