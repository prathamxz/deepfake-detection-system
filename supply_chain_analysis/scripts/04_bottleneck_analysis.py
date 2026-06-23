"""
Supply Chain Analysis - Phase 4: Bottleneck Detection & Root Cause Analysis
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
print("  PHASE 4: BOTTLENECK DETECTION & ROOT CAUSE ANALYSIS")
print("=" * 60)

df = pd.read_csv('data/supply_chain_clean.csv')
print(f"Loaded: {df.shape[0]} rows x {df.shape[1]} columns\n")

# ── 1. Lead time bottleneck by route ──────────────────────────────────────────
print("--- Bottleneck 1: Lead Time by Route ---")
if 'Routes' in df.columns and 'Lead times' in df.columns:
    lead_route = df.groupby('Routes')['Lead times'].agg(['mean', 'max', 'std']).round(2)
    lead_route.columns = ['Avg Lead Time', 'Max Lead Time', 'Std Dev']
    lead_route = lead_route.sort_values('Avg Lead Time', ascending=False)
    print(lead_route.to_string())
    print(f"\nWorst route: {lead_route.index[0]} (avg {lead_route['Avg Lead Time'].iloc[0]:.1f} days)")
    print(f"Best route:  {lead_route.index[-1]} (avg {lead_route['Avg Lead Time'].iloc[-1]:.1f} days)")

    fig, ax = plt.subplots(figsize=(9, 5))
    x = range(len(lead_route))
    ax.bar(x, lead_route['Avg Lead Time'], color='#EF4444', edgecolor='white', label='Avg Lead Time')
    ax.errorbar(x, lead_route['Avg Lead Time'], yerr=lead_route['Std Dev'],
                fmt='none', color='#374151', capsize=5, linewidth=1.5)
    ax.set_xticks(x)
    ax.set_xticklabels(lead_route.index, rotation=30)
    ax.set_title('Lead Time Bottleneck by Route (with Std Dev)', fontweight='bold')
    ax.set_ylabel('Lead Time (days)')
    overall_avg = df['Lead times'].mean()
    ax.axhline(overall_avg, color='orange', linestyle='--', linewidth=1.5,
               label=f'Overall avg: {overall_avg:.1f}')
    ax.legend()
    plt.tight_layout()
    plt.savefig('plots/15_lead_time_bottleneck.png', dpi=150)
    plt.close()
    print("  -> Saved: plots/15_lead_time_bottleneck.png\n")

# ── 2. Shipping time vs lead time (on-time analysis) ─────────────────────────
print("--- Bottleneck 2: On-Time Delivery Analysis ---")
if 'on_time_delivery' in df.columns:
    on_time_rate = df['on_time_delivery'].mean() * 100
    late_rate = 100 - on_time_rate
    print(f"On-time delivery rate: {on_time_rate:.1f}%")
    print(f"Late delivery rate:    {late_rate:.1f}%")

    if 'Routes' in df.columns:
        route_ontime = df.groupby('Routes')['on_time_delivery'].mean() * 100
        route_ontime = route_ontime.sort_values()
        print("\nOn-time rate by route:")
        print(route_ontime.round(1).to_string())

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
        ax1.pie([on_time_rate, late_rate], labels=['On-Time', 'Late'],
                autopct='%1.1f%%', colors=['#22C55E', '#EF4444'],
                wedgeprops=dict(width=0.5, edgecolor='white'))
        ax1.set_title('Overall Delivery Performance', fontweight='bold')

        colors_bar = ['#22C55E' if v >= 70 else '#F59E0B' if v >= 50 else '#EF4444'
                      for v in route_ontime.values]
        ax2.barh(route_ontime.index, route_ontime.values, color=colors_bar, edgecolor='white')
        ax2.set_title('On-Time Rate by Route (%)', fontweight='bold')
        ax2.set_xlabel('On-Time %')
        ax2.axvline(70, color='red', linestyle='--', linewidth=1.2, label='70% threshold')
        ax2.legend()
        plt.tight_layout()
        plt.savefig('plots/16_ontime_delivery_analysis.png', dpi=150)
        plt.close()
        print("  -> Saved: plots/16_ontime_delivery_analysis.png\n")

# ── 3. Root cause: Defect rate vs cost ────────────────────────────────────────
print("--- Root Cause 1: Defect Rate vs Manufacturing Cost ---")
if 'Defect rates' in df.columns and 'Manufacturing costs' in df.columns:
    corr_val = df['Defect rates'].corr(df['Manufacturing costs'])
    print(f"Correlation (Defect rates vs Manufacturing costs): {corr_val:.4f}")

    fig, ax = plt.subplots(figsize=(9, 6))
    sc = ax.scatter(df['Manufacturing costs'], df['Defect rates'],
                    alpha=0.5, c=df['Manufacturing costs'],
                    cmap='RdYlGn_r', s=25)
    plt.colorbar(sc, ax=ax, label='Manufacturing Costs')
    valid = df[["Manufacturing costs","Defect rates"]].dropna(); z = np.polyfit(valid["Manufacturing costs"], valid["Defect rates"], 1)
    p = np.poly1d(z)
    x_line = np.linspace(valid["Manufacturing costs"].min(), valid["Manufacturing costs"].max(), 200)
    ax.plot(x_line, p(x_line), 'r--', linewidth=2, label=f'Trend (r={corr_val:.2f})')
    ax.set_xlabel('Manufacturing Costs')
    ax.set_ylabel('Defect Rate')
    ax.set_title('Root Cause: Defect Rate vs Manufacturing Cost', fontweight='bold')
    ax.legend()
    plt.tight_layout()
    plt.savefig('plots/17_defect_vs_cost_rca.png', dpi=150)
    plt.close()
    print("  -> Saved: plots/17_defect_vs_cost_rca.png\n")

# ── 4. Stock level crisis detection ───────────────────────────────────────────
print("--- Bottleneck 3: Stock Level Analysis ---")
if 'Stock levels' in df.columns:
    q25 = df['Stock levels'].quantile(0.25)
    critical_stock = df[df['Stock levels'] < q25]
    print(f"Total products with critically low stock (<Q1={q25:.0f}): {len(critical_stock)}")

    if 'Product type' in df.columns:
        stock_by_product = df.groupby('Product type')['Stock levels'].agg(['mean', 'min', 'max']).round(1)
        stock_by_product.columns = ['Avg Stock', 'Min Stock', 'Max Stock']
        print("\nStock levels by product type:")
        print(stock_by_product.to_string())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    ax1.hist(df['Stock levels'], bins=30, color='#0891B2', edgecolor='white', alpha=0.85)
    ax1.axvline(q25, color='red', linestyle='--', linewidth=2, label=f'Critical threshold: {q25:.0f}')
    ax1.set_title('Stock Level Distribution', fontweight='bold')
    ax1.set_xlabel('Stock Level')
    ax1.set_ylabel('Count')
    ax1.legend()

    if 'Revenue generated' in df.columns:
        sc2 = ax2.scatter(df['Stock levels'], df['Revenue generated'],
                          alpha=0.4, c=df['Stock levels'], cmap='RdYlGn', s=25)
        plt.colorbar(sc2, ax=ax2, label='Stock Level')
        ax2.axvline(q25, color='red', linestyle='--', linewidth=2, label='Critical threshold')
        ax2.set_xlabel('Stock Levels')
        ax2.set_ylabel('Revenue Generated')
        ax2.set_title('Stock Levels vs Revenue', fontweight='bold')
        ax2.legend()
    plt.tight_layout()
    plt.savefig('plots/18_stock_analysis.png', dpi=150)
    plt.close()
    print("  -> Saved: plots/18_stock_analysis.png\n")

# ── 5. High-cost route identification ─────────────────────────────────────────
print("--- Bottleneck 4: Cost Efficiency by Route & Mode ---")
if 'Routes' in df.columns and 'Shipping costs' in df.columns:
    route_costs = df.groupby(['Routes', 'Transportation modes'])['Shipping costs'].mean().unstack(fill_value=0).round(2)
    print("Avg shipping cost by Route x Mode:")
    print(route_costs.to_string())

    if not route_costs.empty:
        fig, ax = plt.subplots(figsize=(11, 6))
        route_costs.plot(kind='bar', ax=ax, edgecolor='white',
                         color=['#2563EB', '#7C3AED', '#059669', '#D97706'])
        ax.set_title('Avg Shipping Cost: Route vs Transportation Mode', fontweight='bold')
        ax.set_ylabel('Avg Shipping Cost')
        ax.set_xlabel('Route')
        ax.tick_params(axis='x', rotation=30)
        ax.legend(title='Transport Mode', bbox_to_anchor=(1.01, 1), loc='upper left')
        plt.tight_layout()
        plt.savefig('plots/19_cost_route_mode.png', dpi=150)
        plt.close()
        print("  -> Saved: plots/19_cost_route_mode.png\n")

# ── 6. Supplier performance scorecard ─────────────────────────────────────────
print("--- Root Cause 2: Supplier Performance Scorecard ---")
if 'Supplier name' in df.columns:
    score_cols = {}
    if 'Defect rates' in df.columns:
        score_cols['Avg Defect Rate'] = df.groupby('Supplier name')['Defect rates'].mean()
    if 'Lead times' in df.columns:
        score_cols['Avg Lead Time'] = df.groupby('Supplier name')['Lead times'].mean()
    if 'Shipping costs' in df.columns:
        score_cols['Avg Shipping Cost'] = df.groupby('Supplier name')['Shipping costs'].mean()
    if 'Revenue generated' in df.columns:
        score_cols['Avg Revenue'] = df.groupby('Supplier name')['Revenue generated'].mean()

    if score_cols:
        scorecard = pd.DataFrame(score_cols).round(2)
        print("Supplier Performance Scorecard:")
        print(scorecard.to_string())

        # Heatmap of normalized scorecard
        from sklearn.preprocessing import MinMaxScaler
        scaler_norm = MinMaxScaler()
        scorecard_norm = pd.DataFrame(
            scaler_norm.fit_transform(scorecard),
            index=scorecard.index,
            columns=scorecard.columns
        )

        fig, ax = plt.subplots(figsize=(10, 5))
        sns.heatmap(scorecard_norm, annot=scorecard.values, fmt='.1f',
                    cmap='RdYlGn_r', ax=ax, linewidths=0.5,
                    annot_kws={'size': 10})
        ax.set_title('Supplier Performance Scorecard (normalized)', fontweight='bold')
        plt.tight_layout()
        plt.savefig('plots/20_supplier_scorecard.png', dpi=150)
        plt.close()
        print("  -> Saved: plots/20_supplier_scorecard.png\n")

print("Phase 4 complete! All bottleneck plots saved to plots/")
