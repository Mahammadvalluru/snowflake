"""
=============================================================
STEP 5 — INVENTORY RECOMMENDATIONS
Snitch Fashion | Reorder Points, Safety Stock, ABC Analysis
Full inventory management decision system
=============================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import warnings
warnings.filterwarnings('ignore')

DATA_PATH       = "data/snitch_sales_raw.csv"
PRED_MONTH_PATH = "outputs/prediction_next_month_jan2025.csv"
PRED_ANNUAL_PATH= "outputs/prediction_annual_2025.csv"
OUTPUT_PATH     = "outputs/"
PLOT_PATH       = "plots/"
BRAND_COLOR     = "#E94560"
PALETTE         = ["#E94560","#1A1A2E","#16213E","#F0A500","#0F3460","#533483"]

plt.rcParams.update({'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False})

print("=" * 60)
print("  SNITCH FASHION — INVENTORY RECOMMENDATIONS")
print("=" * 60)

raw        = pd.read_csv(DATA_PATH, parse_dates=['date'])
pred_month = pd.read_csv(PRED_MONTH_PATH)
pred_annual= pd.read_csv(PRED_ANNUAL_PATH)

# ── 1. Core Inventory Metrics ────────────────────────────────
print("\n── COMPUTING INVENTORY METRICS ──")

# Per-SKU metrics from 5-year history
sku_inv = raw.groupby(['sku_id','product_name','category','color']).agg(
    avg_daily_demand  = ('net_units_sold', 'mean'),
    std_daily_demand  = ('net_units_sold', 'std'),
    total_units_sold  = ('net_units_sold', 'sum'),
    total_revenue     = ('revenue', 'sum'),
    avg_price         = ('selling_price', 'mean'),
    avg_lead_time     = ('lead_time_days', 'mean'),
    avg_closing_stock = ('closing_stock', 'mean'),
    total_reorders    = ('reorder_triggered', 'sum'),
    stockout_events   = ('reorder_triggered', 'sum'),
    max_daily_demand  = ('net_units_sold', 'max'),
).reset_index()

# Ordering & holding cost assumptions (₹)
sku_inv['ordering_cost']   = 500   # ₹ per order placed
sku_inv['holding_cost_pct']= 0.20  # 20% of unit price per year

# ── 2. Safety Stock ──────────────────────────────────────────
# Z=1.65 → 95% service level
Z = 1.65
sku_inv['safety_stock'] = (
    Z * sku_inv['std_daily_demand'].fillna(1) * np.sqrt(sku_inv['avg_lead_time'])
).round(0).astype(int).clip(lower=1)

# ── 3. Reorder Point ─────────────────────────────────────────
sku_inv['reorder_point'] = (
    sku_inv['avg_daily_demand'] * sku_inv['avg_lead_time'] + sku_inv['safety_stock']
).round(0).astype(int).clip(lower=1)

# ── 4. Economic Order Quantity (EOQ) ─────────────────────────
annual_demand = sku_inv['avg_daily_demand'] * 365
holding_cost  = sku_inv['avg_price'] * sku_inv['holding_cost_pct']
sku_inv['eoq'] = (
    np.sqrt(2 * annual_demand * sku_inv['ordering_cost'] / holding_cost.clip(lower=1))
).round(0).astype(int).clip(lower=1)

# ── 5. Days of Inventory / Stock Cover ───────────────────────
sku_inv['days_of_inventory'] = (
    sku_inv['avg_closing_stock'] / sku_inv['avg_daily_demand'].clip(lower=0.01)
).round(1)

# ── 6. Inventory Turnover ────────────────────────────────────
# Turnover = Cost of Goods / Avg Inventory Value
sku_inv['inventory_turnover'] = (
    sku_inv['total_units_sold'] / (sku_inv['avg_closing_stock'].clip(lower=1))
).round(2)

# ── 7. ABC Classification ─────────────────────────────────────
print("\n── ABC CLASSIFICATION ──")
sku_rev = sku_inv.sort_values('total_revenue', ascending=False).reset_index(drop=True)
sku_rev['cum_rev_pct'] = sku_rev['total_revenue'].cumsum() / sku_rev['total_revenue'].sum() * 100
sku_rev['abc_class'] = sku_rev['cum_rev_pct'].apply(
    lambda x: 'A' if x <= 70 else ('B' if x <= 90 else 'C'))

abc_summary = sku_rev.groupby('abc_class').agg(
    sku_count=('sku_id','count'),
    revenue=('total_revenue','sum'),
    units=('total_units_sold','sum'),
).reset_index()
abc_summary['rev_pct']  = (abc_summary['revenue']  / abc_summary['revenue'].sum()  * 100).round(1)
abc_summary['unit_pct'] = (abc_summary['units']     / abc_summary['units'].sum()    * 100).round(1)
abc_summary['sku_pct']  = (abc_summary['sku_count'] / abc_summary['sku_count'].sum()* 100).round(1)

print(abc_summary.to_string(index=False))

# ── 8. XYZ Classification (demand variability) ───────────────
sku_inv['cv'] = sku_inv['std_daily_demand'] / sku_inv['avg_daily_demand'].clip(lower=0.01)
sku_inv['xyz_class'] = sku_inv['cv'].apply(
    lambda c: 'X' if c < 0.5 else ('Y' if c < 1.0 else 'Z'))
print("\n── XYZ CLASSIFICATION (Demand Variability) ──")
print(sku_inv['xyz_class'].value_counts().to_string())

# ── 9. Combined ABC-XYZ Matrix ───────────────────────────────
sku_full = sku_rev.merge(sku_inv[['sku_id','xyz_class','safety_stock',
                                   'reorder_point','eoq','days_of_inventory',
                                   'inventory_turnover','cv']], on='sku_id', how='left')
sku_full['abc_xyz'] = sku_full['abc_class'] + sku_full['xyz_class']

matrix = sku_full.groupby('abc_xyz').agg(
    count=('sku_id','count'),
    avg_rev=('total_revenue','mean'),
).reset_index()
print("\n── ABC-XYZ MATRIX ──")
print(matrix.sort_values('abc_xyz').to_string(index=False))

# ── 10. Policy Recommendations ───────────────────────────────
policy_map = {
    'AX': 'Continuous review, tight control, weekly replenishment',
    'AY': 'Fixed-period review, moderate safety stock, bi-weekly',
    'AZ': 'High safety stock, frequent monitoring, buffer stock',
    'BX': 'Monthly review, standard EOQ ordering',
    'BY': 'Monthly review, moderate safety stock',
    'BZ': 'Flexible ordering, consignment stock if possible',
    'CX': 'Quarterly bulk orders, minimal monitoring',
    'CY': 'Quarterly review, consider rationalizing',
    'CZ': 'Consider discontinuing or make-to-order only',
}
sku_full['policy'] = sku_full['abc_xyz'].map(policy_map).fillna('Standard review')

# ── 11. Stock Status Alert ───────────────────────────────────
def get_stock_status(r):
    closing = r.get('avg_closing_stock', 0)
    rp = r.get('reorder_point_x', r.get('reorder_point_y', r.get('reorder_point', 10)))
    if closing < rp * 0.5:
        return '🔴 CRITICAL - Reorder NOW'
    elif closing < rp:
        return '🟡 LOW - Monitor closely'
    return '🟢 OK - Sufficient stock'

sku_full['stock_status'] = sku_full.apply(get_stock_status, axis=1)

critical = sku_full[sku_full['stock_status'].str.startswith('🔴')]
low      = sku_full[sku_full['stock_status'].str.startswith('🟡')]
print(f"\n   🔴 Critical reorder SKUs : {len(critical):,}")
print(f"   🟡 Low stock SKUs         : {len(low):,}")
print(f"   🟢 OK SKUs                : {len(sku_full) - len(critical) - len(low):,}")

# ── 12. Category-Level Recommendations ───────────────────────
cat_inv = raw.groupby('category').agg(
    avg_daily_demand = ('net_units_sold','mean'),
    std_demand       = ('net_units_sold','std'),
    avg_lead_time    = ('lead_time_days','mean'),
    total_reorders   = ('reorder_triggered','sum'),
    avg_closing_stock= ('closing_stock','mean'),
    stockout_rate    = ('reorder_triggered','mean'),
    total_revenue    = ('revenue','sum'),
).reset_index()
cat_inv['safety_stock'] = (Z * cat_inv['std_demand'] * np.sqrt(cat_inv['avg_lead_time'])).round(0)
cat_inv['reorder_point']= (cat_inv['avg_daily_demand'] * cat_inv['avg_lead_time'] + cat_inv['safety_stock']).round(0)
cat_inv['eoq']          = (np.sqrt(2 * cat_inv['avg_daily_demand'] * 365 * 500 / (cat_inv['total_revenue']/cat_inv['avg_daily_demand'].clip(0.1)/365 * 0.20).clip(1))).round(0)

print("\n── CATEGORY INVENTORY RECOMMENDATIONS ──")
print(cat_inv[['category','avg_daily_demand','safety_stock','reorder_point','eoq','stockout_rate']].to_string(index=False))

# ── 13. Save All Outputs ─────────────────────────────────────
sku_full.to_csv(f"{OUTPUT_PATH}inventory_recommendations_full.csv", index=False)
cat_inv.to_csv(f"{OUTPUT_PATH}category_inventory_metrics.csv", index=False)
rp_col  = 'reorder_point_x' if 'reorder_point_x' in sku_full.columns else 'reorder_point'
eoq_col = 'eoq_x'           if 'eoq_x'           in sku_full.columns else 'eoq'
critical[['sku_id','product_name','category','color','avg_closing_stock',
          rp_col, eoq_col,'abc_class','policy']].to_csv(
    f"{OUTPUT_PATH}critical_reorder_alerts.csv", index=False)

print(f"\n✅ Full inventory recommendations saved → inventory_recommendations_full.csv")
print(f"✅ Critical alerts saved → critical_reorder_alerts.csv")

# ── 14. Visualizations ────────────────────────────────────────

# Plot A: ABC Distribution
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle('🏷️  ABC Inventory Classification Analysis', fontsize=13, fontweight='bold')

abc_colors = {'A':'#2ECC71','B':'#F39C12','C':'#E74C3C'}
colors_list = [abc_colors[c] for c in abc_summary['abc_class']]

axes[0].bar(abc_summary['abc_class'], abc_summary['sku_pct'], color=colors_list, edgecolor='white', width=0.5)
axes[0].set_title('SKU Count %', fontweight='bold')
axes[0].set_ylabel('% of SKUs')

axes[1].bar(abc_summary['abc_class'], abc_summary['rev_pct'], color=colors_list, edgecolor='white', width=0.5)
axes[1].set_title('Revenue %', fontweight='bold')
axes[1].set_ylabel('% of Revenue')

axes[2].pie(abc_summary['revenue'], labels=abc_summary['abc_class'], autopct='%1.1f%%',
            colors=colors_list, startangle=90, wedgeprops={'edgecolor':'white','linewidth':2})
axes[2].set_title('Revenue Distribution', fontweight='bold')

plt.tight_layout()
plt.savefig(f"{PLOT_PATH}13_abc_classification.png", dpi=150, bbox_inches='tight')
plt.close()

# Plot B: ABC-XYZ heatmap
pivot_abcxyz = matrix.pivot_table(values='count', index='abc_xyz').reset_index()
abc_xyz_mat = pd.DataFrame(index=['A','B','C'], columns=['X','Y','Z'], data=0)
for _, r in matrix.iterrows():
    if len(r['abc_xyz']) == 2:
        abc_xyz_mat.loc[r['abc_xyz'][0], r['abc_xyz'][1]] = r['count']

fig, ax = plt.subplots(figsize=(7, 5))
import seaborn as sns
sns.heatmap(abc_xyz_mat.astype(int), annot=True, fmt='d', cmap='YlOrRd',
            linewidths=0.5, ax=ax, cbar_kws={'label':'SKU Count'})
ax.set_title('🔢  ABC-XYZ Inventory Matrix\n(SKU Count)', fontsize=12, fontweight='bold')
ax.set_xlabel('Demand Variability (X=Low, Z=High)')
ax.set_ylabel('Revenue Importance (A=High, C=Low)')
plt.tight_layout()
plt.savefig(f"{PLOT_PATH}14_abc_xyz_matrix.png", dpi=150, bbox_inches='tight')
plt.close()

# Plot C: Category safety stock vs reorder point
fig, ax = plt.subplots(figsize=(10, 6))
x = np.arange(len(cat_inv))
w = 0.3
ax.bar(x - w, cat_inv['avg_daily_demand'] * 30, w, label='Avg Monthly Demand', color='#16213E')
ax.bar(x,     cat_inv['safety_stock'],           w, label='Safety Stock',       color='#F0A500')
ax.bar(x + w, cat_inv['reorder_point'],          w, label='Reorder Point',      color=BRAND_COLOR)
ax.set_xticks(x)
ax.set_xticklabels(cat_inv['category'], rotation=15)
ax.set_ylabel('Units')
ax.set_title('🔄  Inventory Levels by Category', fontsize=12, fontweight='bold')
ax.legend()
plt.tight_layout()
plt.savefig(f"{PLOT_PATH}15_inventory_levels.png", dpi=150, bbox_inches='tight')
plt.close()

# Plot D: Stock Status Distribution
status_counts = sku_full['stock_status'].value_counts()
colors_status = [('#E74C3C' if '🔴' in s else '#F39C12' if '🟡' in s else '#2ECC71')
                 for s in status_counts.index]
fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.barh(status_counts.index, status_counts.values, color=colors_status, edgecolor='white')
for bar, val in zip(bars, status_counts.values):
    ax.text(bar.get_width() + 1, bar.get_y() + bar.get_height()/2,
            f'{val:,}', va='center', fontsize=10, fontweight='bold')
ax.set_xlabel('Number of SKUs')
ax.set_title('⚠️  Current Stock Status — All SKUs', fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig(f"{PLOT_PATH}16_stock_status.png", dpi=150, bbox_inches='tight')
plt.close()

print("✅ Plots 13, 14, 15, 16 saved")

# ── 15. Final Management Summary ─────────────────────────────
print("\n" + "="*60)
print("  📋  MANAGEMENT SUMMARY — SNITCH INVENTORY 2025")
print("="*60)
print(f"""
  DEMAND FORECAST 2025
  ─────────────────────────────────────────────
  Total Units Forecast   : {pred_annual['annual_forecast_units'].sum():>12,}
  Estimated Revenue      : ₹{(pred_annual['annual_forecast_units'] * pred_annual['avg_price']).sum():>12,.0f}
  Peak Months            : November, December, June, July
  Festival Boost Expected: ~2.2x normal daily demand

  INVENTORY POLICY
  ─────────────────────────────────────────────
  Service Level Target   : 95% (Z = 1.65)
  Safety Stock Method    : Demand × √Lead Time
  Review Policy          : Continuous for A-items
                           Periodic for B & C items

  ACTION ITEMS
  ─────────────────────────────────────────────
  🔴 Critical Reorders   : {len(critical):>4,} SKUs → Order immediately
  🟡 Low Stock Monitor   : {len(low):>4,} SKUs → Plan replenishment
  📦 Festival Pre-Stock  : Build 2.5x buffer by Oct 2025
  📉 Dead Stock Review   : Audit C-class SKUs quarterly
  🔁 EOQ Implementation  : Switch high-volume SKUs to EOQ model
  📊 Monthly Review Cadence: First Monday of each month
""")

print("="*60)
print("  INVENTORY RECOMMENDATIONS COMPLETE ✅")
print("="*60)
