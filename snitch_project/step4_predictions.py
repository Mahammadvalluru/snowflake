"""
=============================================================
STEP 4 — PREDICTIONS
Snitch Fashion | Next Month Stock + Next Year Annual Demand
Outputs: Per-SKU monthly needs + Category annual forecast
=============================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import warnings
warnings.filterwarnings('ignore')

DATA_PATH    = "data/snitch_sales_raw.csv"
FORECAST_PATH= "outputs/monthly_forecasts_2025.csv"
OUTPUT_PATH  = "outputs/"
PLOT_PATH    = "plots/"
BRAND_COLOR  = "#E94560"
PALETTE      = ["#E94560","#1A1A2E","#16213E","#F0A500","#0F3460","#533483"]

plt.rcParams.update({'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False})

print("=" * 60)
print("  SNITCH FASHION — PREDICTIONS OUTPUT")
print("=" * 60)

raw = pd.read_csv(DATA_PATH, parse_dates=['date'])
fc  = pd.read_csv(FORECAST_PATH)

# ── 1. SKU-level historical stats ────────────────────────────
sku_stats = raw.groupby(['sku_id','product_name','category','color']).agg(
    total_units=('net_units_sold','sum'),
    avg_monthly_units=('net_units_sold', lambda x: x.sum() / 60),  # 60 months
    std_monthly=('net_units_sold','std'),
    avg_price=('selling_price','mean'),
    total_revenue=('revenue','sum'),
    avg_lead_time=('lead_time_days','mean'),
    avg_closing_stock=('closing_stock','mean'),
    reorder_count=('reorder_triggered','sum'),
).reset_index()

# Category's share within its group
cat_total = sku_stats.groupby('category')['total_units'].sum().rename('cat_total')
sku_stats = sku_stats.join(cat_total, on='category')
sku_stats['sku_share'] = sku_stats['total_units'] / sku_stats['cat_total']

print(f"\n✅ SKU stats computed for {len(sku_stats)} SKUs")

# ── 2. NEXT MONTH PREDICTION (January 2025) ──────────────────
print("\n── NEXT MONTH FORECAST: January 2025 ──")

jan_fc = fc[fc['month'] == 1][['category','forecast_units']].copy()
jan_fc.columns = ['category','jan_2025_units_total']

# Distribute category forecast to each SKU by its historical share
sku_jan = sku_stats.merge(jan_fc, on='category', how='left')
sku_jan['jan_forecast_units'] = (
    sku_jan['sku_share'] * sku_jan['jan_2025_units_total']
).round(0).astype(int)

# Safety stock for Jan = 1.65 * std * sqrt(avg_lead_time/30)
sku_jan['safety_stock_jan'] = (
    1.65 * sku_jan['std_monthly'].fillna(1) * np.sqrt(sku_jan['avg_lead_time'] / 30)
).round(0).astype(int).clip(lower=1)

sku_jan['stock_needed_jan'] = sku_jan['jan_forecast_units'] + sku_jan['safety_stock_jan']
sku_jan['reorder_point_jan'] = (
    sku_jan['avg_monthly_units'] * sku_jan['avg_lead_time'] / 30 + sku_jan['safety_stock_jan']
).round(0).astype(int)

# Filter to meaningful SKUs (forecast > 0)
sku_jan = sku_jan[sku_jan['jan_forecast_units'] > 0].sort_values(
    'jan_forecast_units', ascending=False)

print(f"\n   Total Jan 2025 units forecast : {sku_jan['jan_forecast_units'].sum():,}")
print(f"   Total stock needed (with SS)   : {sku_jan['stock_needed_jan'].sum():,}")
print(f"   SKUs requiring restock         : {(sku_jan['avg_closing_stock'] < sku_jan['reorder_point_jan']).sum():,}")

print("\n   Top 10 SKUs — January 2025 Stock Needed:")
top10 = sku_jan[['sku_id','product_name','category','color',
                  'jan_forecast_units','safety_stock_jan','stock_needed_jan']].head(10)
print(top10.to_string(index=False))

# Save
sku_jan.to_csv(f"{OUTPUT_PATH}prediction_next_month_jan2025.csv", index=False)
print(f"\n✅ Next-month predictions saved → prediction_next_month_jan2025.csv")

# ── 3. NEXT YEAR PREDICTION (Full 2025) ──────────────────────
print("\n── NEXT YEAR FORECAST: 2025 Annual ──")

# Monthly forecasts per category
annual_cat = fc.groupby('category')['forecast_units'].sum().reset_index()
annual_cat.columns = ['category','forecast_2025_units']

# Growth vs 2024
actual_2024 = raw[raw['year'] == 2024].groupby('category')['net_units_sold'].sum().reset_index()
actual_2024.columns = ['category','actual_2024_units']
annual_cat = annual_cat.merge(actual_2024, on='category', how='left')
annual_cat['yoy_growth_pct'] = (
    (annual_cat['forecast_2025_units'] - annual_cat['actual_2024_units'])
    / annual_cat['actual_2024_units'] * 100
).round(1)

# Revenue estimate (using avg price per category)
avg_price_cat = raw.groupby('category')['selling_price'].mean()
annual_cat['est_revenue_2025'] = (
    annual_cat['forecast_2025_units'] * annual_cat['category'].map(avg_price_cat)
).round(0)

print("\n   2025 Annual Forecast by Category:")
print(annual_cat.to_string(index=False))
print(f"\n   Total 2025 Units : {annual_cat['forecast_2025_units'].sum():,}")
print(f"   Est. Revenue 2025: ₹{annual_cat['est_revenue_2025'].sum():,.0f}")

# Distribute annual forecast to SKU level
sku_annual = sku_stats.merge(
    annual_cat[['category','forecast_2025_units','est_revenue_2025']], on='category', how='left')
sku_annual['annual_forecast_units'] = (
    sku_annual['sku_share'] * sku_annual['forecast_2025_units']
).round(0).astype(int)
sku_annual['annual_forecast_revenue'] = (
    sku_annual['annual_forecast_units'] * sku_annual['avg_price']
).round(0)

sku_annual = sku_annual.sort_values('annual_forecast_units', ascending=False)
sku_annual.to_csv(f"{OUTPUT_PATH}prediction_annual_2025.csv", index=False)

print("\n   Top 10 SKUs — Annual 2025 Forecast:")
print(sku_annual[['sku_id','product_name','category',
                   'annual_forecast_units','annual_forecast_revenue']].head(10).to_string(index=False))

# ── 4. Monthly Stock Plan (Per Category) ─────────────────────
monthly_plan = fc[['category','month_name','month','forecast_units']].copy()
monthly_plan['safety_stock'] = (monthly_plan['forecast_units'] * 0.15).round(0).astype(int)
monthly_plan['total_stock_needed'] = monthly_plan['forecast_units'] + monthly_plan['safety_stock']
monthly_plan['reorder_date'] = monthly_plan['month'].apply(
    lambda m: pd.Timestamp(f'2025-{m:02d}-01') - pd.Timedelta(days=14))

monthly_plan.to_csv(f"{OUTPUT_PATH}monthly_stock_plan_2025.csv", index=False)
print(f"\n✅ Monthly stock plan saved → monthly_stock_plan_2025.csv")

# ── 5. Visualizations ─────────────────────────────────────────

# Plot A: Monthly forecast by category (line chart)
fig, ax = plt.subplots(figsize=(14, 6))
month_order = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']
for i, cat in enumerate(annual_cat['category'].tolist()):
    cat_fc = fc[fc['category'] == cat].copy()
    cat_fc['month_name'] = pd.Categorical(cat_fc['month_name'], categories=month_order, ordered=True)
    cat_fc = cat_fc.sort_values('month_name')
    ax.plot(cat_fc['month_name'], cat_fc['forecast_units'], marker='o',
            linewidth=2, label=cat, color=PALETTE[i])

ax.set_title('📅  2025 Monthly Demand Forecast by Category', fontsize=13, fontweight='bold')
ax.set_ylabel('Forecast Units')
ax.legend(loc='upper left', fontsize=9)
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{int(x):,}'))
plt.tight_layout()
plt.savefig(f"{PLOT_PATH}10_monthly_forecast_2025.png", dpi=150, bbox_inches='tight')
plt.close()

# Plot B: Annual comparison 2024 vs 2025
fig, ax = plt.subplots(figsize=(10, 6))
x = np.arange(len(annual_cat))
w = 0.35
bars1 = ax.bar(x - w/2, annual_cat['actual_2024_units'], w, label='Actual 2024',
               color='#16213E', edgecolor='white')
bars2 = ax.bar(x + w/2, annual_cat['forecast_2025_units'], w, label='Forecast 2025',
               color=BRAND_COLOR, edgecolor='white')
ax.set_xticks(x)
ax.set_xticklabels(annual_cat['category'], rotation=15)
ax.set_ylabel('Units Sold')
ax.set_title('📊  2024 Actual vs 2025 Forecast by Category', fontsize=13, fontweight='bold')
ax.legend()
for bar in bars2:
    ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 50,
            f'{int(bar.get_height()):,}', ha='center', va='bottom', fontsize=8, fontweight='bold')
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{int(x):,}'))
plt.tight_layout()
plt.savefig(f"{PLOT_PATH}11_2024_vs_2025_forecast.png", dpi=150, bbox_inches='tight')
plt.close()

# Plot C: Top 20 SKUs Jan 2025
fig, ax = plt.subplots(figsize=(10, 8))
top20_jan = sku_jan.head(20)
ax.barh(top20_jan['product_name'] + ' - ' + top20_jan['color'],
        top20_jan['stock_needed_jan'], color=BRAND_COLOR, edgecolor='white')
ax.set_xlabel('Stock Units Needed')
ax.set_title('📦  Top 20 SKUs — Stock Needed for January 2025', fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig(f"{PLOT_PATH}12_top_skus_jan2025.png", dpi=150, bbox_inches='tight')
plt.close()

print("✅ Plots 10, 11, 12 saved")

print("\n── PREDICTION OUTPUTS SUMMARY ──")
print(f"   📄 prediction_next_month_jan2025.csv  → per-SKU Jan 2025 stock needed")
print(f"   📄 prediction_annual_2025.csv         → per-SKU annual 2025 demand")
print(f"   📄 monthly_stock_plan_2025.csv        → category × month stock plan")
print(f"   🖼️  plots/10_monthly_forecast_2025.png")
print(f"   🖼️  plots/11_2024_vs_2025_forecast.png")
print(f"   🖼️  plots/12_top_skus_jan2025.png")

print("\n" + "="*60)
print("  PREDICTIONS COMPLETE ✅")
print("="*60)
