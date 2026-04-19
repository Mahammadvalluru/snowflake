"""
=============================================================
STEP 1 — EDA PHASE
Snitch Fashion | 5-Year Sales Data (2020–2024)
Covers: Trends, Seasonality, Outliers, Distributions
=============================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# ── Config ──────────────────────────────────────────────────
DATA_PATH   = "data/snitch_sales_raw.csv"
OUTPUT_PATH = "outputs/"
PLOT_PATH   = "plots/"
BRAND_COLOR = "#E94560"
PALETTE     = ["#E94560","#1A1A2E","#16213E","#F0A500","#0F3460","#533483"]

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'axes.spines.top': False,
    'axes.spines.right': False,
    'figure.facecolor': 'white',
    'axes.facecolor': '#FAFAFA',
})

# ── 1. Load Data ─────────────────────────────────────────────
print("=" * 60)
print("  SNITCH FASHION — EDA PHASE")
print("=" * 60)

df = pd.read_csv(DATA_PATH, parse_dates=['date'])
print(f"\n✅ Dataset loaded: {df.shape[0]:,} rows × {df.shape[1]} columns")
print(f"   Date range : {df['date'].min().date()} → {df['date'].max().date()}")
print(f"   SKUs       : {df['sku_id'].nunique()}")
print(f"   Categories : {df['category'].nunique()} → {df['category'].unique().tolist()}")
print(f"   Channels   : {df['channel'].nunique()}")

# ── 2. Basic Info ────────────────────────────────────────────
print("\n── DATA TYPES ──")
print(df.dtypes)

print("\n── NULL VALUES ──")
nulls = df.isnull().sum()
print(nulls[nulls > 0] if nulls.sum() > 0 else "No nulls found ✅")

print("\n── DESCRIPTIVE STATS ──")
print(df[['units_sold','net_units_sold','revenue','selling_price',
          'discount_pct','closing_stock']].describe().round(2))

# ── 3. Revenue & Units Trend ─────────────────────────────────
monthly = df.groupby(['year','month']).agg(
    revenue=('revenue','sum'),
    units=('net_units_sold','sum')
).reset_index()
monthly['date'] = pd.to_datetime(monthly[['year','month']].assign(day=1))

fig, axes = plt.subplots(2, 1, figsize=(14, 8))
fig.suptitle('📈  Monthly Revenue & Units Sold (2020–2024)', fontsize=14, fontweight='bold', color='#1A1A2E')

ax1 = axes[0]
ax1.fill_between(monthly['date'], monthly['revenue']/1e6, alpha=0.3, color=BRAND_COLOR)
ax1.plot(monthly['date'], monthly['revenue']/1e6, color=BRAND_COLOR, linewidth=2)
ax1.set_ylabel('Revenue (₹ Millions)', fontsize=10)
ax1.set_title('Monthly Revenue Trend', fontsize=11, fontweight='bold')
# COVID annotation
ax1.axvspan(pd.Timestamp('2020-03-20'), pd.Timestamp('2020-06-30'), alpha=0.15, color='gray', label='COVID Lockdown')
ax1.axvspan(pd.Timestamp('2021-04-01'), pd.Timestamp('2021-06-30'), alpha=0.10, color='gray')
ax1.legend(fontsize=9)

ax2 = axes[1]
ax2.bar(monthly['date'], monthly['units'], width=20, color='#16213E', alpha=0.8)
ax2.set_ylabel('Units Sold', fontsize=10)
ax2.set_title('Monthly Units Sold', fontsize=11, fontweight='bold')

plt.tight_layout()
plt.savefig(f"{PLOT_PATH}01_revenue_units_trend.png", dpi=150, bbox_inches='tight')
plt.close()
print("\n✅ Plot 1: Revenue & Units Trend saved")

# ── 4. Yearly Summary ────────────────────────────────────────
yearly = df.groupby('year').agg(
    revenue=('revenue','sum'),
    units=('net_units_sold','sum'),
    orders=('sku_id','count')
).reset_index()
yearly['yoy_growth'] = yearly['revenue'].pct_change() * 100

print("\n── YEARLY SUMMARY ──")
print(yearly.to_string(index=False))

# ── 5. Seasonality Analysis ──────────────────────────────────
season_monthly = df.groupby('month')['net_units_sold'].mean().reset_index()
month_names = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']
season_monthly['month_name'] = season_monthly['month'].apply(lambda x: month_names[x-1])

day_agg = df.groupby('is_weekend')['net_units_sold'].mean()

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('📅  Seasonality Analysis', fontsize=14, fontweight='bold', color='#1A1A2E')

colors_month = [BRAND_COLOR if m in [11,12,6,7] else '#16213E' for m in season_monthly['month']]
axes[0].bar(season_monthly['month_name'], season_monthly['net_units_sold'],
            color=colors_month, edgecolor='white', linewidth=0.5)
axes[0].set_title('Avg Daily Units Sold by Month\n(Red = Peak Months)', fontsize=11, fontweight='bold')
axes[0].set_ylabel('Avg Units Sold')
axes[0].tick_params(axis='x', rotation=45)

axes[1].bar(['Weekday','Weekend'], day_agg.values,
            color=['#16213E', BRAND_COLOR], edgecolor='white', width=0.4)
axes[1].set_title('Weekday vs Weekend Demand', fontsize=11, fontweight='bold')
axes[1].set_ylabel('Avg Units Sold')
for i, v in enumerate(day_agg.values):
    axes[1].text(i, v + 0.1, f'{v:.1f}', ha='center', fontweight='bold')

plt.tight_layout()
plt.savefig(f"{PLOT_PATH}02_seasonality.png", dpi=150, bbox_inches='tight')
plt.close()
print("✅ Plot 2: Seasonality saved")

# ── 6. Category Performance ──────────────────────────────────
cat_rev = df.groupby('category').agg(
    revenue=('revenue','sum'),
    units=('net_units_sold','sum'),
    avg_price=('selling_price','mean')
).reset_index().sort_values('revenue', ascending=False)

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle('🏷️  Category Performance', fontsize=14, fontweight='bold', color='#1A1A2E')

axes[0].barh(cat_rev['category'], cat_rev['revenue']/1e6, color=PALETTE[:5])
axes[0].set_xlabel('Revenue (₹ Millions)')
axes[0].set_title('Revenue by Category', fontweight='bold')

axes[1].pie(cat_rev['units'], labels=cat_rev['category'], autopct='%1.1f%%',
            colors=PALETTE[:5], startangle=90,
            wedgeprops={'edgecolor':'white','linewidth':2})
axes[1].set_title('Units Sold Share', fontweight='bold')

axes[2].bar(cat_rev['category'], cat_rev['avg_price'], color=PALETTE[:5])
axes[2].set_ylabel('Avg Selling Price (₹)')
axes[2].set_title('Avg Price by Category', fontweight='bold')
axes[2].tick_params(axis='x', rotation=25)

plt.tight_layout()
plt.savefig(f"{PLOT_PATH}03_category_performance.png", dpi=150, bbox_inches='tight')
plt.close()
print("✅ Plot 3: Category Performance saved")

# ── 7. Channel Analysis ──────────────────────────────────────
ch_rev = df.groupby('channel')['revenue'].sum().sort_values(ascending=False)
ch_yearly = df.groupby(['year','channel'])['revenue'].sum().unstack()

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('🏬  Channel Performance', fontsize=14, fontweight='bold', color='#1A1A2E')

axes[0].bar(ch_rev.index, ch_rev.values/1e6, color=PALETTE, edgecolor='white')
axes[0].set_ylabel('Total Revenue (₹ Millions)')
axes[0].set_title('Revenue by Channel (5 Years)', fontweight='bold')
axes[0].tick_params(axis='x', rotation=25)

ch_yearly.plot(kind='bar', ax=axes[1], color=PALETTE, edgecolor='white', width=0.8)
axes[1].set_ylabel('Revenue (₹)')
axes[1].set_title('Channel Revenue by Year', fontweight='bold')
axes[1].legend(fontsize=8, loc='upper left')
axes[1].tick_params(axis='x', rotation=0)

plt.tight_layout()
plt.savefig(f"{PLOT_PATH}04_channel_performance.png", dpi=150, bbox_inches='tight')
plt.close()
print("✅ Plot 4: Channel Performance saved")

# ── 8. Outlier Detection ─────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle('🔍  Outlier Detection', fontsize=14, fontweight='bold', color='#1A1A2E')

for ax, col, title in zip(axes,
    ['net_units_sold','revenue','selling_price'],
    ['Net Units Sold','Revenue (₹)','Selling Price (₹)']):
    ax.boxplot(df[col].dropna(), patch_artist=True,
               boxprops=dict(facecolor='#EEF2FF', color=BRAND_COLOR),
               medianprops=dict(color=BRAND_COLOR, linewidth=2),
               whiskerprops=dict(color='#1A1A2E'),
               capprops=dict(color='#1A1A2E'))
    ax.set_title(title, fontweight='bold')
    q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
    iqr = q3 - q1
    outliers = df[(df[col] < q1 - 1.5*iqr) | (df[col] > q3 + 1.5*iqr)].shape[0]
    ax.set_xlabel(f'Outliers detected: {outliers:,}', fontsize=9, color='gray')

plt.tight_layout()
plt.savefig(f"{PLOT_PATH}05_outliers.png", dpi=150, bbox_inches='tight')
plt.close()
print("✅ Plot 5: Outliers saved")

# ── 9. Correlation Heatmap ───────────────────────────────────
num_cols = ['units_sold','net_units_sold','revenue','selling_price',
            'discount_pct','closing_stock','is_weekend','is_festival_period']
corr = df[num_cols].corr()

fig, ax = plt.subplots(figsize=(10, 7))
sns.heatmap(corr, annot=True, fmt='.2f', cmap='RdYlGn', center=0,
            square=True, linewidths=0.5, ax=ax,
            cbar_kws={'shrink': 0.8})
ax.set_title('📊  Feature Correlation Heatmap', fontsize=13, fontweight='bold', pad=15)
plt.tight_layout()
plt.savefig(f"{PLOT_PATH}06_correlation_heatmap.png", dpi=150, bbox_inches='tight')
plt.close()
print("✅ Plot 6: Correlation Heatmap saved")

# ── 10. Festival vs Normal ───────────────────────────────────
fest_compare = df.groupby('is_festival_period').agg(
    avg_units=('net_units_sold','mean'),
    avg_revenue=('revenue','mean')
).reset_index()
fest_compare['label'] = fest_compare['is_festival_period'].map({0:'Normal Days', 1:'Festival Period'})

print("\n── FESTIVAL vs NORMAL DAYS ──")
print(fest_compare[['label','avg_units','avg_revenue']].to_string(index=False))
lift = fest_compare.loc[fest_compare['is_festival_period']==1,'avg_revenue'].values[0] / \
       fest_compare.loc[fest_compare['is_festival_period']==0,'avg_revenue'].values[0]
print(f"   Festival Revenue Lift: {lift:.2f}x")

# ── 11. Save EDA Summary CSV ─────────────────────────────────
eda_summary = df.groupby(['year','month_name','category']).agg(
    total_revenue=('revenue','sum'),
    total_units=('net_units_sold','sum'),
    avg_discount=('discount_pct','mean'),
    avg_closing_stock=('closing_stock','mean'),
    reorder_count=('reorder_triggered','sum')
).reset_index()
eda_summary.to_csv(f"{OUTPUT_PATH}eda_monthly_category_summary.csv", index=False)
print(f"\n✅ EDA summary saved → {OUTPUT_PATH}eda_monthly_category_summary.csv")

print("\n" + "="*60)
print("  EDA PHASE COMPLETE ✅")
print("  Plots saved to: plots/01 → 06")
print("="*60)
