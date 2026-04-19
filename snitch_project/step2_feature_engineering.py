"""
=============================================================
STEP 2 — FEATURE ENGINEERING
Snitch Fashion | 5-Year Sales Data (2020–2024)
Covers: Lag features, Rolling averages, Season flags,
        Time features, Interaction terms, Encoding
=============================================================
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

DATA_PATH   = "data/snitch_sales_raw.csv"
OUTPUT_PATH = "outputs/"

print("=" * 60)
print("  SNITCH FASHION — FEATURE ENGINEERING")
print("=" * 60)

# ── 1. Load ──────────────────────────────────────────────────
df = pd.read_csv(DATA_PATH, parse_dates=['date'])
print(f"\n✅ Loaded {df.shape[0]:,} rows")

# ── 2. Aggregate to daily category level ─────────────────────
# For forecasting we work at: date × category granularity
daily_cat = df.groupby(['date','category']).agg(
    units_sold=('net_units_sold','sum'),
    revenue=('revenue','sum'),
    avg_discount=('discount_pct','mean'),
    avg_price=('selling_price','mean'),
    reorder_count=('reorder_triggered','sum'),
    avg_closing_stock=('closing_stock','mean'),
).reset_index()

daily_cat = daily_cat.sort_values(['category','date']).reset_index(drop=True)
print(f"Daily-Category rows: {len(daily_cat):,}")

# ── 3. Calendar / Time Features ──────────────────────────────
daily_cat['year']          = daily_cat['date'].dt.year
daily_cat['month']         = daily_cat['date'].dt.month
daily_cat['day']           = daily_cat['date'].dt.day
daily_cat['day_of_week']   = daily_cat['date'].dt.dayofweek   # 0=Mon
daily_cat['week_of_year']  = daily_cat['date'].dt.isocalendar().week.astype(int)
daily_cat['quarter']       = daily_cat['date'].dt.quarter
daily_cat['day_of_year']   = daily_cat['date'].dt.dayofyear
daily_cat['is_weekend']    = (daily_cat['day_of_week'] >= 5).astype(int)
daily_cat['is_month_start']= daily_cat['date'].dt.is_month_start.astype(int)
daily_cat['is_month_end']  = daily_cat['date'].dt.is_month_end.astype(int)

# ── 4. Season Flags ──────────────────────────────────────────
def get_season(m):
    if m in [12, 1, 2]:   return 'Winter'
    if m in [3, 4, 5]:    return 'Spring'
    if m in [6, 7, 8]:    return 'Summer'
    return 'Autumn'

daily_cat['season'] = daily_cat['month'].apply(get_season)

# One-hot encode season
for s in ['Winter','Spring','Summer','Autumn']:
    daily_cat[f'season_{s.lower()}'] = (daily_cat['season'] == s).astype(int)

# Peak season flag (Nov, Dec, Jun, Jul)
daily_cat['is_peak_season'] = daily_cat['month'].isin([6,7,11,12]).astype(int)

# ── 5. Festival Periods ──────────────────────────────────────
from datetime import date, timedelta

festival_dates = [
    '2020-11-14','2020-10-25','2021-11-04','2021-10-15',
    '2022-10-24','2022-10-04','2023-11-12','2023-10-24',
    '2024-11-01','2024-10-13',
]
festival_set = set()
for fd in festival_dates:
    base = pd.to_datetime(fd)
    for i in range(-2, 8):
        festival_set.add(base + pd.Timedelta(days=i))

daily_cat['is_festival']   = daily_cat['date'].isin(festival_set).astype(int)
# Days until next festival (simple proximity score)
daily_cat['days_to_festival'] = daily_cat['date'].apply(
    lambda d: min([(f - d).days for f in festival_set if f >= d], default=365))
daily_cat['days_to_festival'] = daily_cat['days_to_festival'].clip(0, 30)

# ── 6. Lag Features (per category) ───────────────────────────
print("\n   Creating lag features...")
for lag in [1, 2, 3, 7, 14, 21, 28]:
    daily_cat[f'lag_{lag}d_units'] = (
        daily_cat.groupby('category')['units_sold']
        .shift(lag)
    )
    daily_cat[f'lag_{lag}d_revenue'] = (
        daily_cat.groupby('category')['revenue']
        .shift(lag)
    )

# Same week last year
daily_cat['lag_364d_units'] = (
    daily_cat.groupby('category')['units_sold'].shift(364)
)
daily_cat['lag_365d_units'] = (
    daily_cat.groupby('category')['units_sold'].shift(365)
)

# ── 7. Rolling Averages ───────────────────────────────────────
print("   Creating rolling averages...")
for window in [7, 14, 30, 60, 90]:
    daily_cat[f'roll_{window}d_mean_units'] = (
        daily_cat.groupby('category')['units_sold']
        .transform(lambda x: x.shift(1).rolling(window, min_periods=3).mean())
    )
    daily_cat[f'roll_{window}d_std_units'] = (
        daily_cat.groupby('category')['units_sold']
        .transform(lambda x: x.shift(1).rolling(window, min_periods=3).std())
    )

daily_cat['roll_30d_mean_revenue'] = (
    daily_cat.groupby('category')['revenue']
    .transform(lambda x: x.shift(1).rolling(30, min_periods=7).mean())
)

# ── 8. Expanding Mean (long-term baseline) ───────────────────
daily_cat['expanding_mean_units'] = (
    daily_cat.groupby('category')['units_sold']
    .transform(lambda x: x.shift(1).expanding().mean())
)

# ── 9. Trend Features ────────────────────────────────────────
# Weeks since start (trend proxy)
min_date = daily_cat['date'].min()
daily_cat['days_since_start'] = (daily_cat['date'] - min_date).dt.days
daily_cat['weeks_since_start'] = daily_cat['days_since_start'] // 7

# Month-over-month growth rate (per category)
monthly_cat = daily_cat.groupby(['category', 'year', 'month'])['units_sold'].sum().reset_index()
monthly_cat['mom_growth'] = monthly_cat.groupby('category')['units_sold'].pct_change()
daily_cat = daily_cat.merge(
    monthly_cat[['category','year','month','mom_growth']],
    on=['category','year','month'], how='left'
)

# ── 10. Discount Interaction ──────────────────────────────────
daily_cat['discount_x_festival'] = daily_cat['avg_discount'] * daily_cat['is_festival']
daily_cat['discount_x_weekend']  = daily_cat['avg_discount'] * daily_cat['is_weekend']

# ── 11. Category Encoding ─────────────────────────────────────
cat_map = {c: i for i, c in enumerate(daily_cat['category'].unique())}
daily_cat['category_encoded'] = daily_cat['category'].map(cat_map)
print(f"   Category encoding: {cat_map}")

# ── 12. Target Variables ──────────────────────────────────────
# Next-day units (for short-term model)
daily_cat['target_next1d'] = daily_cat.groupby('category')['units_sold'].shift(-1)
# Next-7d sum (weekly forecast target)
daily_cat['target_next7d'] = (
    daily_cat.groupby('category')['units_sold']
    .transform(lambda x: x.shift(-1).rolling(7).sum().shift(-6))
)
# Next-30d sum (monthly forecast target)
daily_cat['target_next30d'] = (
    daily_cat.groupby('category')['units_sold']
    .transform(lambda x: x.shift(-1).rolling(30).sum().shift(-29))
)

# ── 13. Drop rows with too many NaNs ─────────────────────────
before = len(daily_cat)
daily_cat.dropna(subset=['lag_28d_units', 'roll_30d_mean_units'], inplace=True)
after = len(daily_cat)
print(f"\n   Rows after dropping NaN lag rows: {after:,} (dropped {before-after:,})")

# ── 14. Save ─────────────────────────────────────────────────
out_path = f"{OUTPUT_PATH}features_engineered.csv"
daily_cat.to_csv(out_path, index=False)

print(f"\n✅ Feature-engineered dataset saved → {out_path}")
print(f"   Final shape: {daily_cat.shape}")
print(f"\n   Feature columns added:")
feature_cols = [c for c in daily_cat.columns if c not in
                ['date','category','units_sold','revenue','avg_discount','avg_price',
                 'reorder_count','avg_closing_stock']]
for i, fc in enumerate(feature_cols, 1):
    print(f"   {i:3}. {fc}")

# ── 15. Feature Summary ──────────────────────────────────────
print("\n── FEATURE GROUPS SUMMARY ──")
groups = {
    'Calendar / Time'   : [c for c in daily_cat.columns if c in ['year','month','day','day_of_week','week_of_year','quarter','day_of_year','is_weekend','is_month_start','is_month_end']],
    'Season Flags'      : [c for c in daily_cat.columns if 'season' in c or 'peak' in c],
    'Festival Features' : [c for c in daily_cat.columns if 'festival' in c],
    'Lag Features'      : [c for c in daily_cat.columns if c.startswith('lag_')],
    'Rolling Averages'  : [c for c in daily_cat.columns if c.startswith('roll_')],
    'Trend Features'    : ['days_since_start','weeks_since_start','mom_growth','expanding_mean_units'],
    'Interaction Terms' : [c for c in daily_cat.columns if '_x_' in c],
    'Target Variables'  : [c for c in daily_cat.columns if 'target' in c],
}
for grp, cols in groups.items():
    print(f"   {grp:<22}: {len(cols):2} features → {cols[:4]}{'...' if len(cols)>4 else ''}")

print("\n" + "="*60)
print("  FEATURE ENGINEERING COMPLETE ✅")
print("="*60)
