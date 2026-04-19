"""
=============================================================
STEP 3 — FORECASTING MODELS
Snitch Fashion | 5-Year Sales Data (2020–2024)
Models: Prophet, SARIMA, XGBoost, LightGBM
Forecasts: Next Month (Jan 2025) + Next Year (2025)
=============================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import warnings
warnings.filterwarnings('ignore')

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import LabelEncoder
import xgboost as xgb
import lightgbm as lgb

DATA_PATH    = "data/snitch_sales_raw.csv"
FEATURE_PATH = "outputs/features_engineered.csv"
OUTPUT_PATH  = "outputs/"
PLOT_PATH    = "plots/"
BRAND_COLOR  = "#E94560"
PALETTE      = ["#E94560","#1A1A2E","#16213E","#F0A500","#0F3460","#533483"]

plt.rcParams.update({'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False})

print("=" * 60)
print("  SNITCH FASHION — FORECASTING MODELS")
print("=" * 60)

# ── 1. Load Data ─────────────────────────────────────────────
raw = pd.read_csv(DATA_PATH, parse_dates=['date'])
feat = pd.read_csv(FEATURE_PATH, parse_dates=['date'])
print(f"\n✅ Raw data: {raw.shape}  |  Feature data: {feat.shape}")

# ── 2. Monthly Aggregation (for category-level forecasting) ──
monthly = raw.groupby(['year','month','category']).agg(
    units=('net_units_sold','sum'),
    revenue=('revenue','sum'),
    avg_discount=('discount_pct','mean'),
).reset_index()
monthly['date'] = pd.to_datetime(monthly[['year','month']].assign(day=1))
monthly = monthly.sort_values(['category','date']).reset_index(drop=True)

categories = monthly['category'].unique()
print(f"   Categories: {categories.tolist()}")

results_all = {}

# ═══════════════════════════════════════════════════════════
# MODEL A — PROPHET (Seasonal Decomposition Forecast)
# ═══════════════════════════════════════════════════════════
print("\n" + "─"*50)
print("  MODEL A: Facebook Prophet")
print("─"*50)

try:
    from prophet import Prophet

    prophet_forecasts = {}
    prophet_metrics   = {}

    fig, axes = plt.subplots(3, 2, figsize=(16, 14))
    fig.suptitle('🔮  Prophet Forecasts by Category (2025)', fontsize=13, fontweight='bold')
    axes = axes.flatten()

    for idx, cat in enumerate(categories):
        cat_data = monthly[monthly['category'] == cat][['date','units']].rename(
            columns={'date':'ds','units':'y'})

        # Train on 2020–2024
        train = cat_data[cat_data['ds'] < '2025-01-01']

        model = Prophet(
            yearly_seasonality=True,
            weekly_seasonality=False,
            daily_seasonality=False,
            seasonality_mode='multiplicative',
            changepoint_prior_scale=0.3,
            seasonality_prior_scale=10,
        )
        # Add Indian festival regressor
        model.add_seasonality(name='monthly', period=30.5, fourier_order=5)
        model.fit(train)

        # Forecast 12 months ahead (2025)
        future = model.make_future_dataframe(periods=12, freq='MS')
        forecast = model.predict(future)

        fc_2025 = forecast[forecast['ds'].dt.year == 2025][['ds','yhat','yhat_lower','yhat_upper']]
        fc_2025.columns = ['date','forecast_units','lower','upper']
        fc_2025['category'] = cat
        fc_2025['model'] = 'Prophet'
        prophet_forecasts[cat] = fc_2025

        # Metrics on last 6 months of 2024
        val = cat_data[(cat_data['ds'] >= '2024-07-01') & (cat_data['ds'] < '2025-01-01')]
        pred_val = forecast[forecast['ds'].isin(val['ds'])]['yhat']
        if len(val) > 0 and len(pred_val) > 0:
            mae  = mean_absolute_error(val['y'], pred_val)
            rmse = np.sqrt(mean_squared_error(val['y'], pred_val))
            mape = np.mean(np.abs((val['y'].values - pred_val.values) / (val['y'].values + 1e-5))) * 100
            prophet_metrics[cat] = {'MAE': round(mae,2), 'RMSE': round(rmse,2), 'MAPE%': round(mape,2)}
            print(f"   {cat:<15} MAE={mae:6.1f}  RMSE={rmse:6.1f}  MAPE={mape:.1f}%")

        # Plot
        ax = axes[idx]
        ax.fill_between(forecast['ds'], forecast['yhat_lower'], forecast['yhat_upper'],
                         alpha=0.2, color=BRAND_COLOR, label='Confidence Interval')
        ax.plot(forecast['ds'], forecast['yhat'], color=BRAND_COLOR, linewidth=2, label='Forecast')
        ax.scatter(train['ds'], train['y'], s=10, color='#1A1A2E', alpha=0.6, label='Actual')
        ax.axvline(pd.Timestamp('2025-01-01'), color='orange', linestyle='--', linewidth=1.5, label='Forecast Start')
        ax.set_title(f'{cat}', fontweight='bold', fontsize=10)
        ax.set_ylabel('Units')
        ax.legend(fontsize=7, loc='upper left')

    plt.tight_layout()
    plt.savefig(f"{PLOT_PATH}07_prophet_forecasts.png", dpi=150, bbox_inches='tight')
    plt.close()
    print("✅ Prophet: All categories forecasted | Plot saved")

    # Save prophet forecasts
    prophet_df = pd.concat(prophet_forecasts.values())
    prophet_df.to_csv(f"{OUTPUT_PATH}prophet_forecasts_2025.csv", index=False)
    results_all['Prophet'] = prophet_forecasts

except Exception as e:
    print(f"⚠️ Prophet error: {e}")

# ═══════════════════════════════════════════════════════════
# MODEL B — SARIMA
# ═══════════════════════════════════════════════════════════
print("\n" + "─"*50)
print("  MODEL B: SARIMA (Seasonal ARIMA)")
print("─"*50)

try:
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    sarima_forecasts = {}
    sarima_metrics   = {}
    sarima_order     = (1,1,1)
    sarima_seasonal  = (1,1,1,12)   # monthly seasonality

    for cat in categories:
        cat_data = monthly[monthly['category'] == cat].set_index('date')['units']

        train = cat_data[:'2024-06-01']
        test  = cat_data['2024-07-01':'2024-12-01']

        model = SARIMAX(train,
                        order=sarima_order,
                        seasonal_order=sarima_seasonal,
                        enforce_stationarity=False,
                        enforce_invertibility=False)
        fit = model.fit(disp=False)

        # Forecast 12 months (2025)
        n_periods = 12 + len(test)
        fc = fit.get_forecast(steps=n_periods)
        fc_mean = fc.predicted_mean
        fc_ci   = fc.conf_int()

        # Metrics on test set
        test_pred = fc_mean[:len(test)]
        mae  = mean_absolute_error(test, test_pred)
        rmse = np.sqrt(mean_squared_error(test, test_pred))
        mape = np.mean(np.abs((test.values - test_pred.values) / (test.values + 1e-5))) * 100
        sarima_metrics[cat] = {'MAE': round(mae,2), 'RMSE': round(rmse,2), 'MAPE%': round(mape,2)}
        print(f"   {cat:<15} MAE={mae:6.1f}  RMSE={rmse:6.1f}  MAPE={mape:.1f}%")

        # 2025 forecast
        fc_2025_idx  = pd.date_range('2025-01-01', periods=12, freq='MS')
        fc_2025_vals = fc_mean.values[-12:]
        fc_lo = fc_ci.iloc[-12:, 0].values
        fc_hi = fc_ci.iloc[-12:, 1].values

        sarima_forecasts[cat] = pd.DataFrame({
            'date': fc_2025_idx,
            'forecast_units': fc_2025_vals.clip(0),
            'lower': fc_lo.clip(0),
            'upper': fc_hi,
            'category': cat,
            'model': 'SARIMA'
        })

    sarima_df = pd.concat(sarima_forecasts.values())
    sarima_df.to_csv(f"{OUTPUT_PATH}sarima_forecasts_2025.csv", index=False)
    results_all['SARIMA'] = sarima_forecasts
    print("✅ SARIMA: All categories forecasted")

except Exception as e:
    print(f"   ⚠️ SARIMA error: {e}")

# ═══════════════════════════════════════════════════════════
# MODEL C — XGBoost
# ═══════════════════════════════════════════════════════════
print("\n" + "─"*50)
print("  MODEL C: XGBoost Gradient Boosting")
print("─"*50)

FEATURE_COLS = [
    'year','month','quarter','week_of_year','day_of_week','is_weekend',
    'is_peak_season','is_festival','days_to_festival',
    'lag_7d_units','lag_14d_units','lag_28d_units',
    'lag_364d_units',
    'roll_7d_mean_units','roll_14d_mean_units','roll_30d_mean_units',
    'roll_30d_std_units',
    'roll_30d_mean_revenue',
    'avg_discount','expanding_mean_units',
    'days_since_start','mom_growth',
    'season_winter','season_spring','season_summer','season_autumn',
    'category_encoded'
]

feat_clean = feat.dropna(subset=FEATURE_COLS + ['target_next30d']).copy()

# Temporal split: train before 2024-07, test after
train_df = feat_clean[feat_clean['date'] < '2024-07-01']
test_df  = feat_clean[(feat_clean['date'] >= '2024-07-01') & (feat_clean['date'] < '2025-01-01')]

X_train = train_df[FEATURE_COLS]
y_train = train_df['target_next30d']
X_test  = test_df[FEATURE_COLS]
y_test  = test_df['target_next30d']

xgb_model = xgb.XGBRegressor(
    n_estimators=500,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_alpha=0.1,
    reg_lambda=1.0,
    random_state=42,
    verbosity=0
)
xgb_model.fit(X_train, y_train,
              eval_set=[(X_test, y_test)],
              verbose=False)

y_pred_xgb = xgb_model.predict(X_test)
mae_xgb  = mean_absolute_error(y_test, y_pred_xgb)
rmse_xgb = np.sqrt(mean_squared_error(y_test, y_pred_xgb))
r2_xgb   = r2_score(y_test, y_pred_xgb)
print(f"   XGBoost → MAE={mae_xgb:.2f}  RMSE={rmse_xgb:.2f}  R²={r2_xgb:.3f}")

# Feature importance
fi_xgb = pd.DataFrame({'feature': FEATURE_COLS,
                        'importance': xgb_model.feature_importances_}
                      ).sort_values('importance', ascending=False)

# Plot feature importance
fig, ax = plt.subplots(figsize=(10, 7))
top20 = fi_xgb.head(20)
ax.barh(top20['feature'][::-1], top20['importance'][::-1], color=BRAND_COLOR)
ax.set_title('🌲XGBoost Feature Importance (Top 20)', fontsize=12, fontweight='bold')
ax.set_xlabel('Importance Score')
plt.tight_layout()
plt.savefig(f"{PLOT_PATH}08_xgboost_feature_importance.png", dpi=150, bbox_inches='tight')
plt.close()
print("✅ XGBoost: Trained & feature importance saved")

# ═══════════════════════════════════════════════════════════
# MODEL D — LightGBM
# ═══════════════════════════════════════════════════════════
print("\n" + "─"*50)
print("  MODEL D: LightGBM")
print("─"*50)

lgb_model = lgb.LGBMRegressor(
    n_estimators=500,
    max_depth=6,
    learning_rate=0.05,
    num_leaves=63,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_alpha=0.1,
    reg_lambda=1.0,
    random_state=42,
    verbose=-1
)
lgb_model.fit(X_train, y_train,
              eval_set=[(X_test, y_test)],
              callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(period=-1)])

y_pred_lgb = lgb_model.predict(X_test)
mae_lgb  = mean_absolute_error(y_test, y_pred_lgb)
rmse_lgb = np.sqrt(mean_squared_error(y_test, y_pred_lgb))
r2_lgb   = r2_score(y_test, y_pred_lgb)
print(f"   LightGBM → MAE={mae_lgb:.2f}  RMSE={rmse_lgb:.2f}  R²={r2_lgb:.3f}")
print("✅ LightGBM: Trained")

# ═══════════════════════════════════════════════════════════
# MODEL COMPARISON PLOT
# ═══════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('📊  Model Comparison — Actual vs Predicted (Test Set)', fontsize=13, fontweight='bold')

for ax, preds, name, color in zip(
    axes,
    [y_pred_xgb, y_pred_lgb],
    ['XGBoost', 'LightGBM'],
    [BRAND_COLOR, '#0F3460']
):
    ax.scatter(y_test, preds, alpha=0.3, s=10, color=color)
    lims = [min(y_test.min(), preds.min()), max(y_test.max(), preds.max())]
    ax.plot(lims, lims, 'k--', linewidth=1, label='Perfect Fit')
    ax.set_xlabel('Actual Units')
    ax.set_ylabel('Predicted Units')
    ax.set_title(f'{name}  (R²={r2_score(y_test, preds):.3f})', fontweight='bold')
    ax.legend()

plt.tight_layout()
plt.savefig(f"{PLOT_PATH}09_model_comparison.png", dpi=150, bbox_inches='tight')
plt.close()
print("✅ Model comparison plot saved")

# ═══════════════════════════════════════════════════════════
# GENERATE 2025 FORECASTS (Monthly, per category) using best model
# Use LightGBM for monthly category forecast
# ═══════════════════════════════════════════════════════════
print("\n── GENERATING 2025 MONTHLY FORECASTS ──")

# Build 2025 feature rows (manually construct feature vector for each cat × month)
forecast_rows = []
last_actuals = feat.groupby('category').apply(
    lambda x: x.sort_values('date').tail(60)
).reset_index(drop=True)

cat_encoded = {c: i for i, c in enumerate(feat['category'].unique())}
month_names = {1:'Jan',2:'Feb',3:'Mar',4:'Apr',5:'May',6:'Jun',
               7:'Jul',8:'Aug',9:'Sep',10:'Oct',11:'Nov',12:'Dec'}
festival_months_2025 = {10, 11}  # Diwali season 2025

for cat in categories:
    cat_feats = feat[feat['category'] == cat].sort_values('date')
    last_row  = cat_feats.iloc[-1]

    for m in range(1, 13):
        is_peak = 1 if m in [6,7,11,12] else 0
        is_fest = 1 if m in festival_months_2025 else 0
        season_enc = {'winter':(m in [12,1,2]), 'spring':(m in [3,4,5]),
                      'summer':(m in [6,7,8]),  'autumn':(m in [9,10,11])}

        row = {
            'year': 2025, 'month': m,
            'quarter': (m-1)//3 + 1,
            'week_of_year': m * 4,
            'day_of_week': 0,
            'is_weekend': 0,
            'is_peak_season': is_peak,
            'is_festival': is_fest,
            'days_to_festival': 0 if is_fest else 15,
            'lag_7d_units':  float(last_row.get('roll_7d_mean_units', last_row['units_sold'])),
            'lag_14d_units': float(last_row.get('roll_14d_mean_units', last_row['units_sold'])),
            'lag_28d_units': float(last_row.get('roll_30d_mean_units', last_row['units_sold'])),
            'lag_364d_units': float(cat_feats[cat_feats['month'] == m]['units_sold'].mean()
                                    if len(cat_feats[cat_feats['month'] == m]) > 0 else last_row['units_sold']),
            'roll_7d_mean_units':  float(last_row.get('roll_7d_mean_units', last_row['units_sold'])),
            'roll_14d_mean_units': float(last_row.get('roll_14d_mean_units', last_row['units_sold'])),
            'roll_30d_mean_units': float(last_row.get('roll_30d_mean_units', last_row['units_sold'])),
            'roll_30d_std_units':  float(last_row.get('roll_30d_std_units', 5)),
            'roll_30d_mean_revenue': float(last_row.get('roll_30d_mean_revenue', last_row['revenue'])),
            'avg_discount': 15 if is_fest else 5,
            'expanding_mean_units': float(last_row.get('expanding_mean_units', last_row['units_sold'])),
            'days_since_start': 1826 + m * 30,
            'mom_growth': 0.05,
            'season_winter': int(season_enc['winter']),
            'season_spring': int(season_enc['spring']),
            'season_summer': int(season_enc['summer']),
            'season_autumn': int(season_enc['autumn']),
            'category_encoded': cat_encoded.get(cat, 0),
            'category': cat,
            'month_name': month_names[m],
        }
        forecast_rows.append(row)

fc_df = pd.DataFrame(forecast_rows)
X_fc  = fc_df[FEATURE_COLS]

fc_df['lgb_units_30d']   = lgb_model.predict(X_fc).clip(0)
fc_df['xgb_units_30d']   = xgb_model.predict(X_fc).clip(0)
fc_df['ensemble_units']  = (fc_df['lgb_units_30d'] * 0.6 + fc_df['xgb_units_30d'] * 0.4)
fc_df['forecast_units']  = fc_df['ensemble_units'].round(0).astype(int)

# Adjust with Prophet if available
if 'Prophet' in results_all:
    for cat in categories:
        prophet_cat = results_all['Prophet'].get(cat)
        if prophet_cat is not None:
            for _, prow in prophet_cat.iterrows():
                m = prow['date'].month
                mask = (fc_df['category'] == cat) & (fc_df['month'] == m)
                if mask.any():
                    p_val = max(0, prow['forecast_units'])
                    fc_df.loc[mask, 'prophet_units'] = round(p_val)
                    # Blend: 40% Prophet + 60% ensemble
                    fc_df.loc[mask, 'forecast_units'] = round(
                        0.4 * p_val + 0.6 * fc_df.loc[mask,'ensemble_units'].values[0]
                    )

fc_df['forecast_units'] = fc_df['forecast_units'].clip(lower=0).astype(int)

# Save
fc_df.to_csv(f"{OUTPUT_PATH}monthly_forecasts_2025.csv", index=False)
print(f"✅ 2025 Monthly forecasts saved → {OUTPUT_PATH}monthly_forecasts_2025.csv")

# ── Summary Table ─────────────────────────────────────────────
print("\n── 2025 MONTHLY FORECAST SUMMARY (Units by Category) ──")
pivot_fc = fc_df.pivot_table(values='forecast_units', index='month_name', columns='category',
                              aggfunc='sum')
month_order = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']
pivot_fc = pivot_fc.reindex(month_order)
print(pivot_fc.to_string())

annual_by_cat = fc_df.groupby('category')['forecast_units'].sum()
print("\n── 2025 ANNUAL FORECAST BY CATEGORY ──")
print(annual_by_cat.to_string())
print(f"\n   Total 2025 Forecast Units: {annual_by_cat.sum():,.0f}")

print("\n" + "="*60)
print("  FORECASTING MODELS COMPLETE ✅")
print("  Outputs saved: prophet, sarima, lgb, xgb, ensemble")
print("="*60)
