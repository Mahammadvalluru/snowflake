from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st


st.set_page_config(page_title="Snitch Statistics Dashboard", layout="wide")

BASE_DIR = Path(__file__).resolve().parent
OUTPUTS_DIR = BASE_DIR / "outputs"


@st.cache_data
def load_csv(file_name: str) -> pd.DataFrame:
    file_path = OUTPUTS_DIR / file_name
    if not file_path.exists():
        raise FileNotFoundError(f"Missing file: {file_path}")
    return pd.read_csv(file_path)


st.title("📊 Snitch Forecast & Inventory Dashboard")
st.caption("Frontend statistics view generated from pipeline output files")

required_files = {
    "monthly_forecasts_2025.csv": "Monthly category forecasts",
    "prediction_next_month_jan2025.csv": "January SKU stock predictions",
    "prediction_annual_2025.csv": "Annual SKU demand predictions",
    "category_inventory_metrics.csv": "Category inventory metrics",
    "critical_reorder_alerts.csv": "Critical reorder alerts",
}

missing_files = [
    f"{file_name} ({label})"
    for file_name, label in required_files.items()
    if not (OUTPUTS_DIR / file_name).exists()
]

if missing_files:
    st.error("Required output files are missing. Run the data pipeline first.")
    for missing in missing_files:
        st.write(f"- {missing}")
    st.stop()

monthly_fc = load_csv("monthly_forecasts_2025.csv")
monthly_fc = monthly_fc.sort_values(["month", "category"])
jan_pred = load_csv("prediction_next_month_jan2025.csv")
annual_pred = load_csv("prediction_annual_2025.csv")
category_metrics = load_csv("category_inventory_metrics.csv")
critical_alerts = load_csv("critical_reorder_alerts.csv")

st.sidebar.header("Filters")
categories = sorted(monthly_fc["category"].dropna().unique().tolist())
selected_categories = st.sidebar.multiselect(
    "Category",
    options=categories,
    default=categories,
)

if selected_categories:
    monthly_fc_filtered = monthly_fc[monthly_fc["category"].isin(selected_categories)]
    jan_pred_filtered = jan_pred[jan_pred["category"].isin(selected_categories)]
    annual_pred_filtered = annual_pred[annual_pred["category"].isin(selected_categories)]
    category_metrics_filtered = category_metrics[category_metrics["category"].isin(selected_categories)]
    critical_alerts_filtered = critical_alerts[critical_alerts["category"].isin(selected_categories)]
else:
    monthly_fc_filtered = monthly_fc.iloc[0:0]
    jan_pred_filtered = jan_pred.iloc[0:0]
    annual_pred_filtered = annual_pred.iloc[0:0]
    category_metrics_filtered = category_metrics.iloc[0:0]
    critical_alerts_filtered = critical_alerts.iloc[0:0]

total_annual_units = int(annual_pred_filtered["annual_forecast_units"].sum()) if "annual_forecast_units" in annual_pred_filtered else 0
total_annual_revenue = float(annual_pred_filtered["annual_forecast_revenue"].sum()) if "annual_forecast_revenue" in annual_pred_filtered else 0.0
jan_stock_needed = int(jan_pred_filtered["stock_needed_jan"].sum()) if "stock_needed_jan" in jan_pred_filtered else 0
critical_count = int(len(critical_alerts_filtered))

kpi_1, kpi_2, kpi_3, kpi_4 = st.columns(4)
kpi_1.metric("Annual Forecast Units", f"{total_annual_units:,}")
kpi_2.metric("Annual Forecast Revenue", f"₹{total_annual_revenue:,.0f}")
kpi_3.metric("Jan Stock Needed", f"{jan_stock_needed:,}")
kpi_4.metric("Critical Reorder SKUs", f"{critical_count:,}")

left, right = st.columns(2)

with left:
    st.subheader("Monthly Forecast by Category")
    fig_monthly = px.line(
        monthly_fc_filtered,
        x="month_name",
        y="forecast_units",
        color="category",
        markers=True,
        category_orders={
            "month_name": ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
        },
    )
    fig_monthly.update_layout(legend_title_text="Category", xaxis_title="Month", yaxis_title="Forecast Units")
    st.plotly_chart(fig_monthly, use_container_width=True)

with right:
    st.subheader("Category Inventory Metrics")
    fig_inventory = px.bar(
        category_metrics_filtered,
        x="category",
        y=["avg_daily_demand", "safety_stock", "reorder_point"],
        barmode="group",
    )
    fig_inventory.update_layout(xaxis_title="Category", yaxis_title="Units")
    st.plotly_chart(fig_inventory, use_container_width=True)

bottom_left, bottom_right = st.columns(2)

with bottom_left:
    st.subheader("Top 20 SKUs by Jan Stock Needed")
    top_jan = jan_pred_filtered.sort_values("stock_needed_jan", ascending=False).head(20)
    fig_top_sku = px.bar(
        top_jan,
        x="stock_needed_jan",
        y="product_name",
        color="category",
        orientation="h",
        hover_data=["sku_id", "color", "jan_forecast_units", "safety_stock_jan"],
    )
    fig_top_sku.update_layout(yaxis={"categoryorder": "total ascending"}, xaxis_title="Stock Needed", yaxis_title="SKU")
    st.plotly_chart(fig_top_sku, use_container_width=True)

with bottom_right:
    st.subheader("Critical Reorder Alerts")
    st.dataframe(
        critical_alerts_filtered.sort_values("avg_closing_stock").reset_index(drop=True),
        use_container_width=True,
        height=420,
    )

st.subheader("Filtered Data Tables")
tab1, tab2, tab3 = st.tabs(["Annual Forecast", "January Forecast", "Category Metrics"])
with tab1:
    st.dataframe(
        annual_pred_filtered.sort_values("annual_forecast_units", ascending=False).reset_index(drop=True),
        use_container_width=True,
        height=300,
    )
with tab2:
    st.dataframe(
        jan_pred_filtered.sort_values("stock_needed_jan", ascending=False).reset_index(drop=True),
        use_container_width=True,
        height=300,
    )
with tab3:
    st.dataframe(category_metrics_filtered.reset_index(drop=True), use_container_width=True, height=300)
