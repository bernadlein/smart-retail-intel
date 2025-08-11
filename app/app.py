
import os
import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="Smart Retail Intelligence", layout="wide")
API_URL = os.environ.get("API_URL", "http://localhost:8000")

st.title("🛒 Smart Retail Intelligence — Dashboard")

data_path = "data/raw/sales.csv"
if not os.path.exists(data_path):
    st.warning("Mock data not found. Please run: `python -m src.data.make_mock_data`")
    st.stop()

df = pd.read_csv(data_path, parse_dates=["date"])
store = st.sidebar.selectbox("Store", sorted(df["store_id"].unique()))
product = st.sidebar.selectbox("Product", sorted(df["product_id"].unique()))
horizon = st.sidebar.slider("Forecast horizon (days)", 7, 60, 14)
model_choice = st.sidebar.radio("Model", ["baseline", "xgb"])

st.sidebar.markdown("### What-if scenario")
price_delta = st.sidebar.number_input("Scenario Price Δ (%)", value=0.0, step=1.0, format="%.1f")
promo_flag = st.sidebar.checkbox("Promo?", value=False)

sub = df[(df.store_id == store) & (df.product_id == product)].sort_values("date")
st.subheader(f"History — Store {store}, Product {product}")
st.line_chart(sub.set_index("date")["qty"])

cols = st.columns(2)

if st.button("Run Forecast"):
    payload = {"store_id": store, "product_id": product, "horizon": horizon, "price_delta_pct": price_delta, "promo_flag": promo_flag}
    try:
        endpoint = "/forecast/xgb" if model_choice == "xgb" else "/forecast"
        r = requests.post(f"{API_URL}{endpoint}", json=payload, timeout=60)
        r.raise_for_status()
        fc = pd.DataFrame(r.json()["forecast"])
        fc["date"] = pd.to_datetime(fc["date"])
        with cols[0]:
            st.subheader("Forecast")
            st.line_chart(fc.set_index("date")["qty_forecast"])
            st.download_button("Download forecast (CSV)", fc.to_csv(index=False), file_name="forecast.csv")
    except Exception as e:
        st.error(f"Forecast error: {e}")

    # Uplift: compare baseline vs promo scenario
    try:
        ul_payload = {
            "store_id": store,
            "product_id": product,
            "horizon": horizon,
            "base_price_delta_pct": 0.0,
            "scenario_price_delta_pct": price_delta,
            "scenario_promo_flag": promo_flag
        }
        ur = requests.post(f"{API_URL}/uplift", json=ul_payload, timeout=60)
        if ur.ok:
            res = ur.json()
            if "results" in res:
                upl = pd.DataFrame(res["results"])
                upl["date"] = pd.to_datetime(upl["date"])
                upl["uplift_pct"] = (upl["uplift_units"] / upl["qty_control"].replace(0, pd.NA)) * 100
                with cols[1]:
                    st.subheader("Uplift (Scenario vs Control)")
                    st.line_chart(upl.set_index("date")[["qty_control","qty_treated"]])
                    st.metric("Total uplift (units)", int(upl["uplift_units"].sum()))
                    st.metric("Avg uplift (%)", f"{upl['uplift_pct'].mean():.1f}%" if upl['uplift_pct'].notna().any() else "n/a")
            else:
                st.info(res.get("detail", "Uplift not available"))
        else:
            st.info("Uplift API not available")
    except Exception as e:
        st.info(f"Uplift calc issue: {e}")
