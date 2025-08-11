
from datetime import datetime
from typing import List
import os, json
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field
from pathlib import Path

app = FastAPI(title="Smart Retail Intelligence API")

DATA_PATH = os.environ.get("DATA_PATH", "data/raw/sales.csv")
BASE = Path(__file__).resolve().parents[1].parent
XGB_DIR = BASE / "models" / "xgb"
UPLIFT_DIR = BASE / "models" / "uplift"

class ForecastRequest(BaseModel):
    store_id: str
    product_id: str
    horizon: int = Field(ge=1, le=60, description="Forecast horizon in days")
    price_delta_pct: float = 0.0
    promo_flag: bool = False

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/forecast")
def forecast(req: ForecastRequest):
    if not os.path.exists(DATA_PATH):
        return {"forecast": [], "note": "No data found. Run: python -m src.data.make_mock_data"}

    df = pd.read_csv(DATA_PATH, parse_dates=["date"])
    sub = df[(df.store_id == req.store_id) & (df.product_id == req.product_id)].sort_values("date").copy()
    if sub.empty:
        return {"forecast": [], "note": "No history for given store/product"}

    sub["qty_ma7"] = sub["qty"].rolling(window=7, min_periods=1).mean()
    last_date = sub["date"].max()
    baseline = sub["qty_ma7"].iloc[-1]

    adj = baseline * (1 - 0.012 * req.price_delta_pct)
    if req.promo_flag:
        adj *= 1.10

    out = []
    for i in range(1, req.horizon + 1):
        d = last_date + pd.Timedelta(days=i)
        out.append({"date": d.strftime("%Y-%m-%d"), "qty_forecast": float(max(adj, 0.0))})

    return {"forecast": out, "model": "baseline"}

# ---------- XGB utilities ----------
def _load_xgb():
    if not (XGB_DIR / "meta.json").exists():
        return None, None
    with open(XGB_DIR / "meta.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    model = None
    if meta.get("saved_as") == "xgboost_json":
        try:
            from xgboost import XGBRegressor
            model = XGBRegressor()
            model.load_model(XGB_DIR / "model.json")
        except Exception:
            model = None
    else:
        try:
            import joblib
            model = joblib.load(XGB_DIR / "model.joblib")
        except Exception:
            model = None
    return model, meta

def _encode_ids(store_id, product_id, mapping):
    s = mapping["stores"].get(store_id, -1)
    p = mapping["products"].get(product_id, -1)
    return s, p

@app.post("/forecast/xgb")
def forecast_xgb(req: ForecastRequest):
    if not os.path.exists(DATA_PATH):
        return {"forecast": [], "note": "No data found. Run: python -m src.data.make_mock_data"}

    model, meta = _load_xgb()
    if model is None:
        return {"forecast": [], "note": "XGB model not found. Train it: python -m src.models.train_xgb"}

    df = pd.read_csv(DATA_PATH, parse_dates=["date"])
    sub = df[(df.store_id == req.store_id) & (df.product_id == req.product_id)].sort_values("date").copy()
    if sub.empty:
        return {"forecast": [], "note": "No history for given store/product"}

    # prepare recent lags
    sub = sub.sort_values("date")
    # ensure needed columns
    for c in ["price"]:
        if c not in sub.columns:
            sub[c] = 0.0
    # latest price & promo
    last_price = float(sub["price"].iloc[-1])
    last_date = sub["date"].max()

    # build rolling lags
    sub["lag_1"] = sub["qty"].shift(1)
    sub["lag_7"] = sub["qty"].shift(7)
    sub["lag_28"] = sub["qty"].shift(28)
    sub["ma7"] = sub["qty"].rolling(7, min_periods=1).mean()
    sub = sub.dropna(subset=["lag_1","lag_7","lag_28"]).copy()

    # if too short, fallback
    if sub.empty:
        return {"forecast": [], "note": "Not enough history for lags, try baseline /forecast"}

    lag1 = float(sub["qty"].iloc[-1])
    lag7_hist = sub["qty"].tail(7).tolist()
    lag28_hist = sub["qty"].tail(28).tolist() if len(sub) >= 28 else (sub["qty"].tolist() + sub["qty"].tolist())[:28]

    s_code, p_code = _encode_ids(req.store_id, req.product_id, meta["mapping"])
    out = []
    future_lag_buffer = list(sub["qty"].tail(28).values)

    for i in range(1, req.horizon + 1):
        d = last_date + pd.Timedelta(days=i)
        dow = d.dayofweek
        week = int(d.isocalendar().week)
        month = d.month
        year = d.year
        # apply what-if
        price = last_price * (1 + req.price_delta_pct/100.0)
        promo = 1 if req.promo_flag else 0

        # lags from buffer
        lag_1 = future_lag_buffer[-1] if future_lag_buffer else lag1
        lag_7 = future_lag_buffer[-7] if len(future_lag_buffer) >= 7 else lag1
        lag_28 = future_lag_buffer[-28] if len(future_lag_buffer) >= 28 else lag1
        ma7 = pd.Series(future_lag_buffer[-7:] if len(future_lag_buffer) >= 7 else future_lag_buffer).mean()

        row = [[s_code, p_code, dow, week, month, year, price, promo, lag_1, lag_7, lag_28, ma7]]
        yhat = float(model.predict(row)[0])
        yhat = max(yhat, 0.0)
        out.append({"date": d.strftime("%Y-%m-%d"), "qty_forecast": yhat})
        future_lag_buffer.append(yhat)

    return {"forecast": out, "model": "xgb", "note": "Trained global model with store/product encoding."}

class UpliftRequest(BaseModel):
    store_id: str
    product_id: str
    horizon: int = Field(ge=1, le=60)
    base_price_delta_pct: float = 0.0
    scenario_price_delta_pct: float = 0.0
    scenario_promo_flag: bool = True

def _load_uplift():
    if not (UPLIFT_DIR / "meta.json").exists():
        return None, None, None
    with open(UPLIFT_DIR / "meta.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    lib = meta["lib"]
    model_t = model_c = None
    try:
        if lib == "xgb":
            from xgboost import XGBRegressor
            model_t = XGBRegressor()
            model_t.load_model(UPLIFT_DIR / "treated.json")
            model_c = XGBRegressor()
            model_c.load_model(UPLIFT_DIR / "control.json")
        else:
            import joblib
            model_t = joblib.load(UPLIFT_DIR / "treated.joblib")
            model_c = joblib.load(UPLIFT_DIR / "control.joblib")
    except Exception:
        return None, None, None
    return model_t, model_c, meta

@app.post("/uplift")
def uplift(req: UpliftRequest):
    if not os.path.exists(DATA_PATH):
        return {"detail": "No data found."}

    model_t, model_c, meta = _load_uplift()
    if model_t is None:
        return {"detail": "Uplift models not found. Train: python -m src.uplift.train_uplift"}

    df = pd.read_csv(DATA_PATH, parse_dates=["date"])
    sub = df[(df.store_id == req.store_id) & (df.product_id == req.product_id)].sort_values("date").copy()
    if sub.empty:
        return {"detail": "No history for given store/product"}

    # latest stats
    last_price = float(sub["price"].iloc[-1])
    last_date = sub["date"].max()

    # lags buffer
    sub["lag_1"] = sub["qty"].shift(1)
    sub["lag_7"] = sub["qty"].shift(7)
    sub["lag_28"] = sub["qty"].shift(28)
    sub["ma7"] = sub["qty"].rolling(7, min_periods=1).mean()
    sub = sub.dropna(subset=["lag_1","lag_7","lag_28"]).copy()
    if sub.empty:
        return {"detail": "Insufficient history for lags"}

    buffer = list(sub["qty"].tail(28).values)

    s_code = meta["mapping"]["stores"].get(req.store_id, -1)
    p_code = meta["mapping"]["products"].get(req.product_id, -1)

    FEATURES = meta["features"]

    def predict_qty(model, price, promo, lag_buf, d):
        dow = d.dayofweek
        week = int(d.isocalendar().week)
        month = d.month
        year = d.year
        lag_1 = lag_buf[-1]
        lag_7 = lag_buf[-7] if len(lag_buf) >= 7 else lag_buf[-1]
        lag_28 = lag_buf[-28] if len(lag_buf) >= 28 else lag_buf[-1]
        ma7 = pd.Series(lag_buf[-7:]).mean() if len(lag_buf) >= 7 else pd.Series(lag_buf).mean()
        row = [s_code, p_code, dow, week, month, year, price, lag_1, lag_7, lag_28, ma7]
        return float(model.predict([row])[0])

    out = []
    for i in range(1, req.horizon + 1):
        d = last_date + pd.Timedelta(days=i)
        base_price = last_price * (1 + req.base_price_delta_pct/100.0)
        sc_price = last_price * (1 + req.scenario_price_delta_pct/100.0)

        # predict control (no promo)
        y_c = max(0.0, predict_qty(model_c, base_price, 0, buffer, d))
        # predict treated (with promo as requested)
        y_t = max(0.0, predict_qty(model_t, sc_price, 1 if req.scenario_promo_flag else 0, buffer, d))

        uplift_units = y_t - y_c
        out.append({
            "date": d.strftime("%Y-%m-%d"),
            "qty_control": y_c,
            "qty_treated": y_t,
            "uplift_units": uplift_units
        })
        buffer.append(y_c)  # evolve baseline buffer conservatively

    return {"results": out}
