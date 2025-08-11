
import os, json
import pandas as pd
import numpy as np
from pathlib import Path
from src.models.features_ts import make_lag_features, encode_categoricals

BASE = Path(__file__).resolve().parents[2]
data_path = BASE / "data" / "raw" / "sales.csv"
models_dir = BASE / "models" / "uplift"
models_dir.mkdir(parents=True, exist_ok=True)

def main():
    if not data_path.exists():
        raise SystemExit("No data. Run: python -m src.data.make_mock_data")

    df = pd.read_csv(data_path, parse_dates=["date"])
    feat = make_lag_features(df)
    feat, mapping = encode_categoricals(feat)
    feat = feat.dropna(subset=["lag_1","lag_7","lag_28"]).copy()

    FEATURES = ["store_code","product_code","dow","week","month","year","price","lag_1","lag_7","lag_28","ma7"]
    TARGET = "qty"

    treated = feat[feat["promo_flag"] == True]
    control = feat[feat["promo_flag"] == False]

    try:
        from xgboost import XGBRegressor
        model_t = XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, random_state=42, tree_method="hist")
        model_c = XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, random_state=42, tree_method="hist")
        lib = "xgb"
    except Exception:
        from sklearn.ensemble import RandomForestRegressor
        model_t = model_c = RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1)
        lib = "rf"

    model_t.fit(treated[FEATURES].values, treated[TARGET].values)
    model_c.fit(control[FEATURES].values, control[TARGET].values)

    # persist
    if lib == "xgb":
        model_t.save_model(models_dir / "treated.json")
        model_c.save_model(models_dir / "control.json")
    else:
        import joblib
        joblib.dump(model_t, models_dir / "treated.joblib")
        joblib.dump(model_c, models_dir / "control.joblib")

    meta = {"features": FEATURES, "mapping": mapping, "lib": lib}
    with open(models_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print("Saved uplift models ({})".format(lib))

if __name__ == "__main__":
    main()
