
import os
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path

BASE = Path(__file__).resolve().parents[2]
data_dir = BASE / "data" / "raw"
data_dir.mkdir(parents=True, exist_ok=True)

np.random.seed(42)

dates = pd.date_range(end=pd.Timestamp.today().normalize(), periods=180, freq="D")
stores = [f"S{i:02d}" for i in range(1, 6)]
products = [f"P{i:03d}" for i in range(1, 11)]

rows = []
for s in stores:
    for p in products:
        level = np.random.randint(20, 120)
        season = (np.sin(np.linspace(0, 3*np.pi, len(dates))) + 1) * 0.5  # 0..1
        noise = np.random.normal(0, 5, size=len(dates))
        promo_days = np.random.choice([0,1], size=len(dates), p=[0.9, 0.1]).astype(bool)
        price = np.random.uniform(10, 30)
        qty = np.clip(level * (1 + 0.6*season) + noise + promo_days*10, 0, None).round().astype(int)
        for d, q, promo in zip(dates, qty, promo_days):
            # tiny random walk on price
            price += np.random.normal(0, 0.05)
            rows.append({
                "date": d.date(),
                "store_id": s,
                "product_id": p,
                "qty": int(q),
                "revenue": float(q * price),
                "promo_flag": bool(promo),
                "price": float(max(price, 0.1)),
            })

df = pd.DataFrame(rows)
df.to_csv(BASE / "data" / "raw" / "sales.csv", index=False)
print("Wrote", len(df), "rows to data/raw/sales.csv")
