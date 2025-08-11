
# Smart Retail Intelligence — by **Bernadus Boli**

Forecasting • Promo/Price Uplift • FastAPI • Streamlit • MLOps (CI)

![cover](docs/images/cover.png)

<!-- Update this badge to your own repo slug, e.g., bernadus-boli/smart-retail-intel -->
[![CI](https://img.shields.io/github/actions/workflow/status/yourname/smart-retail-intel/ci.yml?label=CI)](#)
[![Python](https://img.shields.io/badge/Python-3.11-blue)](#)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **Ringkas:** Proyek portofolio end‑to‑end yang saya bangun untuk menonjolkan peran **AI Engineer & Data Analyst**—mulai dari data pipeline, model peramalan **XGBoost**, estimator **uplift** untuk promo/harga, **API FastAPI**, **dashboard Streamlit** dengan *what‑if*, hingga **GitHub Actions CI**.

---

## ✨ Fitur Utama
- **Demand Forecasting (XGBoost)**: model global dengan encoding store/product, fitur lag & kalender, *recursive horizon*.
- **Baseline Forecast**: MA7 sederhana untuk pembanding cepat.
- **Promo/Price Uplift**: pendekatan *two‑model* (treated vs control) untuk mengukur dampak skenario promosi/penyesuaian harga.
- **API FastAPI**: endpoint `/forecast`, `/forecast/xgb`, dan `/uplift` dengan dokumentasi OpenAPI.
- **Dashboard Streamlit**: histori penjualan, pemilihan model, *what‑if* (price/promo), grafik uplift & metrik ringkas.
- **CI**: workflow GitHub Actions untuk menjalankan unit test.

---

## 🧭 Arsitektur
```
[Data (Synthetic CSV)] → [Feature Build] → [Model Training (XGB)]
                                         ↘
                                    [FastAPI Inference] → [Streamlit Dashboard]
```

---

## 🗂️ Struktur Proyek
```
smart-retail-intel/
├─ app/                 # Streamlit dashboard
├─ api/                 # FastAPI service
├─ src/
│  ├─ data/             # data generation
│  ├─ features/         # feature utils
│  ├─ models/           # training: baseline & XGB
│  ├─ uplift/           # two-model uplift trainer
│  └─ utils/
├─ sql/                 # skema & seed (opsional, Postgres)
├─ infra/               # docker-compose (opsional)
├─ airflow/             # DAG skeleton (opsional)
├─ docs/images/         # cover & screenshots
├─ tests/               # pytest examples
├─ .github/workflows/   # CI pipeline
├─ requirements.txt
└─ README.md
```

---

## 🚀 Quickstart (Local Dev)
**Prasyarat**: Python 3.10/3.11, `pip`

```bash
# 1) Virtual env & install
python -m venv .venv && source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2) Generate data sintetis
python -m src.data.make_mock_data

# 3) Latih model (opsional baseline)
python -m src.models.train_baseline

# 4) Latih model XGBoost & Uplift (advanced)
python -m src.models.train_xgb
python -m src.uplift.train_uplift

# 5) Jalankan API & UI
uvicorn api.main:app --reload          # Swagger di http://localhost:8000/docs
streamlit run app/app.py               # App di http://localhost:8501
```

> **Catatan**: Set environment `MLFLOW_TRACKING_URI` ke `file:./mlruns` jika ingin melacak eksperimen dengan MLflow.

---

## 🧪 API Endpoints
- `POST /forecast` — baseline MA7 dengan knob *what‑if* (price, promo)
- `POST /forecast/xgb` — peramalan XGBoost (recursive)
- `POST /uplift` — estimasi uplift skenario vs kontrol

**Contoh Request** `POST /forecast/xgb`
```json
{
  "store_id": "S01",
  "product_id": "P001",
  "horizon": 14,
  "price_delta_pct": 5.0,
  "promo_flag": true
}
```

**Contoh Response (ringkas)**
```json
{
  "model": "xgb",
  "forecast": [
    {"date": "2025-08-13", "qty_forecast": 87.2},
    {"date": "2025-08-14", "qty_forecast": 88.0}
  ]
}
```

**Contoh Request** `POST /uplift`
```json
{
  "store_id": "S01",
  "product_id": "P001",
  "horizon": 14,
  "base_price_delta_pct": 0.0,
  "scenario_price_delta_pct": -10.0,
  "scenario_promo_flag": true
}
```

**Contoh Response (ringkas)**
```json
{
  "results": [
    {"date": "2025-08-13", "qty_control": 80.4, "qty_treated": 93.7, "uplift_units": 13.3}
  ]
}
```

---

## 📊 Evaluasi
- **Baseline**: `train_baseline` menampilkan sMAPE (lag‑7).
- **XGB**: `train_xgb` menyimpan `models/xgb/meta.json` dengan `val_mae` hasil *time aware CV*.
- **Uplift**: lihat `uplift_units` & `uplift_pct` di dashboard (panel kanan).

---

## 🖥️ Dashboard
- Pilih `Store` & `Product`, atur `horizon`, lalu pilih model (**baseline**/**xgb**).
- Uji *what‑if* (Δ harga, flag promo); dashboard akan menampilkan forecast & kurva uplift.

---

## 🏗️ CI (GitHub Actions)
Workflow minimal untuk test otomatis berada di `.github/workflows/ci.yml`.

---

## 🐳 Docker (Opsional)
```bash
# Jalankan API & Streamlit via Docker Compose
docker compose -f infra/docker-compose.yml up --build
```

---

## 📝 Lisensi
Kode dirilis di bawah **MIT License**. Data yang digunakan bersifat **sintetis**.

---

## 👤 Author
**Bernadus Boli**  
AI Engineer / Data Analyst  
LinkedIn & GitHub: _silakan ganti badge/URL sesuai akun Anda_

---

## 📌 Roadmap Singkat
- v0: baseline + XGB + uplift + API + dashboard (rilis ini)
- v1: monitoring data drift (Evidently) & scheduling Airflow
- v1.1: recommender sederhana + AB testing simulator
- v1.2: Power BI executive view

---

## 🙌 Ucapan Terima Kasih
Komunitas open‑source: FastAPI, Streamlit, XGBoost, scikit‑learn, MLflow, dan lainnya.

---

### Tips Publish
- Ganti badge CI dengan repo Anda: `yourname/smart-retail-intel` → `bernandus-boli/smart-retail-intel` (atau username Anda yang benar).
- Tambahkan screenshots ke `docs/images/` dan sematkan di README.
- Buat *demo GIF* <10 detik untuk memperkuat tampilan repo.
