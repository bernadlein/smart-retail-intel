
-- Minimal schema for the portfolio demo
CREATE TABLE IF NOT EXISTS products (
  product_id TEXT PRIMARY KEY,
  category TEXT,
  brand TEXT,
  unit_price NUMERIC
);

CREATE TABLE IF NOT EXISTS stores (
  store_id TEXT PRIMARY KEY,
  city TEXT,
  region TEXT
);

CREATE TABLE IF NOT EXISTS calendar (
  date DATE PRIMARY KEY,
  is_holiday BOOLEAN,
  week INTEGER,
  month INTEGER
);

CREATE TABLE IF NOT EXISTS sales (
  date DATE,
  store_id TEXT,
  product_id TEXT,
  qty INTEGER,
  revenue NUMERIC,
  promo_flag BOOLEAN,
  price NUMERIC,
  PRIMARY KEY (date, store_id, product_id)
);

CREATE TABLE IF NOT EXISTS inventory (
  date DATE,
  store_id TEXT,
  product_id TEXT,
  on_hand INTEGER,
  on_order INTEGER,
  PRIMARY KEY (date, store_id, product_id)
);
