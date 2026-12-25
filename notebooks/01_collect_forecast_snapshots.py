# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # Midnight Chaser | 01 Collect forecast snapshots (bronze)
# MAGIC
# MAGIC Takes a snapshot of the Open-Meteo hourly forecast for 64 cities around New Year's Eve
# MAGIC (local Dec 31 and Jan 1), stores the **raw JSON in a Unity Catalog Volume**, and **appends** the
# MAGIC flattened rows to a Delta bronze table.
# MAGIC
# MAGIC Every run is one snapshot, so by Dec 31 the table holds the history of **how each city's
# MAGIC midnight forecast changed** (this is what Delta time travel and the revision analysis use later).
# MAGIC
# MAGIC **Run it now, then schedule it** (Jobs & Pipelines > Create job > Notebook task > Serverless,
# MAGIC schedule every 6 hours; Open-Meteo models update about every 6 hours).
# MAGIC
# MAGIC Capstone mapping: Spark pipeline (bronze), third-party API (Open-Meteo), Unity Catalog + Volume,
# MAGIC Workflows job, Delta history for time travel.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Config

# COMMAND ----------

from datetime import datetime, timezone
import json
import os
import time
import uuid

import requests

# Free Edition's default catalog is usually "workspace". Change it if you created your own catalog.
CATALOG = "workspace"
BRONZE = "mc_bronze"
SILVER = "mc_silver"
GOLD = "mc_gold"
VOLUME = "raw_forecasts"

FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
# Local dates to capture per city: Dec 31 (evening) and Jan 1 (after midnight)
NYE_START = "2026-12-31"
NYE_END = "2027-01-01"

HOURLY_VARS = [
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "precipitation_probability",
    "snowfall",
    "cloud_cover",
    "visibility",
    "wind_speed_10m",
    "wind_gusts_10m",
    "weather_code",
]

REQUEST_PAUSE_S = 0.3   # be polite to the free API
MAX_RETRIES = 3

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Create schemas and the raw-data Volume

# COMMAND ----------

for schema in (BRONZE, SILVER, GOLD):
    spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.{schema}")
spark.sql(f"CREATE VOLUME IF NOT EXISTS {CATALOG}.{BRONZE}.{VOLUME}")

RAW_ROOT = f"/Volumes/{CATALOG}/{BRONZE}/{VOLUME}/forecast"
print("Raw JSON lands in:", RAW_ROOT)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Cities (spread across time zones, including the early and late edges)

# COMMAND ----------

CITIES = [
    # (city, country, latitude, longitude)
    ("Kiritimati", "Kiribati", 1.87, -157.40),
    ("Auckland", "New Zealand", -36.85, 174.76),
    ("Sydney", "Australia", -33.87, 151.21),
    ("Melbourne", "Australia", -37.81, 144.96),
    ("Adelaide", "Australia", -34.93, 138.60),
    ("Tokyo", "Japan", 35.68, 139.69),
    ("Seoul", "South Korea", 37.57, 126.98),
    ("Shanghai", "China", 31.23, 121.47),
    ("Beijing", "China", 39.90, 116.41),
    ("Hong Kong", "China", 22.32, 114.17),
    ("Manila", "Philippines", 14.60, 120.98),
    ("Singapore", "Singapore", 1.35, 103.82),
    ("Kuala Lumpur", "Malaysia", 3.14, 101.69),
    ("Jakarta", "Indonesia", -6.21, 106.85),
    ("Bangkok", "Thailand", 13.76, 100.50),
    ("Dhaka", "Bangladesh", 23.81, 90.41),
    ("Kathmandu", "Nepal", 27.72, 85.32),
    ("Delhi", "India", 28.61, 77.21),
    ("Mumbai", "India", 19.08, 72.88),
    ("Dubai", "United Arab Emirates", 25.20, 55.27),
    ("Riyadh", "Saudi Arabia", 24.71, 46.68),
    ("Moscow", "Russia", 55.76, 37.62),
    ("Istanbul", "Turkey", 41.01, 28.98),
    ("Tel Aviv", "Israel", 32.09, 34.78),
    ("Cairo", "Egypt", 30.04, 31.24),
    ("Nairobi", "Kenya", -1.29, 36.82),
    ("Johannesburg", "South Africa", -26.20, 28.05),
    ("Lagos", "Nigeria", 6.52, 3.38),
    ("Helsinki", "Finland", 60.17, 24.94),
    ("Athens", "Greece", 37.98, 23.73),
    ("Stockholm", "Sweden", 59.33, 18.07),
    ("Copenhagen", "Denmark", 55.68, 12.57),
    ("Warsaw", "Poland", 52.23, 21.01),
    ("Berlin", "Germany", 52.52, 13.40),
    ("Prague", "Czechia", 50.08, 14.44),
    ("Vienna", "Austria", 48.21, 16.37),
    ("Rome", "Italy", 41.90, 12.50),
    ("Paris", "France", 48.86, 2.35),
    ("Amsterdam", "Netherlands", 52.37, 4.90),
    ("Madrid", "Spain", 40.42, -3.70),
    ("Casablanca", "Morocco", 33.57, -7.59),
    ("London", "United Kingdom", 51.51, -0.13),
    ("Edinburgh", "United Kingdom", 55.95, -3.19),
    ("Dublin", "Ireland", 53.35, -6.26),
    ("Lisbon", "Portugal", 38.72, -9.14),
    ("Reykjavik", "Iceland", 64.15, -21.94),
    ("Sao Paulo", "Brazil", -23.55, -46.63),
    ("Rio de Janeiro", "Brazil", -22.91, -43.17),
    ("Buenos Aires", "Argentina", -34.60, -58.38),
    ("Santiago", "Chile", -33.45, -70.67),
    ("Bogota", "Colombia", 4.71, -74.07),
    ("Lima", "Peru", -12.05, -77.04),
    ("Miami", "United States", 25.76, -80.19),
    ("New York", "United States", 40.71, -74.01),
    ("Toronto", "Canada", 43.65, -79.38),
    ("Chicago", "United States", 41.88, -87.63),
    ("Mexico City", "Mexico", 19.43, -99.13),
    ("Denver", "United States", 39.74, -104.99),
    ("Los Angeles", "United States", 34.05, -118.24),
    ("San Francisco", "United States", 37.77, -122.42),
    ("Vancouver", "Canada", 49.28, -123.12),
    ("Anchorage", "United States", 61.22, -149.90),
    ("Honolulu", "United States", 21.31, -157.86),
    ("Pago Pago", "American Samoa", -14.28, -170.70),
]
print(len(CITIES), "cities")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Fetch and flatten helpers

# COMMAND ----------

def fetch_forecast(lat, lon):
    """Call Open-Meteo for one location. Returns (http_status, payload_or_None, error_or_None)."""
    params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": ",".join(HOURLY_VARS),
        "start_date": NYE_START,
        "end_date": NYE_END,
        "timezone": "auto",
    }
    last_err, status = None, None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = requests.get(FORECAST_URL, params=params, timeout=30)
            status = resp.status_code
            if status == 200:
                return status, resp.json(), None
            last_err = f"HTTP {status}: {resp.text[:200]}"
        except Exception as exc:  # network error, bad JSON, timeout
            last_err = f"{type(exc).__name__}: {exc}"
        time.sleep(1.5 * attempt)
    return status, None, last_err


def flatten_response(payload, city, country, lat, lon, snapshot_id, snapshot_ts):
    """Turn one Open-Meteo response (parallel hourly arrays) into a list of row tuples."""
    hourly = payload.get("hourly") or {}
    times = hourly.get("time") or []
    rows = []
    for i, t in enumerate(times):
        def val(name):
            arr = hourly.get(name)
            if arr is None or i >= len(arr):
                return None
            return arr[i]

        wc = val("weather_code")
        rows.append((
            snapshot_ts,
            snapshot_id,
            city,
            country,
            float(lat),
            float(lon),
            payload.get("timezone"),
            payload.get("utc_offset_seconds"),
            t,  # local time string, e.g. 2026-12-31T23:00
            val("temperature_2m"),
            val("relative_humidity_2m"),
            val("precipitation"),
            val("precipitation_probability"),
            val("snowfall"),
            val("cloud_cover"),
            val("visibility"),
            val("wind_speed_10m"),
            val("wind_gusts_10m"),
            int(wc) if wc is not None else None,
        ))
    return rows

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Run one snapshot

# COMMAND ----------

snapshot_ts = datetime.now(timezone.utc)
snapshot_id = snapshot_ts.strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:6]
raw_dir = f"{RAW_ROOT}/snapshot_id={snapshot_id}"
os.makedirs(raw_dir, exist_ok=True)

all_rows, log_rows = [], []
for city, country, lat, lon in CITIES:
    status, payload, err = fetch_forecast(lat, lon)
    n_rows = 0
    if payload is not None:
        # 1) keep the raw response exactly as received (replayable bronze)
        safe = city.lower().replace(" ", "_")
        with open(f"{raw_dir}/{safe}.json", "w") as f:
            json.dump(payload, f)
        # 2) flatten into bronze rows
        rows = flatten_response(payload, city, country, lat, lon, snapshot_id, snapshot_ts)
        all_rows.extend(rows)
        n_rows = len(rows)
    log_rows.append((snapshot_ts, snapshot_id, city, status, "ok" if payload is not None else "failed", err, n_rows))
    time.sleep(REQUEST_PAUSE_S)

ok = sum(1 for r in log_rows if r[4] == "ok")
print(f"snapshot {snapshot_id}: {ok}/{len(CITIES)} cities ok, {len(all_rows)} hourly rows")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Append to bronze Delta tables (Unity Catalog)

# COMMAND ----------

from pyspark.sql.types import (
    DoubleType, IntegerType, StringType, StructField, StructType, TimestampType,
)

forecast_schema = StructType([
    StructField("snapshot_ts", TimestampType(), False),
    StructField("snapshot_id", StringType(), False),
    StructField("city", StringType(), False),
    StructField("country", StringType(), True),
    StructField("latitude", DoubleType(), True),
    StructField("longitude", DoubleType(), True),
    StructField("timezone", StringType(), True),
    StructField("utc_offset_seconds", IntegerType(), True),
    StructField("time_local", StringType(), False),
    StructField("temperature_2m", DoubleType(), True),
    StructField("relative_humidity_2m", DoubleType(), True),
    StructField("precipitation", DoubleType(), True),
    StructField("precipitation_probability", DoubleType(), True),
    StructField("snowfall", DoubleType(), True),
    StructField("cloud_cover", DoubleType(), True),
    StructField("visibility", DoubleType(), True),
    StructField("wind_speed_10m", DoubleType(), True),
    StructField("wind_gusts_10m", DoubleType(), True),
    StructField("weather_code", IntegerType(), True),
])

log_schema = StructType([
    StructField("snapshot_ts", TimestampType(), False),
    StructField("snapshot_id", StringType(), False),
    StructField("city", StringType(), False),
    StructField("http_status", IntegerType(), True),
    StructField("status", StringType(), False),
    StructField("error", StringType(), True),
    StructField("rows_returned", IntegerType(), False),
])

FORECAST_TABLE = f"{CATALOG}.{BRONZE}.bronze_forecast_hourly"
LOG_TABLE = f"{CATALOG}.{BRONZE}.bronze_collection_log"

if all_rows:
    (spark.createDataFrame(all_rows, schema=forecast_schema)
        .write.mode("append").option("mergeSchema", "true").saveAsTable(FORECAST_TABLE))
(spark.createDataFrame(log_rows, schema=log_schema)
    .write.mode("append").option("mergeSchema", "true").saveAsTable(LOG_TABLE))

spark.sql(f"COMMENT ON TABLE {FORECAST_TABLE} IS 'Raw hourly Open-Meteo forecast snapshots for NYE (one set of rows per collector run). Bronze layer.'")
spark.sql(f"COMMENT ON TABLE {LOG_TABLE} IS 'One row per city per collector run: HTTP status and errors. Used for data-quality monitoring.'")
print("Appended to", FORECAST_TABLE)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. Quick checks (screenshot these for the README)

# COMMAND ----------

display(spark.sql(f"""
    SELECT snapshot_id, snapshot_ts, COUNT(DISTINCT city) AS cities, COUNT(*) AS hourly_rows
    FROM {FORECAST_TABLE}
    GROUP BY snapshot_id, snapshot_ts
    ORDER BY snapshot_ts DESC
"""))

# COMMAND ----------

# Local midnight (start of Jan 1) per city in the latest snapshot
display(spark.sql(f"""
    SELECT city, country, timezone, time_local,
           temperature_2m, precipitation, precipitation_probability, cloud_cover, visibility, wind_gusts_10m
    FROM {FORECAST_TABLE}
    WHERE snapshot_id = '{snapshot_id}' AND time_local = '2027-01-01T00:00'
    ORDER BY utc_offset_seconds DESC
"""))

# COMMAND ----------

# Failures in this run (should be empty)
display(spark.sql(f"SELECT * FROM {LOG_TABLE} WHERE snapshot_id = '{snapshot_id}' AND status <> 'ok'"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Next
# MAGIC 1. Schedule this notebook as a Workflows job, every 6 hours.
# MAGIC 2. After a few snapshots, try `DESCRIBE HISTORY` on the bronze table and compare how the same city's
# MAGIC    midnight forecast changed between snapshots (time travel / revision analysis).
# MAGIC 3. Next notebook: silver layer (one row per city and local hour with the latest snapshot, plus the
# MAGIC    revision history), with data-quality expectations.
