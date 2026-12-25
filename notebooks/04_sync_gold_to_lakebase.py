# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "2"
# dependencies = [
#   "pg8000",
# ]
# ///
# MAGIC %md
# MAGIC # Midnight Chaser: sync gold tables to Lakebase (the app's serving layer)
# MAGIC
# MAGIC The Delta gold tables stay the source of truth. This notebook copies the two tables the app and the agent read into
# MAGIC Lakebase Postgres, so the app answers in milliseconds without starting a SQL warehouse:
# MAGIC
# MAGIC | From (Delta, Unity Catalog) | To (Lakebase Postgres) |
# MAGIC |---|---|
# MAGIC | `workspace.mc_gold.gold_midnight_latest` | `city_midnight_latest` (one row per city, latest snapshot) |
# MAGIC | `workspace.mc_gold.gold_forecast_change` | `city_forecast_change` (first vs latest snapshot) |
# MAGIC
# MAGIC Each table is replaced inside one transaction, so a reader never sees a half-copied table. If the gold table is empty the
# MAGIC sync stops instead of wiping the serving data.
# MAGIC
# MAGIC **Before running:** notebooks 01 and 02 have run, and the secret `midnight-chaser/lakebase-url` exists (`db/secret.py`).
# MAGIC In the job, run this as the last task, after `02_silver_gold_midnight_risk`.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Config and helpers

# COMMAND ----------

import os
import ssl
from datetime import datetime, timezone
from urllib.parse import unquote, urlparse

CATALOG, GOLD = "workspace", "mc_gold"
GOLD_LATEST_VIEW = f"{CATALOG}.{GOLD}.gold_midnight_latest"
GOLD_CHANGE_TABLE = f"{CATALOG}.{GOLD}.gold_forecast_change"
SECRET_SCOPE, SECRET_KEY = "midnight-chaser", "lakebase-url"

# (name of the Lakebase table, name of the Delta source, columns copied in this order)
LATEST_COLUMNS = [
    "city", "country", "latitude", "longitude", "timezone", "snapshot_id", "snapshot_ts", "risk_score", "risk_band",
    "main_driver", "delta_vs_previous", "midnight_temperature_c", "midnight_precipitation_mm", "midnight_cloud_cover_pct",
    "midnight_wind_gusts_kmh", "midnight_visibility_m", "midnight_weather_code",
]
CHANGE_COLUMNS = [
    "city", "country", "latitude", "longitude", "timezone", "n_snapshots", "first_snapshot_ts", "latest_snapshot_ts",
    "first_score", "latest_score", "min_score", "max_score", "first_band", "latest_band", "latest_driver",
    "score_change", "score_swing", "band_changed", "rank_best_first",
]
TARGETS = [
    ("city_midnight_latest", GOLD_LATEST_VIEW, LATEST_COLUMNS),
    ("city_forecast_change", GOLD_CHANGE_TABLE, CHANGE_COLUMNS),
]


def split_sql(script):
    """Split a plain SQL script (no function bodies) into statements, dropping -- comments."""
    lines = [ln for ln in script.splitlines() if not ln.strip().startswith("--")]
    return [part.strip() for part in "\n".join(lines).split(";") if part.strip()]


def connection_kwargs(conn_str):
    p = urlparse(conn_str)
    if p.scheme not in ("postgresql", "postgres") or not p.hostname:
        raise ValueError("Lakebase URL must look like postgresql://user:password@host:5432/dbname")
    return dict(user=unquote(p.username or ""), password=unquote(p.password or ""), host=p.hostname, port=p.port or 5432,
                database=p.path.lstrip("/"))


def to_pg_value(value):
    """Spark gives timezone-naive datetimes (the session is UTC); Postgres TIMESTAMPTZ needs an explicit zone."""
    if isinstance(value, datetime) and value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value


def to_rows(records, columns):
    """records: list of dicts (Spark Row.asDict()). Returns tuples in column order; a missing column is an error."""
    missing = [c for c in columns if records and c not in records[0]]
    if missing:
        raise ValueError(f"gold table is missing columns: {missing}")
    return [tuple(to_pg_value(rec[c]) for c in columns) for rec in records]


def insert_sql(table, columns):
    return f"INSERT INTO {table} ({', '.join(columns)}) VALUES ({', '.join(['%s'] * len(columns))})"


def replace_table(conn, table, columns, rows):
    """Replace the whole table in ONE transaction. Refuses to wipe the table when there is nothing to put in it."""
    if not rows:
        raise RuntimeError(f"No rows to load into {table}: leaving the existing data in place. Run notebooks 01 and 02 first.")
    cur = conn.cursor()
    try:
        cur.execute(f"DELETE FROM {table}")
        cur.executemany(insert_sql(table, columns), rows)
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        cur.close()
    return len(rows)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Create the serving tables (if they do not exist)

# COMMAND ----------

SERVING_SCHEMA_SQL = r"""-- ============================================================================
-- Midnight Chaser: Lakebase serving tables (copies of the Delta gold tables).
-- Applied by notebooks/04_sync_gold_to_lakebase.py. Idempotent.
-- The app and the agent read these; they never read Delta directly.
-- Keep identical to SERVING_SCHEMA_SQL inside the notebook (a test checks this).
-- Rows are replaced on every sync, so nothing here is a source of truth: Delta is.
-- ============================================================================

-- latest snapshot, one row per city (from workspace.mc_gold.gold_midnight_latest)
CREATE TABLE IF NOT EXISTS city_midnight_latest (
    city                       TEXT PRIMARY KEY,
    country                    TEXT,
    latitude                   DOUBLE PRECISION,
    longitude                  DOUBLE PRECISION,
    timezone                   TEXT,
    snapshot_id                TEXT NOT NULL,
    snapshot_ts                TIMESTAMPTZ NOT NULL,
    risk_score                 DOUBLE PRECISION NOT NULL,
    risk_band                  TEXT NOT NULL CHECK (risk_band IN ('GO','BACKUP','NO_GO')),
    main_driver                TEXT,
    delta_vs_previous          DOUBLE PRECISION,
    midnight_temperature_c     DOUBLE PRECISION,
    midnight_precipitation_mm  DOUBLE PRECISION,
    midnight_cloud_cover_pct   DOUBLE PRECISION,
    midnight_wind_gusts_kmh    DOUBLE PRECISION,
    midnight_visibility_m      DOUBLE PRECISION,
    midnight_weather_code      INTEGER,
    synced_at                  TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS idx_city_midnight_latest_score ON city_midnight_latest(risk_score);

-- how the forecast moved between the first and the latest snapshot (from workspace.mc_gold.gold_forecast_change)
CREATE TABLE IF NOT EXISTS city_forecast_change (
    city                    TEXT PRIMARY KEY,
    country                 TEXT,
    latitude                DOUBLE PRECISION,
    longitude               DOUBLE PRECISION,
    timezone                TEXT,
    n_snapshots             INTEGER NOT NULL,
    first_snapshot_ts       TIMESTAMPTZ,
    latest_snapshot_ts      TIMESTAMPTZ,
    first_score             DOUBLE PRECISION,
    latest_score            DOUBLE PRECISION,
    min_score               DOUBLE PRECISION,
    max_score               DOUBLE PRECISION,
    first_band              TEXT,
    latest_band             TEXT,
    latest_driver           TEXT,
    score_change            DOUBLE PRECISION,
    score_swing             DOUBLE PRECISION,
    band_changed            BOOLEAN,
    rank_best_first         INTEGER,
    synced_at               TIMESTAMPTZ NOT NULL DEFAULT now()
);
"""

# COMMAND ----------

import pg8000.dbapi as pg8000


def get_lakebase_connection():
    conn_str = os.environ.get("LAKEBASE_URL") or dbutils.secrets.get(scope=SECRET_SCOPE, key=SECRET_KEY)
    return pg8000.connect(ssl_context=ssl.create_default_context(), **connection_kwargs(conn_str))


conn = get_lakebase_connection()
try:
    cur = conn.cursor()
    for statement in split_sql(SERVING_SCHEMA_SQL):
        cur.execute(statement)
    conn.commit()
    cur.close()
    print("Serving tables are ready.")
finally:
    conn.close()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Read the gold tables and copy them

# COMMAND ----------

try:
    spark.conf.set("spark.sql.session.timeZone", "UTC")  # timestamps come back as UTC wall-clock times
except Exception:
    pass

loaded = {}
conn = get_lakebase_connection()
try:
    for table, source, columns in TARGETS:
        records = [r.asDict() for r in spark.table(source).select(*columns).collect()]
        loaded[table] = replace_table(conn, table, columns, to_rows(records, columns))
        print(f"{source}  ->  {table}: {loaded[table]} rows")
finally:
    conn.close()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Check that Lakebase matches Delta

# COMMAND ----------

delta_counts = {table: spark.table(source).count() for table, source, _ in TARGETS}
conn = get_lakebase_connection()
try:
    cur = conn.cursor()
    for table, _, _ in TARGETS:
        cur.execute(f"SELECT count(*) FROM {table}")
        n = cur.fetchone()[0]
        status = "OK" if n == delta_counts[table] else "MISMATCH"
        print(f"{status}  {table}: Lakebase {n} rows, Delta {delta_counts[table]} rows")
        assert n == delta_counts[table], f"{table}: Lakebase has {n} rows but Delta has {delta_counts[table]}"
    cur.execute("SELECT max(snapshot_ts), count(DISTINCT snapshot_id) FROM city_midnight_latest")
    ts, n_snapshots = cur.fetchone()
    print(f"\nLatest snapshot in Lakebase: {ts} ({n_snapshots} snapshot id)")
    assert n_snapshots == 1, "city_midnight_latest should hold exactly one snapshot"
    for label, order in (("lowest risk", "ASC"), ("highest risk", "DESC")):
        cur.execute(f"SELECT city, risk_score, risk_band, main_driver FROM city_midnight_latest ORDER BY risk_score {order}, city LIMIT 5")
        print(f"\n5 cities with the {label}:")
        for row in cur.fetchall():
            print("  ", row)
    cur.close()
finally:
    conn.close()
