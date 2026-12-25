"""Tests for notebooks/04_sync_gold_to_lakebase.py and db/serving_schema.sql.
The helper cell has no Databricks dependencies, so it runs here; the copy itself runs against a real Postgres
when TEST_PG_URL is set (see conftest.py)."""
import ast
from datetime import datetime, timezone
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "04_sync_gold_to_lakebase.py"
SERVING = ROOT / "db" / "serving_schema.sql"


@pytest.fixture(scope="module")
def ns():
    src = NOTEBOOK.read_text()
    ast.parse(src)
    cells = src.split("# COMMAND ----------")
    scope = {}
    exec(next(c for c in cells if "def replace_table" in c), scope)
    exec(next(c for c in cells if "SERVING_SCHEMA_SQL = " in c), scope)
    return scope


def test_embedded_schema_equals_the_sql_file(ns):
    assert ns["SERVING_SCHEMA_SQL"] == SERVING.read_text()


def test_schema_parses_as_postgres_and_has_two_tables(ns):
    pglast = pytest.importorskip("pglast")
    statements = ns["split_sql"](ns["SERVING_SCHEMA_SQL"])
    for s in statements:
        pglast.parse_sql(s)
    assert sum(s.startswith("CREATE TABLE") for s in statements) == 2
    assert all("IF NOT EXISTS" in s for s in statements)  # safe to re-run


def test_connection_kwargs_matches_the_shared_helper(ns):
    from agent.db import connection_kwargs
    url = "postgresql://midnight_app:p%40ss%2Fword@ep-x.database.eu-west-1.cloud.databricks.com:5432/databricks_postgres"
    assert ns["connection_kwargs"](url) == connection_kwargs(url)
    assert ns["connection_kwargs"](url)["password"] == "p@ss/word"
    with pytest.raises(ValueError):
        ns["connection_kwargs"]("mysql://x@y/z")


def test_naive_spark_timestamps_become_utc(ns):
    naive = datetime(2026, 12, 25, 12, 0)
    assert ns["to_pg_value"](naive) == datetime(2026, 12, 25, 12, 0, tzinfo=timezone.utc)
    aware = datetime(2026, 12, 25, 12, 0, tzinfo=timezone.utc)
    assert ns["to_pg_value"](aware) is aware and ns["to_pg_value"]("text") == "text" and ns["to_pg_value"](None) is None


def test_to_rows_orders_columns_and_reports_missing(ns):
    rows = ns["to_rows"]([{"b": 2, "a": 1, "extra": 9}], ["a", "b"])
    assert rows == [(1, 2)]
    with pytest.raises(ValueError, match="missing columns"):
        ns["to_rows"]([{"a": 1}], ["a", "b"])
    assert ns["to_rows"]([], ["a"]) == []


def test_every_copied_column_exists_in_the_serving_table(ns, pg_connect):
    conn = pg_connect()
    try:
        cur = conn.cursor()
        for table, _, columns in ns["TARGETS"]:
            cur.execute("SELECT column_name FROM information_schema.columns WHERE table_name = %s", (table,))
            have = {r[0] for r in cur.fetchall()}
            assert set(columns) <= have, (table, set(columns) - have)
            assert have - set(columns) == {"synced_at"}  # nothing else is left unfilled
    finally:
        conn.close()


def latest_record(city, score=10.0, band="GO"):
    rec = {c: None for c in ["city", "country", "latitude", "longitude", "timezone", "snapshot_id", "snapshot_ts", "risk_score",
                             "risk_band", "main_driver", "delta_vs_previous", "midnight_temperature_c", "midnight_precipitation_mm",
                             "midnight_cloud_cover_pct", "midnight_wind_gusts_kmh", "midnight_visibility_m", "midnight_weather_code"]}
    rec.update(city=city, country="Testland", snapshot_id="s1", snapshot_ts=datetime(2026, 12, 25, 12, 0), risk_score=score,
               risk_band=band, midnight_weather_code=3)
    return rec


def cities_in(pg_connect):
    conn = pg_connect()
    try:
        cur = conn.cursor()
        cur.execute("SELECT city, risk_score, snapshot_ts FROM city_midnight_latest ORDER BY city")
        return [list(r) for r in cur.fetchall()]
    finally:
        conn.close()


def test_replace_table_replaces_not_appends(ns, pg_connect):
    cols = ns["LATEST_COLUMNS"]
    conn = pg_connect()
    try:
        assert ns["replace_table"](conn, "city_midnight_latest", cols, ns["to_rows"]([latest_record("Aville"), latest_record("Bville")], cols)) == 2
        assert ns["replace_table"](conn, "city_midnight_latest", cols, ns["to_rows"]([latest_record("Bville", 20.0, "GO"), latest_record("Cville")], cols)) == 2
    finally:
        conn.close()
    rows = cities_in(pg_connect)
    assert [r[0] for r in rows] == ["Bville", "Cville"] and rows[0][1] == 20.0
    assert rows[0][2] == datetime(2026, 12, 25, 12, 0, tzinfo=timezone.utc)


def test_empty_source_never_wipes_the_serving_table(ns, pg_connect):
    cols = ns["LATEST_COLUMNS"]
    conn = pg_connect()
    try:
        ns["replace_table"](conn, "city_midnight_latest", cols, ns["to_rows"]([latest_record("Aville")], cols))
        with pytest.raises(RuntimeError, match="leaving the existing data in place"):
            ns["replace_table"](conn, "city_midnight_latest", cols, [])
    finally:
        conn.close()
    assert [r[0] for r in cities_in(pg_connect)] == ["Aville"]


def test_a_failure_halfway_rolls_back_to_the_old_data(ns, pg_connect):
    cols = ns["LATEST_COLUMNS"]
    conn = pg_connect()
    try:
        ns["replace_table"](conn, "city_midnight_latest", cols, ns["to_rows"]([latest_record("Aville")], cols))
        bad = latest_record("Bville", band="MAYBE")  # violates the risk_band CHECK on the second row
        with pytest.raises(Exception):
            ns["replace_table"](conn, "city_midnight_latest", cols, ns["to_rows"]([latest_record("Cville"), bad], cols))
    finally:
        conn.close()
    assert [r[0] for r in cities_in(pg_connect)] == ["Aville"]
