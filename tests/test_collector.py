"""Offline tests for the collector's parsing logic.

The notebook itself needs Spark and dbutils, so the test extracts only the helper cell
(the one that defines flatten_response) and runs it on a sample Open-Meteo payload.
"""
import ast
from datetime import datetime, timezone
from pathlib import Path

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks" / "01_collect_forecast_snapshots.py"


def load_helpers():
    src = NOTEBOOK.read_text()
    ast.parse(src)  # the whole notebook must be valid Python
    cell = next(c for c in src.split("# COMMAND ----------") if "def flatten_response" in c)
    ns = {
        "requests": None, "time": None, "HOURLY_VARS": [], "MAX_RETRIES": 1,
        "FORECAST_URL": "", "NYE_START": "", "NYE_END": "",
    }
    exec(cell, ns)
    return ns


PAYLOAD = {
    "timezone": "Pacific/Kiritimati",
    "utc_offset_seconds": 50400,
    "hourly": {
        "time": ["2026-12-31T23:00", "2027-01-01T00:00"],
        "temperature_2m": [27.1, 27.0],
        "relative_humidity_2m": [80, 81],
        "precipitation": [0.0, None],
        "precipitation_probability": [10, 20],
        "snowfall": [0.0, 0.0],
        "cloud_cover": [40, 55],
        "visibility": [24140.0, 24140.0],
        "wind_speed_10m": [18.2, 17.9],
        "wind_gusts_10m": [30.0, 29.5],
        "weather_code": [2.0, 3],
    },
}


def test_rows_have_one_tuple_per_hour_with_19_columns():
    ns = load_helpers()
    rows = ns["flatten_response"](PAYLOAD, "Kiritimati", "Kiribati", 1.87, -157.40, "sid", datetime.now(timezone.utc))
    assert len(rows) == 2
    assert all(len(r) == 19 for r in rows)
    assert rows[1][8] == "2027-01-01T00:00"          # local time string
    assert rows[0][9] == 27.1 and rows[0][17] == 30.0  # temperature, gusts
    assert rows[1][11] is None and rows[1][12] == 20   # null precipitation kept as None
    assert rows[0][-1] == 2 and isinstance(rows[0][-1], int)  # weather_code cast to int


def test_empty_or_partial_payloads_do_not_crash():
    ns = load_helpers()
    now = datetime.now(timezone.utc)
    assert ns["flatten_response"]({}, "X", "Y", 0, 0, "s", now) == []
    partial = {**PAYLOAD, "hourly": {k: v for k, v in PAYLOAD["hourly"].items() if k != "visibility"}}
    assert ns["flatten_response"](partial, "K", "C", 0, 0, "s", now)[0][15] is None
