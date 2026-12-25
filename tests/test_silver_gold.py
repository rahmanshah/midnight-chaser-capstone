"""Tests for the silver/gold transformations in notebooks/02_silver_gold_midnight_risk.py.

The notebook's config and logic cells use plain PySpark, so they run here on a local Spark session
with a few hand-made rows whose expected results are worked out by hand.
Skipped automatically if pyspark (and Java) are not available.
"""
import ast
from datetime import datetime, timezone
from pathlib import Path

import pytest

pytest.importorskip("pyspark")

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks" / "02_silver_gold_midnight_risk.py"
WINDOW = ["2026-12-31T23:00", "2027-01-01T00:00", "2027-01-01T01:00"]


@pytest.fixture(scope="module")
def spark():
    from pyspark.sql import SparkSession

    s = (
        SparkSession.builder.master("local[1]")
        .appName("mc-tests")
        .config("spark.sql.shuffle.partitions", "1")
        .config("spark.ui.enabled", "false")
        .config("spark.sql.session.timeZone", "UTC")
        .getOrCreate()
    )
    yield s
    s.stop()


@pytest.fixture(scope="module")
def ns(spark):
    src = NOTEBOOK.read_text()
    ast.parse(src)
    cells = src.split("# COMMAND ----------")
    wanted = [c for c in cells if "CATALOG = " in c or "def validate_bronze" in c]
    assert len(wanted) == 2
    scope = {"spark": spark}
    for cell in wanted:
        exec(cell, scope)
    return scope


def bronze_schema():
    from pyspark.sql.types import (DoubleType, IntegerType, StringType, StructField, StructType, TimestampType)

    return StructType([
        StructField("snapshot_ts", TimestampType(), False), StructField("snapshot_id", StringType(), False),
        StructField("city", StringType(), False), StructField("country", StringType(), True),
        StructField("latitude", DoubleType(), True), StructField("longitude", DoubleType(), True),
        StructField("timezone", StringType(), True), StructField("utc_offset_seconds", IntegerType(), True),
        StructField("time_local", StringType(), False), StructField("temperature_2m", DoubleType(), True),
        StructField("relative_humidity_2m", DoubleType(), True), StructField("precipitation", DoubleType(), True),
        StructField("precipitation_probability", DoubleType(), True), StructField("snowfall", DoubleType(), True),
        StructField("cloud_cover", DoubleType(), True), StructField("visibility", DoubleType(), True),
        StructField("wind_speed_10m", DoubleType(), True), StructField("wind_gusts_10m", DoubleType(), True),
        StructField("weather_code", IntegerType(), True),
    ])


def row(snap, snap_ts, city, hour, temp=10.0, precip=0.0, prob=0.0, cloud=0.0, vis=24140.0, gust=0.0, offset=0):
    return (
        snap_ts, snap, city, "Testland", 1.0, 2.0, "UTC", offset, hour, temp, 50.0, precip, prob, 0.0,
        cloud, vis, 5.0, gust, 0,
    )


T1 = datetime(2026, 12, 25, 8, 0, tzinfo=timezone.utc)
T2 = datetime(2026, 12, 25, 14, 0, tzinfo=timezone.utc)


def calm(snap, ts, city="Calm"):
    return [row(snap, ts, city, h) for h in WINDOW]


def storm(snap, ts, city="Storm"):
    return [row(snap, ts, city, h, temp=-20.0, precip=4.0, prob=100.0, cloud=100.0, vis=500.0, gust=90.0) for h in WINDOW]


def make_bronze(spark, rows):
    return spark.createDataFrame(rows, bronze_schema())


def test_perfect_weather_scores_zero_and_go(spark, ns):
    silver, quarantine = ns["validate_bronze"](make_bronze(spark, calm("s1", T1)))
    assert quarantine.count() == 0
    gold = ns["build_gold_risk"](silver).collect()
    assert len(gold) == 1
    r = gold[0]
    assert r.risk_score == 0.0 and r.risk_band == "GO" and r.main_driver == "none"
    assert r.hours_in_window == 3 and r.midnight_hour_score == 0.0


def test_worst_weather_scores_near_100_and_no_go(spark, ns):
    silver, _ = ns["validate_bronze"](make_bronze(spark, storm("s1", T1)))
    r = ns["build_gold_risk"](silver).collect()[0]
    # rain 1.0*.35 + wind 1.0*.25 + cloud 1.0*.15 + visibility .95*.15 + cold 1.0*.10 = 0.9925
    assert r.risk_score == 99.3
    assert r.risk_band == "NO_GO"
    assert r.main_driver == "rain"
    assert r.midnight_precipitation_mm == 4.0 and r.midnight_wind_gusts_kmh == 90.0


def test_middle_band_is_backup(spark, ns):
    # 1 mm/h of rain -> rain risk 0.5 -> 17.5 points; add 60 km/h gusts -> 25 points: total 42.5 -> BACKUP
    rows = [row("s1", T1, "Mid", h, precip=1.0, gust=60.0) for h in WINDOW]
    silver, _ = ns["validate_bronze"](make_bronze(spark, rows))
    r = ns["build_gold_risk"](silver).collect()[0]
    assert r.risk_score == 42.5 and r.risk_band == "BACKUP"


def test_driver_is_none_when_nothing_matters(spark, ns):
    # gusts of 6 km/h add 0.1 * 0.25 = 2.5 points, below the 5-point threshold, so no driver is named
    rows = [row("s1", T1, "Breezy", h, gust=6.0) for h in WINDOW]
    silver, _ = ns["validate_bronze"](make_bronze(spark, rows))
    r = ns["build_gold_risk"](silver).collect()[0]
    assert r.risk_score == 2.5 and r.risk_band == "GO" and r.main_driver == "none"
    # 15 km/h adds 6.25 points: now wind is named
    rows = [row("s1", T1, "Windier", h, gust=15.0) for h in WINDOW]
    silver, _ = ns["validate_bronze"](make_bronze(spark, rows))
    assert ns["build_gold_risk"](silver).collect()[0].main_driver == "wind"


def test_thresholds_split_the_bands(spark, ns):
    def band(precip, gust):
        rows = [row("s1", T1, "X", h, precip=precip, gust=gust) for h in WINDOW]
        silver, _ = ns["validate_bronze"](make_bronze(spark, rows))
        return ns["build_gold_risk"](silver).collect()[0].risk_band

    assert band(0.0, 54.0) == "GO"        # 22.5 points
    assert band(0.0, 66.0) == "BACKUP"    # gusts above 60 are capped at 25 points, and 25 is the first BACKUP score
    assert band(1.0, 60.0) == "BACKUP"    # 42.5
    assert band(2.0, 60.0) == "NO_GO"     # 60


def test_midnight_hour_counts_most(spark, ns):
    # Rain only at 23:00: that hour weighs 0.2, so 100 * (0.5*0.35) * 0.2 = 3.5
    rows = [
        row("s1", T1, "Early", "2026-12-31T23:00", precip=1.0),
        row("s1", T1, "Early", "2027-01-01T00:00"),
        row("s1", T1, "Early", "2027-01-01T01:00"),
        row("s1", T1, "Late", "2026-12-31T23:00"),
        row("s1", T1, "Late", "2027-01-01T00:00", precip=1.0),
        row("s1", T1, "Late", "2027-01-01T01:00"),
    ]
    silver, _ = ns["validate_bronze"](make_bronze(spark, rows))
    scores = {r.city: r.risk_score for r in ns["build_gold_risk"](silver).collect()}
    assert scores["Early"] == 3.5
    assert scores["Late"] == 10.5  # 0.6 weight


def test_bad_rows_go_to_quarantine_and_duplicates_are_dropped(spark, ns):
    good = calm("s1", T1)
    dup = [good[0]]
    bad_null = row("s1", T1, "Bad", "2027-01-01T00:00", temp=None)
    bad_range = row("s1", T1, "Bad2", "2027-01-01T00:00", cloud=140.0)
    bad_time = row("s1", T1, "Bad3", "not-a-time")
    silver, quarantine = ns["validate_bronze"](make_bronze(spark, good + dup + [bad_null, bad_range, bad_time]))
    assert silver.count() == 3  # duplicate dropped, bad rows excluded
    reasons = {r.city: r.quality_problems for r in quarantine.collect()}
    assert reasons["Bad"] == "temperature_2m is null"
    assert reasons["Bad2"] == "cloud_cover out of range"
    assert "time_local not parseable" in reasons["Bad3"]


def test_unknown_visibility_is_not_penalised(spark, ns):
    rows = [row("s1", T1, "NoVis", h, vis=None) for h in WINDOW]
    silver, quarantine = ns["validate_bronze"](make_bronze(spark, rows))
    assert quarantine.count() == 0
    assert ns["build_gold_risk"](silver).collect()[0].risk_score == 0.0


def test_time_utc_uses_the_utc_offset(spark, ns):
    # Local midnight in a UTC+14 city is 10:00 UTC on Dec 31
    rows = [row("s1", T1, "Kiri", h, offset=50400) for h in WINDOW]
    silver, _ = ns["validate_bronze"](make_bronze(spark, rows))
    # collect() would convert timestamps to the machine's local zone, so compare formatted UTC strings
    r = silver.filter("is_midnight").selectExpr(
        "date_format(time_utc, 'yyyy-MM-dd HH:mm') AS utc", "date_local", "hour_local"
    ).collect()[0]
    assert r.utc == "2026-12-31 10:00"
    assert r.date_local == "2027-01-01" and r.hour_local == 0


def test_forecast_change_between_snapshots(spark, ns):
    # Storm city clears up between snapshots; Calm city gets worse.
    clearing = [row("s2", T2, "Mover", h, precip=0.0) for h in WINDOW]
    worsening_first = [row("s1", T1, "Mover", h, precip=4.0, gust=90.0, cloud=100.0) for h in WINDOW]
    rows = worsening_first + clearing + calm("s1", T1) + calm("s2", T2)
    silver, _ = ns["validate_bronze"](make_bronze(spark, rows))
    risk = ns["build_gold_risk"](silver)

    mover = {r.snapshot_id: r for r in risk.filter("city = 'Mover'").collect()}
    assert mover["s1"].delta_vs_previous is None
    assert mover["s2"].delta_vs_previous == round(mover["s2"].risk_score - mover["s1"].risk_score, 1)
    assert mover["s2"].delta_vs_previous < 0

    change = {r.city: r for r in ns["build_gold_change"](risk).collect()}
    m = change["Mover"]
    assert m.n_snapshots == 2
    assert m.first_score == mover["s1"].risk_score and m.latest_score == mover["s2"].risk_score
    assert m.score_change < 0 and m.score_swing == abs(m.score_change)
    assert m.first_band != m.latest_band and m.band_changed is True
    assert change["Calm"].band_changed is False and change["Calm"].score_swing == 0.0
    assert change["Calm"].rank_best_first in (1, 2) and change["Mover"].rank_best_first in (1, 2)


def test_sync_notebook_columns_exist_in_gold_output(spark, ns):
    """Notebook 04 copies named columns from the gold tables: they must all exist there."""
    src = (NOTEBOOK.parent / "04_sync_gold_to_lakebase.py").read_text()
    sync = {}
    exec(next(c for c in src.split("# COMMAND ----------") if "LATEST_COLUMNS = " in c), sync)
    silver, _ = ns["validate_bronze"](make_bronze(spark, calm("s1", T1) + calm("s2", T2)))
    risk = ns["build_gold_risk"](silver)
    change = ns["build_gold_change"](risk)
    assert set(sync["LATEST_COLUMNS"]) <= set(risk.columns), set(sync["LATEST_COLUMNS"]) - set(risk.columns)
    assert set(sync["CHANGE_COLUMNS"]) <= set(change.columns), set(sync["CHANGE_COLUMNS"]) - set(change.columns)
