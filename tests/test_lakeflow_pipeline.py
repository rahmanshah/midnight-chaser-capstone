"""The Lakeflow silver pipeline must keep and reject the same rows as notebook 02.

Lakeflow itself only runs on Databricks, so `pyspark.pipelines` is replaced by a stand-in that records
the expectations; the dataset functions then run on local Spark.
"""
import sys
import types
from datetime import datetime, timezone
from pathlib import Path

import pytest

pytest.importorskip("pyspark")

from test_silver_gold import WINDOW, bronze_schema, ns, row, spark  # noqa: E402,F401

SOURCE = Path(__file__).resolve().parents[1] / "pipeline" / "lakeflow_silver.py"


def load(monkeypatch, spark_session, bronze):
    views, drop, fail = {}, {}, {}

    def register(name, **_):
        def wrap(fn):
            views[name] = fn
            return fn
        return wrap

    def expect_all_or_drop(rules):
        def wrap(fn):
            drop[fn.__name__] = rules
            return fn
        return wrap

    def expect_or_fail(name, rule):
        def wrap(fn):
            fail[fn.__name__] = rule
            return fn
        return wrap

    fake = types.ModuleType("pyspark.pipelines")
    fake.temporary_view = fake.materialized_view = register
    fake.expect_all_or_drop, fake.expect_or_fail = expect_all_or_drop, expect_or_fail
    monkeypatch.setitem(sys.modules, "pyspark.pipelines", fake)
    import pyspark
    monkeypatch.setattr(pyspark, "pipelines", fake, raising=False)

    tables = {}

    class Reader:
        def table(self, name):
            return bronze if name.endswith("bronze_forecast_hourly") else tables[name]

    scope = {"spark": types.SimpleNamespace(read=Reader())}
    exec(SOURCE.read_text(), scope)
    for name, fn in views.items():
        df = fn()
        for rule in drop.get(name, {}).values():
            df = df.filter(rule)
        tables[name] = df
    return tables, drop, fail


def test_same_rows_kept_and_rejected_as_notebook(monkeypatch, spark, ns):  # noqa: F811
    ts = datetime(2026, 12, 28, tzinfo=timezone.utc)
    good = [row("s1", ts, "Good", h) for h in WINDOW]
    bad = [
        row("s1", ts, "BadTime", "not a time"),
        row("s1", ts, "NoTemp", WINDOW[0], temp=None),
        row("s1", ts, "Hot", WINDOW[0], temp=99.0),
        row("s1", ts, "Rain", WINDOW[0], precip=-1.0),
        row("s1", ts, "Cloud", WINDOW[0], cloud=101.0),
        row("s1", ts, "Gust", WINDOW[0], gust=None),
    ]
    bronze = spark.createDataFrame(good + good[:1] + bad, schema=bronze_schema())
    tables, drop, fail = load(monkeypatch, spark, bronze)
    silver, quarantine = ns["validate_bronze"](bronze)

    def keys(df):
        return sorted((r.city, r.time_local) for r in df.collect())

    assert keys(tables["silver_forecast_hourly"]) == keys(silver)
    assert keys(tables["silver_forecast_quarantine"]) == keys(quarantine)
    assert len(drop["silver_forecast_hourly"]) >= 5
    complete = tables["midnight_window_completeness"]
    assert complete.filter(fail["midnight_window_completeness"]).count() == complete.count() == 1
    assert set(silver.columns) == set(tables["silver_forecast_hourly"].columns)
