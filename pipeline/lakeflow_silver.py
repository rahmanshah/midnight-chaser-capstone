"""Lakeflow declarative pipeline: a silver layer with expectations, built beside the existing job.

Source:  workspace.mc_bronze.bronze_forecast_hourly (read only)
Target:  set in the pipeline settings (catalog workspace, schema mc_dlt). Never mc_silver or mc_gold:
         the app and the Workflows job keep using notebook 02's tables.
This file is pipeline source code. Run it through a pipeline, not as a notebook.
"""
from pyspark import pipelines as dp
from pyspark.sql import functions as F

BRONZE_TABLE = "workspace.mc_bronze.bronze_forecast_hourly"
MIDNIGHT = "2027-01-01T00:00"
WINDOW_HOURS = ["2026-12-31T23:00", "2027-01-01T00:00", "2027-01-01T01:00"]

# The same rules as notebook 02. Each one is always true or false (never NULL): a missing value is
# caught by its "_present" rule only.
RULES = {
    "time_parseable": "time_local_ts IS NOT NULL",
    "temperature_present": "temperature_2m IS NOT NULL",
    "precipitation_present": "precipitation IS NOT NULL",
    "cloud_cover_present": "cloud_cover IS NOT NULL",
    "wind_gusts_present": "wind_gusts_10m IS NOT NULL",
    "temperature_in_range": "temperature_2m IS NULL OR temperature_2m BETWEEN -90 AND 60",
    "precipitation_not_negative": "precipitation IS NULL OR precipitation >= 0",
    "cloud_cover_in_range": "cloud_cover IS NULL OR cloud_cover BETWEEN 0 AND 100",
    "wind_gusts_in_range": "wind_gusts_10m IS NULL OR wind_gusts_10m BETWEEN 0 AND 400",
}


@dp.temporary_view(name="bronze_deduped")
def bronze_deduped():
    return (
        spark.read.table(BRONZE_TABLE)
        .dropDuplicates(["snapshot_id", "city", "time_local"])
        .withColumn("time_local_ts", F.expr("try_to_timestamp(time_local, \"yyyy-MM-dd'T'HH:mm\")"))
    )


@dp.materialized_view(
    name="silver_forecast_hourly",
    comment="Typed, de-duplicated hourly forecast rows that pass every expectation (Lakeflow version).",
)
@dp.expect_all_or_drop(RULES)
def silver_forecast_hourly():
    return (
        spark.read.table("bronze_deduped")
        .withColumn("time_utc", (F.col("time_local_ts").cast("long") - F.col("utc_offset_seconds")).cast("timestamp"))
        .withColumn("date_local", F.substring("time_local", 1, 10))
        .withColumn("hour_local", F.substring("time_local", 12, 2).cast("int"))
        .withColumn("is_midnight", F.col("time_local") == F.lit(MIDNIGHT))
    )


@dp.materialized_view(
    name="silver_forecast_quarantine",
    comment="Rows that failed at least one expectation, with the names of the failed rules.",
)
def silver_forecast_quarantine():
    failed = F.concat_ws("; ", *[F.when(~F.expr(rule), F.lit(name)) for name, rule in RULES.items()])
    return (
        spark.read.table("bronze_deduped")
        .withColumn("quality_problems", failed)
        .filter(F.col("quality_problems") != "")
        .drop("time_local_ts")
    )


@dp.materialized_view(
    name="midnight_window_completeness",
    comment="One row per snapshot and city. The update fails if any has other than 3 midnight-window hours.",
)
@dp.expect_or_fail("three_window_hours", "window_hours = 3")
def midnight_window_completeness():
    return (
        spark.read.table("silver_forecast_hourly")
        .filter(F.col("time_local").isin(WINDOW_HOURS))
        .groupBy("snapshot_id", "city")
        .agg(F.count(F.lit(1)).alias("window_hours"))
    )
