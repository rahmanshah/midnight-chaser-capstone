# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # Midnight Chaser: silver and gold
# MAGIC
# MAGIC Reads every forecast snapshot from bronze and builds:
# MAGIC
# MAGIC | Layer | Table | What it holds |
# MAGIC |---|---|---|
# MAGIC | silver | `silver_forecast_hourly` | Typed, de-duplicated, quality-checked hourly rows (all snapshots kept) |
# MAGIC | silver | `silver_forecast_quarantine` | Rows that failed a quality rule, with the reason |
# MAGIC | gold | `gold_midnight_risk` | One row per city per snapshot: midnight risk score, band (GO / BACKUP / NO_GO), main driver ("none" when nothing adds 5+ points), change vs previous snapshot |
# MAGIC | gold | `gold_forecast_change` | One row per city: how the midnight forecast moved between the first and latest snapshot |
# MAGIC | gold | `gold_midnight_latest` (view) | The latest snapshot only, for the app |
# MAGIC
# MAGIC **The risk score is a transparent, illustrative heuristic, not a calibrated model.** Weights and thresholds live in the config cell so anyone can change them.
# MAGIC Safe to re-run: silver and gold are rebuilt from bronze each time (every rebuild is also a Delta version you can time travel to).
# MAGIC
# MAGIC Capstone mapping: medallion architecture, data-quality rules with quarantine, Unity Catalog tables with comments, Delta time travel.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Config

# COMMAND ----------

CATALOG = "workspace"
BRONZE, SILVER, GOLD = "mc_bronze", "mc_silver", "mc_gold"

BRONZE_TABLE = f"{CATALOG}.{BRONZE}.bronze_forecast_hourly"
SILVER_TABLE = f"{CATALOG}.{SILVER}.silver_forecast_hourly"
QUARANTINE_TABLE = f"{CATALOG}.{SILVER}.silver_forecast_quarantine"
GOLD_RISK_TABLE = f"{CATALOG}.{GOLD}.gold_midnight_risk"
GOLD_CHANGE_TABLE = f"{CATALOG}.{GOLD}.gold_forecast_change"
GOLD_LATEST_VIEW = f"{CATALOG}.{GOLD}.gold_midnight_latest"

# Local wall-clock time at each city. Midnight counts most; the hours either side count less.
MIDNIGHT = "2027-01-01T00:00"
HOUR_WEIGHTS = {"2026-12-31T23:00": 0.2, "2027-01-01T00:00": 0.6, "2027-01-01T01:00": 0.2}

# Risk model (illustrative). Each component is scaled 0 (fine) to 1 (worst), then weighted.
WEIGHTS = {"rain": 0.35, "wind": 0.25, "cloud": 0.15, "visibility": 0.15, "cold": 0.10}
RAIN_MM_FOR_MAX = 2.0        # 2 mm/h of precipitation = worst rain score
RAIN_PROB_CAP = 0.7          # a 100% chance of rain counts as 0.7 even if the model says 0 mm
GUST_KMH_FOR_MAX = 60.0      # 60 km/h gusts = fireworks and outdoor stages off
VIS_OK_M = 10000.0           # visibility at or above 10 km is fine; below that is haze or fog
COLD_C_FOR_MAX = 20.0        # -20 C = worst cold score
GO_BELOW = 25.0              # score < 25 -> GO
NO_GO_FROM = 45.0            # score >= 45 -> NO_GO, in between -> BACKUP (activate the backup plan)
# Thresholds were set after looking at the first snapshots: forecasts days ahead are smoothed, so scores
# ranged 4-55 and a cut-off of 60 never fired. Revisit once the forecasts sharpen close to Dec 31.
DRIVER_MIN = 0.05            # a component must add at least 5 points to be named as the main driver

# Rows are compared in UTC so timestamps behave the same on every cluster.
try:
    spark.conf.set("spark.sql.session.timeZone", "UTC")
except Exception as e:  # some serverless settings are locked; UTC is already the default there
    print("Could not set session time zone (continuing):", str(e)[:120])

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Transformation logic
# MAGIC Plain PySpark functions. They have no Databricks-only dependencies, so the repo's tests run them on a local Spark session.

# COMMAND ----------

from pyspark.sql import Window
from pyspark.sql import functions as F

CORE_FIELDS = ["temperature_2m", "precipitation", "cloud_cover", "wind_gusts_10m"]
COMPONENTS = ["rain", "wind", "cloud", "visibility", "cold"]


def validate_bronze(bronze_df):
    """Split bronze into (silver_df, quarantine_df). Duplicate (snapshot, city, hour) rows are dropped first."""
    df = (
        bronze_df.dropDuplicates(["snapshot_id", "city", "time_local"])
        .withColumn("time_local_ts", F.to_timestamp("time_local", "yyyy-MM-dd'T'HH:mm"))
    )
    # concat_ws skips NULLs, so a row with no problems ends up with an empty string.
    problems = F.concat_ws(
        "; ",
        F.when(F.col("time_local_ts").isNull(), F.lit("time_local not parseable")),
        *[F.when(F.col(c).isNull(), F.lit(f"{c} is null")) for c in CORE_FIELDS],
        F.when(~F.col("temperature_2m").between(-90, 60), F.lit("temperature_2m out of range")),
        F.when(F.col("precipitation") < 0, F.lit("precipitation negative")),
        F.when(~F.col("cloud_cover").between(0, 100), F.lit("cloud_cover out of range")),
        F.when((F.col("wind_gusts_10m") < 0) | (F.col("wind_gusts_10m") > 400), F.lit("wind_gusts_10m out of range")),
    )
    df = df.withColumn("quality_problems", problems)

    silver = (
        df.filter(F.col("quality_problems") == "")
        .drop("quality_problems")
        .withColumn("time_utc", (F.col("time_local_ts").cast("long") - F.col("utc_offset_seconds")).cast("timestamp"))
        .withColumn("date_local", F.substring("time_local", 1, 10))
        .withColumn("hour_local", F.substring("time_local", 12, 2).cast("int"))
        .withColumn("is_midnight", F.col("time_local") == F.lit(MIDNIGHT))
    )
    quarantine = (
        df.filter(F.col("quality_problems") != "")
        .select(*bronze_df.columns, "quality_problems")
        .withColumn("quarantined_at", F.current_timestamp())
    )
    return silver, quarantine


def add_hourly_risk(df):
    """Add the five 0..1 risk components, their weighted versions, hourly_score (0..100) and main_driver."""
    one, zero = F.lit(1.0), F.lit(0.0)
    df = (
        df.withColumn(
            "rain_risk",
            F.greatest(
                F.least(F.col("precipitation") / F.lit(RAIN_MM_FOR_MAX), one),
                F.coalesce(F.col("precipitation_probability"), zero) / F.lit(100.0) * F.lit(RAIN_PROB_CAP),
            ),
        )
        .withColumn("wind_risk", F.least(F.col("wind_gusts_10m") / F.lit(GUST_KMH_FOR_MAX), one))
        .withColumn("cloud_risk", F.col("cloud_cover") / F.lit(100.0))
        # unknown visibility is treated as fine (no penalty)
        .withColumn(
            "visibility_risk",
            F.least(
                F.greatest((F.lit(VIS_OK_M) - F.coalesce(F.col("visibility"), F.lit(VIS_OK_M))) / F.lit(VIS_OK_M), zero),
                one,
            ),
        )
        .withColumn("cold_risk", F.least(F.greatest(-F.col("temperature_2m") / F.lit(COLD_C_FOR_MAX), zero), one))
    )
    for name in COMPONENTS:
        df = df.withColumn(f"w_{name}", F.col(f"{name}_risk") * F.lit(WEIGHTS[name]))
    df = df.withColumn("hourly_score", F.round(F.lit(100.0) * sum(F.col(f"w_{n}") for n in COMPONENTS), 2))

    biggest = F.greatest(*[F.col(f"w_{n}") for n in COMPONENTS])
    driver = F.when(biggest < F.lit(DRIVER_MIN), F.lit("none"))
    for name in COMPONENTS:
        driver = driver.when(F.col(f"w_{name}") == biggest, F.lit(name))
    return df.withColumn("main_driver", driver)


def band_for(score_col):
    return (
        F.when(score_col < F.lit(GO_BELOW), F.lit("GO"))
        .when(score_col >= F.lit(NO_GO_FROM), F.lit("NO_GO"))
        .otherwise(F.lit("BACKUP"))
    )


def build_gold_risk(silver_df):
    """One row per (snapshot, city): weighted midnight-window risk score, band, driver, and change vs previous snapshot."""
    weight = F.lit(0.0)
    for hour, w in HOUR_WEIGHTS.items():
        weight = F.when(F.col("time_local") == F.lit(hour), F.lit(w)).otherwise(weight)

    hourly = add_hourly_risk(silver_df.filter(F.col("time_local").isin(list(HOUR_WEIGHTS)))).withColumn("hour_weight", weight)

    def at_midnight(col):
        return F.max(F.when(F.col("is_midnight"), F.col(col)))

    keys = ["snapshot_ts", "snapshot_id", "city", "country", "latitude", "longitude", "timezone"]
    g = hourly.groupBy(*keys).agg(
        (F.sum(F.col("hourly_score") * F.col("hour_weight")) / F.sum("hour_weight")).alias("risk_raw"),
        F.count(F.lit(1)).alias("hours_in_window"),
        at_midnight("hourly_score").alias("midnight_hour_score"),
        at_midnight("main_driver").alias("main_driver"),
        at_midnight("temperature_2m").alias("midnight_temperature_c"),
        at_midnight("precipitation").alias("midnight_precipitation_mm"),
        at_midnight("cloud_cover").alias("midnight_cloud_cover_pct"),
        at_midnight("wind_gusts_10m").alias("midnight_wind_gusts_kmh"),
        at_midnight("visibility").alias("midnight_visibility_m"),
        at_midnight("weather_code").alias("midnight_weather_code"),
    )
    g = g.withColumn("risk_score", F.round("risk_raw", 1)).drop("risk_raw")
    g = g.withColumn("risk_band", band_for(F.col("risk_score")))
    w = Window.partitionBy("city").orderBy("snapshot_ts")
    return g.withColumn("delta_vs_previous", F.round(F.col("risk_score") - F.lag("risk_score").over(w), 1))


def build_gold_change(risk_df):
    """One row per city: first vs latest snapshot, plus how far the score swung in between."""
    c = risk_df.groupBy("city", "country", "latitude", "longitude", "timezone").agg(
        F.count(F.lit(1)).alias("n_snapshots"),
        F.min("snapshot_ts").alias("first_snapshot_ts"),
        F.max("snapshot_ts").alias("latest_snapshot_ts"),
        F.min_by("risk_score", "snapshot_ts").alias("first_score"),
        F.max_by("risk_score", "snapshot_ts").alias("latest_score"),
        F.min("risk_score").alias("min_score"),
        F.max("risk_score").alias("max_score"),
        F.min_by("risk_band", "snapshot_ts").alias("first_band"),
        F.max_by("risk_band", "snapshot_ts").alias("latest_band"),
        F.max_by("main_driver", "snapshot_ts").alias("latest_driver"),
        F.max_by("midnight_precipitation_mm", "snapshot_ts").alias("latest_precipitation_mm"),
        F.max_by("midnight_cloud_cover_pct", "snapshot_ts").alias("latest_cloud_cover_pct"),
        F.max_by("midnight_wind_gusts_kmh", "snapshot_ts").alias("latest_wind_gusts_kmh"),
        F.max_by("midnight_temperature_c", "snapshot_ts").alias("latest_temperature_c"),
    )
    return (
        c.withColumn("score_change", F.round(F.col("latest_score") - F.col("first_score"), 1))
        .withColumn("score_swing", F.round(F.col("max_score") - F.col("min_score"), 1))
        .withColumn("band_changed", F.col("first_band") != F.col("latest_band"))
        .withColumn("rank_best_first", F.row_number().over(Window.orderBy("latest_score", "city")))
    )

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Run: bronze to silver and quarantine

# COMMAND ----------

for schema in (SILVER, GOLD):
    spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.{schema}")


def save_table(df, name, comment):
    (df.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(name))
    spark.sql(f"COMMENT ON TABLE {name} IS '{comment}'")
    print(f"{name}: {spark.table(name).count()} rows")


bronze = spark.table(BRONZE_TABLE)
silver_df, quarantine_df = validate_bronze(bronze)

save_table(
    silver_df, SILVER_TABLE,
    "Typed, de-duplicated, quality-checked hourly forecast rows. All snapshots kept (revision history). Silver layer.",
)
save_table(
    quarantine_df, QUARANTINE_TABLE,
    "Bronze rows that failed a data-quality rule, with the reason in quality_problems. Silver layer.",
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Run: gold risk tables

# COMMAND ----------

silver = spark.table(SILVER_TABLE)
risk_df = build_gold_risk(silver)
save_table(
    risk_df, GOLD_RISK_TABLE,
    "Midnight risk per city per forecast snapshot: weighted score 0-100 (rain, wind, cloud, visibility, cold), band GO/BACKUP/NO_GO, main driver and change vs previous snapshot. Illustrative heuristic. Gold layer.",
)

change_df = build_gold_change(spark.table(GOLD_RISK_TABLE))
save_table(
    change_df, GOLD_CHANGE_TABLE,
    "Per city: how the midnight risk forecast moved between the first and latest snapshot, plus swing and band change. Gold layer.",
)

spark.sql(f"""
CREATE OR REPLACE VIEW {GOLD_LATEST_VIEW}
COMMENT 'Latest forecast snapshot only, one row per city. Used by the app.'
AS SELECT * FROM {GOLD_RISK_TABLE}
WHERE snapshot_ts = (SELECT MAX(snapshot_ts) FROM {GOLD_RISK_TABLE})
""")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Check the results

# COMMAND ----------

# Data quality: how many rows were quarantined, and why (should be 0 on healthy runs)
display(spark.sql(f"SELECT quality_problems, COUNT(*) AS rows FROM {QUARANTINE_TABLE} GROUP BY quality_problems"))

# COMMAND ----------

# Best places to be at midnight right now (lowest risk first)
display(spark.sql(f"""
SELECT city, country, risk_score, risk_band, main_driver,
       midnight_temperature_c, midnight_precipitation_mm, midnight_cloud_cover_pct, midnight_wind_gusts_kmh
FROM {GOLD_LATEST_VIEW} ORDER BY risk_score, city LIMIT 15
"""))

# COMMAND ----------

# Biggest movers: cities whose midnight forecast changed most between snapshots
display(spark.sql(f"""
SELECT city, country, n_snapshots, first_score, latest_score, score_change, score_swing, first_band, latest_band
FROM {GOLD_CHANGE_TABLE} ORDER BY score_swing DESC, city LIMIT 15
"""))

# COMMAND ----------

# Decision summary for the latest snapshot
display(spark.sql(f"SELECT risk_band, COUNT(*) AS cities FROM {GOLD_LATEST_VIEW} GROUP BY risk_band ORDER BY cities DESC"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Delta time travel
# MAGIC Every write to a Delta table is a version. Bronze gets a new version for each collector run, so earlier states are always reachable.
# MAGIC To undo a bad write you can run `RESTORE TABLE <name> TO VERSION AS OF <n>` (not run here, because it would rewrite the table).

# COMMAND ----------

history = spark.sql(f"DESCRIBE HISTORY {BRONZE_TABLE}").select("version", "timestamp", "operation").orderBy("version")
display(history)

# COMMAND ----------

versions = [r.version for r in history.collect()]
first, last = versions[0], versions[-1]
display(spark.sql(f"""
SELECT {first} AS version, COUNT(*) AS rows, COUNT(DISTINCT snapshot_id) AS snapshots FROM {BRONZE_TABLE} VERSION AS OF {first}
UNION ALL
SELECT {last} AS version, COUNT(*) AS rows, COUNT(DISTINCT snapshot_id) AS snapshots FROM {BRONZE_TABLE} VERSION AS OF {last}
"""))

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT city, country, risk_score, risk_band, main_driver,
# MAGIC        midnight_precipitation_mm, midnight_wind_gusts_kmh, midnight_cloud_cover_pct
# MAGIC FROM workspace.mc_gold.gold_midnight_latest
# MAGIC ORDER BY risk_score DESC LIMIT 10
