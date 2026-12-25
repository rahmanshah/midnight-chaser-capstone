-- ============================================================================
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
