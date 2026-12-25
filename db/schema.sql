-- ============================================================================
-- Midnight Chaser: Lakebase Postgres schema
-- Applied by notebooks/03_city_traditions_embeddings.py (or paste into the Lakebase SQL editor).
-- Idempotent: safe to re-run (CREATE ... IF NOT EXISTS everywhere).
-- Keep identical to SCHEMA_SQL inside the notebook (a test checks this).
-- ============================================================================

CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pgcrypto;

-- ----------------------------------------------------------------------------
-- city_tradition_chunks: Wikipedia passages about New Year traditions, embedded.
-- 384 dims matches sentence-transformers/all-MiniLM-L6-v2.
-- model_name is stored per row so a re-embed with another model needs no schema change.
-- Text is from Wikipedia (CC BY-SA 4.0): source_title and source_url keep the attribution.
-- scope: 'city' if the passage names the city, 'country' if it only names the country.
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS city_tradition_chunks (
    id           UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    city         TEXT NOT NULL,
    country      TEXT,
    source_title TEXT NOT NULL,
    source_url   TEXT NOT NULL,
    scope        TEXT NOT NULL DEFAULT 'city' CHECK (scope IN ('city','country')),
    chunk_index  INTEGER NOT NULL DEFAULT 0,
    chunk_text   TEXT NOT NULL,
    embedding    vector(384) NOT NULL,
    model_name   TEXT NOT NULL DEFAULT 'sentence-transformers/all-MiniLM-L6-v2',
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (city, chunk_index, model_name)
);
-- for databases created before the scope column existed (no-op on a fresh database)
ALTER TABLE city_tradition_chunks
    ADD COLUMN IF NOT EXISTS scope TEXT NOT NULL DEFAULT 'city' CHECK (scope IN ('city','country'));
CREATE INDEX IF NOT EXISTS idx_city_tradition_chunks_city ON city_tradition_chunks(city);
CREATE INDEX IF NOT EXISTS idx_city_tradition_chunks_hnsw
    ON city_tradition_chunks USING hnsw (embedding vector_cosine_ops);

-- ----------------------------------------------------------------------------
-- midnight_decisions: the decision log. Written by the agent (or a human override).
-- risk_band is what the score said at the time; decision is what was decided, so an
-- override is visible and has to come with a reason.
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS midnight_decisions (
    id            UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    city          TEXT NOT NULL,
    country       TEXT,
    snapshot_id   TEXT,
    risk_score    DOUBLE PRECISION,
    risk_band     TEXT CHECK (risk_band IN ('GO','BACKUP','NO_GO')),
    decision      TEXT NOT NULL CHECK (decision IN ('GO','BACKUP','NO_GO')),
    reasoning     TEXT NOT NULL,
    backup_plan   TEXT,
    decided_by    TEXT NOT NULL DEFAULT 'agent' CHECK (decided_by IN ('agent','human')),
    is_superseded BOOLEAN NOT NULL DEFAULT false,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS idx_midnight_decisions_city ON midnight_decisions(city, created_at DESC);

-- ----------------------------------------------------------------------------
-- agent_actions: append-only audit log of the agent's write actions.
-- Read-only tools (search, risk lookup) deliberately do not log here.
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS agent_actions (
    id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    tool_name   TEXT NOT NULL,
    tool_input  JSONB NOT NULL,
    tool_output JSONB,
    status      TEXT NOT NULL DEFAULT 'success' CHECK (status IN ('success','error')),
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS idx_agent_actions_tool ON agent_actions(tool_name);
