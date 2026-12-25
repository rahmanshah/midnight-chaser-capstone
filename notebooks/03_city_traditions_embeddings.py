# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "2"
# dependencies = [
#   "sentence-transformers",
#   "pg8000",
#   "requests",
# ]
# ///
# MAGIC %md
# MAGIC # Midnight Chaser: city New Year traditions (unstructured data to Lakebase pgvector)
# MAGIC
# MAGIC What this does:
# MAGIC 1. Creates the Lakebase tables (`city_tradition_chunks`, `midnight_decisions`, `agent_actions`) if they do not exist.
# MAGIC 2. For each of the 64 cities, searches Wikipedia for New Year's Eve text and keeps only paragraphs that mention New Year **and** whose page or text names the city (scope `city`) or its country (scope `country`). Text about other places is dropped, so a city may end up with no text.
# MAGIC 3. Stores those passages in Delta (`workspace.mc_bronze.bronze_city_traditions`) with source URL and licence.
# MAGIC 4. Splits them into overlapping chunks, embeds them with `all-MiniLM-L6-v2` (384 dimensions) and writes them to Lakebase pgvector.
# MAGIC 5. Runs a few example semantic searches.
# MAGIC
# MAGIC **Before running**
# MAGIC - Create the Lakebase project and run `db/secret.py` so the secret `midnight-chaser/lakebase-url` exists (or set a `LAKEBASE_URL` environment variable).
# MAGIC - Open the **Environment** side panel and check that `sentence-transformers`, `pg8000` and `requests` are listed, then click **Apply**.
# MAGIC   Do not `%pip install` sentence-transformers in a cell: installing torch mid-session crashed the kernel in the previous project.
# MAGIC - Run the first code cell, then type your contact email into the **wikimedia_contact** box in the Parameters panel. Wikimedia requires a real contact in the User-Agent. It is not saved in the repo.
# MAGIC - Run `02_silver_gold_midnight_risk` first (this notebook reads the city list from `gold_midnight_latest`).
# MAGIC
# MAGIC Text from Wikipedia is licensed CC BY-SA 4.0. Every chunk keeps its source title and URL.
# MAGIC Re-running is safe: the Delta table is rebuilt and each city's chunks are replaced.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 0. Contact email
# MAGIC Run this cell first. A **wikimedia_contact** box appears in the Parameters panel: type your email there, then run the rest.

# COMMAND ----------

dbutils.widgets.text("wikimedia_contact", "", "Contact email for the Wikimedia User-Agent")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Config and helper functions
# MAGIC The helpers have no Databricks dependencies, so the repo's tests run them offline.

# COMMAND ----------

import json
import os
import re
import ssl
import time
from urllib.parse import quote, unquote, urlparse

CATALOG = "workspace"
BRONZE = "mc_bronze"
LATEST_VIEW = f"{CATALOG}.mc_gold.gold_midnight_latest"
TRADITIONS_TABLE = f"{CATALOG}.{BRONZE}.bronze_city_traditions"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = 800
CHUNK_OVERLAP = 100
MIN_SIMILARITY = 0.4          # relevance floor for search results

SECRET_SCOPE, SECRET_KEY = "midnight-chaser", "lakebase-url"
WIKI_API = "https://en.wikipedia.org/w/api.php"
LICENSE = "CC BY-SA 4.0 (Wikipedia)"


def build_user_agent(contact):
    contact = (contact or "").strip()
    if "@" not in contact or any(bad in contact.lower() for bad in ("replace", "example.", "your-")):
        raise ValueError("Type a real contact email into the wikimedia_contact widget (Wikimedia rejects placeholders).")
    return f"midnight-chaser-capstone/0.1 ({contact})"


def chunk_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Sliding window of chunk_size characters with the given overlap."""
    text = (text or "").strip()
    if not text:
        return []
    chunks, start = [], 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        if end >= len(text):
            break
        start = end - overlap
    return chunks


def new_year_paragraphs(extract, min_len=80, max_chars=4000):
    """Keep paragraphs of a Wikipedia plain-text extract that mention New Year (no headings, no duplicates)."""
    kept, seen, total = [], set(), 0
    for line in (extract or "").splitlines():
        line = line.strip()
        if len(line) < min_len or line.startswith("="):
            continue
        if "new year" not in line.lower() or line in seen:
            continue
        if total + len(line) > max_chars:
            break
        seen.add(line)
        kept.append(line)
        total += len(line)
    return kept


def search_queries(city, country):
    return [f"{city} New Year's Eve celebration", f"{city} New Year fireworks", f"New Year traditions {country}"]


def wiki_url(title):
    return "https://en.wikipedia.org/wiki/" + quote(title.replace(" ", "_"))


def mentions(name, text):
    """True if `name` appears in `text` as a whole word (so 'Rome' does not match 'Chrome')."""
    return bool(name) and re.search(r"\b" + re.escape(name) + r"\b", text or "", re.I) is not None


def passage_scope(city, country, title, paragraph, other_cities=()):
    """'city' if the page title or the paragraph names the city, 'country' if it names the country, else None.

    Search often returns another city's article (a search for San Francisco can return the Sydney page);
    passages that name neither the city nor its country are dropped instead of being labelled with this city.
    A page whose title names a different city from our list (the Sydney article, when looking at Melbourne)
    is about that other city, so it is dropped too even if one paragraph happens to mention this city.
    """
    if mentions(city, title):
        return "city"
    if any(o != city and mentions(o, title) for o in other_cities):
        return None
    if mentions(city, paragraph):
        return "city"
    if mentions(country, title) or mentions(country, paragraph):
        return "country"
    return None


def fetch_city_passages(city, country, get_json, max_titles=3, enough_chars=1500, max_chars=4000, other_cities=()):
    """Search Wikipedia for New Year text about a city and return passage dicts, each with a scope.

    City-level passages come first. Country-level passages (at most 2) are added only when there is little
    city-level text. get_json(params) -> dict is injected so tests can run without the network.
    """
    city_ps, country_ps, seen_titles, seen_text, city_chars = [], [], set(), set(), 0
    for query in search_queries(city, country):
        found = get_json({"action": "query", "list": "search", "srsearch": query,
                          "srlimit": max_titles, "format": "json"})
        for hit in found.get("query", {}).get("search", []):
            title = hit["title"]
            if title in seen_titles:
                continue
            seen_titles.add(title)
            page = get_json({"action": "query", "prop": "extracts", "explaintext": 1, "titles": title,
                             "redirects": 1, "format": "json"})
            pages = page.get("query", {}).get("pages", {})
            extract = next(iter(pages.values()), {}).get("extract", "")
            for para in new_year_paragraphs(extract, max_chars=max_chars):
                scope = passage_scope(city, country, title, para, other_cities)
                if para in seen_text or scope is None:
                    continue
                seen_text.add(para)
                item = {"source_title": title, "source_url": wiki_url(title), "text": para, "scope": scope}
                if scope == "city":
                    if city_chars + len(para) <= max_chars:
                        city_ps.append(item)
                        city_chars += len(para)
                else:
                    country_ps.append(item)
            if city_chars >= enough_chars:
                return city_ps
    return city_ps + (country_ps[:2] if city_chars < 1000 else [])


def vector_literal(values):
    """pg8000 has no pgvector adapter: send the text form and cast with ::vector in SQL."""
    return "[" + ",".join(f"{v:.8f}" for v in values) + "]"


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

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Lakebase schema

# COMMAND ----------

SCHEMA_SQL = r"""-- ============================================================================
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
CREATE INDEX IF NOT EXISTS idx_agent_actions_tool ON agent_actions(tool_name);"""

# COMMAND ----------

import pg8000.dbapi as pg8000


def get_lakebase_connection():
    conn_str = os.environ.get("LAKEBASE_URL") or dbutils.secrets.get(scope=SECRET_SCOPE, key=SECRET_KEY)
    return pg8000.connect(ssl_context=ssl.create_default_context(), **connection_kwargs(conn_str))


conn = get_lakebase_connection()
try:
    cur = conn.cursor()
    for statement in split_sql(SCHEMA_SQL):
        cur.execute(statement)
    conn.commit()
    cur.execute("SELECT table_name FROM information_schema.tables WHERE table_schema = 'public' ORDER BY table_name")
    print("Lakebase tables:", [r[0] for r in cur.fetchall()])
    cur.close()
finally:
    conn.close()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Fetch Wikipedia passages for every city

# COMMAND ----------

import requests

USER_AGENT = build_user_agent(dbutils.widgets.get("wikimedia_contact"))
HEADERS = {"User-Agent": USER_AGENT}


def get_json(params, retries=3):
    last = None
    for attempt in range(retries):
        try:
            r = requests.get(WIKI_API, params=params, headers=HEADERS, timeout=20)
            if r.status_code in (429, 500, 502, 503, 504):
                last = f"HTTP {r.status_code}"
                time.sleep(1.5 * (attempt + 1))
                continue
            if r.status_code >= 400:
                raise RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
            time.sleep(0.2)  # be polite to Wikimedia
            return r.json()
        except requests.RequestException as e:
            last = str(e)[:150]
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"Wikipedia request failed after {retries} tries: {last}")


cities = [(r.city, r.country) for r in spark.table(LATEST_VIEW).select("city", "country").distinct().orderBy("city").collect()]
print(f"{len(cities)} cities")

all_city_names = [c for c, _ in cities]
passage_rows, failed = [], []
fetched_at = __import__("datetime").datetime.now(__import__("datetime").timezone.utc)
for city, country in cities:
    try:
        found = fetch_city_passages(city, country, get_json, other_cities=all_city_names)
    except Exception as e:  # keep going; one bad city must not stop the run
        failed.append((city, str(e)[:150]))
        continue
    for i, p in enumerate(found):
        passage_rows.append((city, country, p["source_title"], p["source_url"], i, p["text"], p["scope"], LICENSE, fetched_at))

print(f"{len(passage_rows)} passages for {len({r[0] for r in passage_rows})} cities; {len(failed)} cities failed")
for city, err in failed:
    print("FAILED", city, err)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Land the passages in Delta (bronze)

# COMMAND ----------

from pyspark.sql.types import IntegerType, StringType, StructField, StructType, TimestampType

passage_schema = StructType([
    StructField("city", StringType(), False), StructField("country", StringType(), True),
    StructField("source_title", StringType(), False), StructField("source_url", StringType(), False),
    StructField("passage_index", IntegerType(), False), StructField("text", StringType(), False),
    StructField("scope", StringType(), False), StructField("license", StringType(), False), StructField("fetched_at", TimestampType(), False),
])
(spark.createDataFrame(passage_rows, passage_schema)
    .write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(TRADITIONS_TABLE))
spark.sql(f"COMMENT ON TABLE {TRADITIONS_TABLE} IS 'Wikipedia passages about New Year traditions per city (CC BY-SA 4.0), with source URL. Unstructured text source for embeddings. Bronze layer.'")
print(TRADITIONS_TABLE, spark.table(TRADITIONS_TABLE).count(), "rows")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Chunk, embed, write to Lakebase pgvector

# COMMAND ----------

from sentence_transformers import SentenceTransformer

model = SentenceTransformer(MODEL_NAME)  # load once, at module level
print("Loaded", MODEL_NAME)

# COMMAND ----------

chunk_rows = []  # one dict per chunk, with a running chunk_index per city
for r in spark.table(TRADITIONS_TABLE).orderBy("city", "source_title", "passage_index").collect():
    for piece in chunk_text(r.text):
        idx = sum(1 for c in chunk_rows if c["city"] == r.city)
        # the city name goes into the embedded text so queries like "Sydney fireworks" can match
        chunk_rows.append({"city": r.city, "country": r.country, "source_title": r.source_title,
                           "source_url": r.source_url, "scope": r.scope, "chunk_index": idx,
                           "chunk_text": f"{r.city} ({r.country}): {piece}"})
print(len(chunk_rows), "chunks for", len({c["city"] for c in chunk_rows}), "cities")

embeddings = model.encode([c["chunk_text"] for c in chunk_rows], show_progress_bar=False, normalize_embeddings=True)
for c, e in zip(chunk_rows, embeddings):
    c["embedding"] = e.tolist()

conn = get_lakebase_connection()
try:
    cur = conn.cursor()
    # full refresh: remove every chunk of this model first, so cities that no longer have text keep nothing stale
    cur.execute("DELETE FROM city_tradition_chunks WHERE model_name = %s", (MODEL_NAME,))
    for c in chunk_rows:
        cur.execute(
            """INSERT INTO city_tradition_chunks
               (city, country, source_title, source_url, scope, chunk_index, chunk_text, embedding, model_name)
               VALUES (%s, %s, %s, %s, %s, %s, %s, %s::vector, %s)""",
            (c["city"], c["country"], c["source_title"], c["source_url"], c["scope"], c["chunk_index"],
             c["chunk_text"], vector_literal(c["embedding"]), MODEL_NAME),
        )
    conn.commit()
    cur.close()
finally:
    conn.close()
print("Wrote", len(chunk_rows), "rows to Lakebase city_tradition_chunks")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Coverage: which cities have relevant tradition text?

# COMMAND ----------

city_level = {c["city"] for c in chunk_rows if c["scope"] == "city"}
country_only = {c["city"] for c in chunk_rows} - city_level
none_at_all = sorted(city for city, _ in cities if city not in city_level | country_only)
print(f"{len(city_level)} of {len(cities)} cities have city-level text")
print(f"{len(country_only)} have only country-level text: {sorted(country_only)}")
print(f"{len(none_at_all)} have no relevant text (the agent will say so): {none_at_all}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. Semantic search demo

# COMMAND ----------

def search_traditions(query, top_k=5, min_similarity=MIN_SIMILARITY):
    qvec = vector_literal(model.encode([query], normalize_embeddings=True)[0].tolist())
    conn = get_lakebase_connection()
    try:
        cur = conn.cursor()
        cur.execute(
            """SELECT city, source_title, chunk_text, 1 - (embedding <=> %s::vector) AS similarity
               FROM city_tradition_chunks WHERE model_name = %s
               ORDER BY embedding <=> %s::vector LIMIT %s""",
            (qvec, MODEL_NAME, qvec, top_k),
        )
        rows = [r for r in cur.fetchall() if r[3] >= min_similarity]
        cur.close()
        return rows
    finally:
        conn.close()


for q in ["fireworks over the harbour at midnight", "eating special food for luck", "ringing bells at midnight", "a big public countdown party"]:
    print(f"\n== {q}")
    for city, title, text, sim in search_traditions(q, top_k=3, min_similarity=0.0):
        print(f"  {sim:.2f}  {city}  [{title}]  {text[:110]}...")
