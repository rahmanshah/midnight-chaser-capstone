# Midnight Chaser

![tests](https://github.com/rahmanshah/midnight-chaser-capstone/actions/workflows/tests.yml/badge.svg)

**Where on Earth will New Year's Eve midnight be dry enough for fireworks, and how much did the forecast change on the way there?**

Midnight Chaser is a Databricks capstone built on **Databricks Free Edition**. It collects Open-Meteo forecast snapshots
for 64 cities across every time zone, keeps the full revision history in Delta tables (Unity Catalog), and turns it into a
per-city **midnight risk score** with a decision band for event organisers and venues:

- **GO**: stay outdoors
- **BACKUP**: have a plan B ready
- **NO GO**: move indoors

An agent and a web app sit on top. You can ask which cities are safest, see how a forecast moved, read what the city traditionally does at midnight, and save a go / backup / no-go decision with a written reason.

Built by **Shah Rahman**, Databricks Certified Data Engineer Associate, for *Mastering Databricks – The Christmas Challenge*.

> **Status (updated Dec 31).** Each row below says what has actually run on Databricks and what is only written and tested locally.
> This README is updated as things get deployed.

## Screenshots

Taken on Databricks Free Edition.

**The app: 64 cities with their midnight risk band**

![The app: 64 cities with their midnight risk band](screenshots/01-app-map.PNG)

**The agent searches the Wikipedia passages and links its source**

![The agent searches the Wikipedia passages and links its source](screenshots/02-chat-traditions.PNG)

**The agent reads the forecast change and saves a decision**

![The agent reads the forecast change and saves a decision](screenshots/03-decision-log.PNG)

**The 3-hourly Workflows job and its three tasks**

![The 3-hourly Workflows job and its three tasks](screenshots/04-job-run.PNG)

**Read-only grants on the gold schema**

![Read-only grants on the gold schema](screenshots/05-unity-catalog.png)

**The Lakeflow silver pipeline**

![The Lakeflow silver pipeline](screenshots/06-lakeflow-pipeline.png)

**Its 9 expectations: 153,600 rows written, none dropped**

![Its 9 expectations: 153,600 rows written, none dropped](screenshots/07-expectations.PNG)

## Why it matters

Someone planning an outdoor New Year's Eve event (a city festival, a venue, a rooftop party) has to commit money days ahead and then
decide, close to midnight, whether to go ahead outdoors. Forecasts change between runs. Seeing *how much* the forecast moved, and
keeping a record of who decided what and why, is the useful part. The "Budget at risk" tab in the app multiplies a budget you type in by the
number of cities per band. It is an illustration with your own number, not real customer data: Free Edition is non-commercial.

## What it covers

| Capstone requirement | How Midnight Chaser meets it | Status |
|---|---|---|
| Spark pipeline | Bronze, silver and gold Delta tables in Unity Catalog, with data-quality rules and a quarantine table | **Running on Databricks**: a 3-hourly job runs collect, silver/gold and the Lakebase copy; Delta time travel demonstrated; gold copied to Lakebase (notebook 04, 64 rows per table, checked against Delta). A Lakeflow declarative pipeline also builds silver with 9 expectations into `mc_dlt`: run by hand on Dec 28 and Dec 31, all expectations met, with the same row count as the job's silver table both times (79,872, then 153,600). |
| Third-party API | Open-Meteo hourly forecast (64 cities, 48 hours each); Wikipedia text for traditions | **Running on Databricks** |
| Unstructured data | Wikipedia passages about New Year traditions, chunked, embedded (all-MiniLM-L6-v2, 384 dimensions) and searched in Lakebase pgvector | **Running on Databricks**: 35 cities with city-level text, 22 with country-level only, 7 with none |
| Databricks App with a frontend | Map, sortable city table, city detail with traditions and history, decision log, chat | **Running on Databricks Apps** (Free Edition): the page loads from Lakebase, and chat answers with source links. |
| Agent with tools that search and write | In-process agent: 6 read tools and 1 write tool (`record_decision`) | **Running in the app**: the hosted model searched the Wikipedia passages, read forecast changes, and saved a go / no-go decision to Lakebase with its reasoning. It is limited by the free endpoint's rate limit. |
| Documentation and description | This README | **Done** |
| Screenshot on Free Edition | `screenshots/` | **Done**: see [Screenshots](#screenshots) |

Course topics used: Unity Catalog, Volumes (raw JSON landing zone), medallion layers, Delta time travel (forecast revisions),
Workflows (scheduled collector), Lakeflow declarative pipelines with expectations, Git folders, Lakebase Postgres with pgvector, Databricks Apps, serverless compute.

## Architecture

```
Open-Meteo API --> Volume (raw JSON) --> bronze_forecast_hourly (Delta: one set of rows per snapshot)
                                              |
                          validate + quarantine bad rows
                                              v
                                   silver_forecast_hourly (+ silver_forecast_quarantine)
                                              |
                                              v
                      gold_midnight_risk (per city, per snapshot)  -->  gold_forecast_change (first vs latest)
                                              |                             |
                                  gold_midnight_latest (view)               |
                                              +-----------+---------------+
                                                          v   notebook 04 copies both to Lakebase
                              Lakebase Postgres:  city_midnight_latest, city_forecast_change   (serving layer)
                                                  city_tradition_chunks (pgvector)             (from Wikipedia, notebook 03)
                                                  midnight_decisions, agent_actions            (written by the agent and the page)
                                                          |
                                      Databricks App (Flask): page + JSON API + agent, one process
                                                          |
                                      model endpoint (Databricks hosted model, OpenAI-compatible API)
```

Design choices:

- **Delta is the source of truth, Lakebase is the serving layer.** The app never starts a SQL warehouse; it reads small copies from Postgres in milliseconds. Notebook 04 replaces each copied table in one transaction and refuses to wipe it if the source is empty.
- **One app, not two.** The page and the agent run in one process and share the same tools, so what the chat says is what the page shows.
- **The agent cannot invent facts it is not given.** Score, band and snapshot id are copied from the database when a decision is saved. Tradition search returns only passages above a relevance floor (0.40 cosine similarity) and says whether each is about the city or only its country; if nothing is relevant it says so.
- **The app has no PyTorch.** The first deploy timed out while pip resolved large dependency trees. The app now runs the same embedding model with ONNX Runtime, and `requirements.txt` pins every version.
- **The model client fails fast.** Free Edition model endpoints are rate limited. The OpenAI client library would otherwise sleep for the 60 seconds the endpoint asks for, so the chat looked frozen; retries are off and the page shows a "model is busy" message instead.
- **Every write is auditable.** `agent_actions` logs each `record_decision` call, including refused ones. A new decision marks the old one for that city as superseded.

## How the risk score works

An illustrative heuristic, not a calibrated forecast. All weights and thresholds are in the config cell of `notebooks/02_silver_gold_midnight_risk.py`.

- Each hour in the window gets five components scaled 0 (fine) to 1 (worst), then weighted: **rain 35%, wind gusts 25%, cloud 15%, visibility 15%, cold 10%**. Rain counts as worst at 2 mm/h; gusts at 60 km/h; visibility below 10 km is penalised; -20 C is the worst cold. A high rain *probability* also counts, up to 70% of the worst score, even when the model says 0 mm.
- The window is local time: 23:00 counts 20%, **midnight counts 60%**, 01:00 counts 20%.
- Bands: **GO below 25, BACKUP from 25, NO GO from 45** (score 0 best, 100 worst).
- "Main driver" is the component that adds the most points, or "none" when nothing adds 5 or more.

**Thresholds were tuned after looking at real data.** The first snapshots had scores between about 4 and 55 and no city reached the original NO GO line of 60, so the band would never have fired. The line was lowered to 45. This is a judgement call about a heuristic, not a statistical result.

## Data quality

Silver validates bronze rows (unparseable time, missing temperature, rain, cloud or gust values, or values outside a plausible range) and writes rejects to `silver_forecast_quarantine` with the reason. Duplicate (snapshot, city, hour) rows are dropped. The quarantine was empty when last checked. Wikipedia text is filtered the same way: a passage is kept only if it is about New Year **and** its title or text names the city (scope `city`) or its country (scope `country`). An earlier version labelled other cities' text with the wrong city (San Francisco got Sydney's article); that bug has a regression test.

The Lakeflow pipeline (`pipeline/lakeflow_silver.py`) applies the same rules as named expectations, keeps a quarantine table, and fails its update if any city in any snapshot has other than three midnight-window hours in silver. It runs beside the job: gold and the app still read notebook 02's tables.

## Repository layout

```
notebooks/   01 collect snapshots | 02 silver and gold | 03 traditions to pgvector | 04 sync gold to Lakebase | 05 agent smoke test
pipeline/    lakeflow_silver.py (Lakeflow silver layer with expectations)
agent/       tools.py (read tools + record_decision), agent.py (tool loop), prompt.py, db.py, embedding.py, llm.py
webapp/      server.py (Flask), templates/index.html, static/app.js and style.css
db/          schema.sql, serving_schema.sql, check_environment.py (preflight), secret.py (stores the Lakebase URL as a secret)
tests/       offline tests; Postgres tests run when TEST_PG_URL is set (CI does this)
scripts/     make_manifest.py and verify_files.py: check that a Databricks Git folder holds the latest files
app.yaml     Databricks App settings (secret and model endpoint are referenced here, never stored)
docs/        diagrams and notes
screenshots/ proof of the project running on Databricks Free Edition
```

## Run it on Databricks Free Edition

1. Clone this repo as a **Git folder** (Workspace > Create > Git folder).
2. Run the preflight in the Web Terminal: `python3 db/check_environment.py` (set `WIKIMEDIA_USER_AGENT="midnight-chaser/0.1 (you@yourdomain.tld)"` first). It reports which parts can run.
3. Run `notebooks/01_collect_forecast_snapshots.py`, then schedule it as a job (serverless notebook task) **every 3 hours**.
4. Run `notebooks/02_silver_gold_midnight_risk.py` (safe to re-run; it rebuilds from bronze). Add it as a job task after the collector.
5. Create a Lakebase project (Autoscaling) and a password role, then in the Web Terminal run `python3 db/secret.py` to store the connection string as the secret `midnight-chaser/lakebase-url`.
6. Run `notebooks/03_city_traditions_embeddings.py` (type your contact email into its widget). It applies `db/schema.sql`, fetches Wikipedia text and writes embeddings.
7. Run `notebooks/04_sync_gold_to_lakebase.py`. Add it as the last job task, so the app always sees the newest snapshot.
8. Run `notebooks/05_agent_smoke_test.py`. It checks Lakebase, the embedding search and the model endpoint one link at a time. In its Environment panel add `onnxruntime`, `tokenizers`, `huggingface-hub`, `pg8000` and `openai` and click Apply first.
9. Create the app from the Git repository (branch `main`, source path empty), add two resources (the secret as `lakebase-url`, the serving endpoint `databricks-gpt-oss-120b` with CAN QUERY as `llm-endpoint`), deploy, and open it. Free Edition apps stop after 24 hours, so restart it before showing it.
10. Optional: create an ETL pipeline (catalog `workspace`, schema `mc_dlt`, serverless) with `pipeline/lakeflow_silver.py` as its only source file, and run it.

## Tests

```
pip install pytest pyspark==3.5.3 pglast pg8000 flask openai numpy onnxruntime tokenizers==0.23.3 onnx      # pyspark also needs Java 17
pytest -q                                                   # Postgres tests are skipped without TEST_PG_URL
TEST_PG_URL=postgresql://postgres:pw@localhost:5432/postgres pytest -q   # localhost only: the tests drop the public schema
```

The suite has over 100 tests. They cover the collector's parsing, the silver and gold logic on a local Spark session with hand-worked expected values, the notebooks' helper cells, the
tool layer and the web routes against a real Postgres, and the agent loop with a scripted fake model. pgvector is not available in the test database, so the
vector search SQL is checked for syntax and parameters only; its real behaviour is checked by `05_agent_smoke_test.py` on Databricks.

## Known limitations

- The risk score is a heuristic. It says nothing about whether a forecast is right, only how bad the forecast conditions look.
- Forecast "revisions" are as good as the snapshots collected: the 3-hourly job started on Dec 25, so the history covers about six days (50 snapshots by the morning of Dec 31).
- A language model can add facts from its own memory. In an early test the agent listed Edinburgh traditions that were not in the retrieved text and credited them to the Wikipedia article. The prompt and the tool output now say to use only the retrieved passages, and the chat shows the source links under every answer so a reader can check; this reduces the risk, it does not remove it.
- The free model endpoints are rate limited: after a burst of questions the endpoint can answer "retry after 60 seconds". The app reports that instead of waiting. Model speed varied from 0.2 s to 60 s per call during testing.
- 7 of 64 cities have no relevant Wikipedia text and 22 only country-level text; the agent says so instead of filling the gap.
- Free Edition limits: serverless only, one Lakebase project, a limited number of apps, apps auto-stop after 24 hours, and outbound internet only to allowed hosts.
- Business impact figures are illustrative (non-commercial account).

## Cleanup after judging

Lakebase password logins were switched on for this project so the app can connect with a role and password. When the capstone is over: delete the Lakebase project (or untick *Allow password connections*), delete the `midnight_app` role, delete the secret scope `midnight-chaser`, pause the collector job, and delete the app.

## Data and attribution

- Weather: [Open-Meteo](https://open-meteo.com/) (CC BY 4.0, non-commercial use).
- Tradition text: [Wikipedia](https://www.wikipedia.org/) (CC BY-SA 4.0). Every passage keeps its source title and URL, and the app links to each source.
- Map outlines: [Natural Earth](https://www.naturalearthdata.com/) (public domain) via the `world-atlas` package, served by the app. Map library: Leaflet.
- Databricks Free Edition accounts are for non-commercial use, so any business impact figures in this project are illustrative.
