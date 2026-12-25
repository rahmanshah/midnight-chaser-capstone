# Midnight Chaser

**Where on Earth is the best place to see midnight on New Year's Eve, and how much did the forecast change on the way there?**

Midnight Chaser is a Databricks capstone built on Databricks Free Edition. It collects Open-Meteo forecast
snapshots for 64 cities across every time zone, keeps the full revision history in Delta tables
(Unity Catalog), and turns it into a per-city "midnight risk" score for event organizers and venues:
go ahead outdoors, or move indoors.

> Status: in progress (started Dec 21). Sections marked *planned* are not built yet.

## What it covers

| Capstone requirement | How Midnight Chaser meets it | Status |
|---|---|---|
| Spark pipeline | Bronze, silver and gold Delta tables in Unity Catalog; Lakeflow pipeline with expectations | Bronze collector written |
| Third-party API | Open-Meteo forecast (plus air-quality history and Nager.Date holidays, planned) | In progress |
| Unstructured data | City New Year tradition text embedded for semantic search (Lakebase pgvector) | Planned |
| Databricks App frontend | World map, midnight risk table, decision log | Planned |
| Agent with search and write tools | Search cities and risk; write go/no-go decisions with reasons | Planned |
| Documentation and description | This README, architecture diagram | In progress |
| Screenshot on Free Edition | `screenshots/` | Planned |

Course topics used: Unity Catalog, Volumes (raw JSON landing zone), medallion layers, Delta time travel
(forecast revisions), Workflows (scheduled collector), Lakeflow declarative pipelines.

## Architecture (planned)

```
Open-Meteo API --> Volume (raw JSON) --> bronze_forecast_hourly (Delta, one set of rows per snapshot)
                                              |
                                              v
                                   silver: latest forecast per city/hour + revision history
                                              |
                                              v
                                   gold: midnight risk per city (rain, cloud, wind, haze)
                                              |
                          +-------------------+--------------------+
                          v                                        v
                  Databricks App (map, table)            Agent tools (search, log decision)
                                                         Lakebase: embeddings + decision log
```

## Repository layout

```
notebooks/   Databricks notebooks (source format .py)
db/          Setup scripts: environment preflight, Lakebase secret
tests/       Offline tests for the parsing and preflight logic (run in CI)
docs/        Diagrams and notes
screenshots/ Proof of the project running on Databricks Free Edition
```

## Run the collector

1. Clone this repo as a Git folder in Databricks (Workspace > Create > Git folder).
2. Run the preflight from a notebook cell: `%sh python db/check_environment.py`. Set a real contact first, e.g.
   `WIKIMEDIA_USER_AGENT="midnight-chaser/0.1 (you@yourdomain.tld)"`. It reports which parts can run;
   the collector only needs the Open-Meteo forecast check to pass.
3. Open `notebooks/01_collect_forecast_snapshots.py` and run it. It creates the schemas, a Volume and the bronze tables.
   It uses the `workspace` catalog by default; change `CATALOG` at the top if yours differs.
4. Schedule it as a job (notebook task, serverless) every 6 hours.
5. Later, for Lakebase: create the project, then `%sh python db/secret.py` to store the connection string as a secret.

## Local tests

```
pip install pytest
pytest -q
```

## Data and attribution

Weather data: [Open-Meteo](https://open-meteo.com/) (CC BY 4.0, non-commercial use). Databricks Free Edition
accounts are for non-commercial use, so any business impact figures in this project are illustrative.
