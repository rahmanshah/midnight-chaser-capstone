"""
Environment preflight for Midnight Chaser. Run it on Day 1, and again before the embeddings
notebook and before deploying the apps.

It tells you which parts of the project can run yet:
  - Collector            needs: the Open-Meteo forecast API
  - Embeddings           needs: Wikipedia, Hugging Face, Lakebase, pgvector
  - Agent and app        needs: Lakebase, pgvector

Free Edition restricts outbound internet to a limited set of trusted domains (no published list),
so the API checks are the real unknown. Lakebase checks are SKIPPED (not failed) until the
secret exists, so you can run this before Lakebase is set up.

Run from a notebook cell in the Git folder:
    %sh python db/check_environment.py

It runs as a subprocess, so it cannot use dbutils; it reads the secret through WorkspaceClient.
It installs its own dependencies because each standalone run gets a fresh environment on
Free Edition serverless compute.

Set a real contact in the Wikimedia User-Agent first (they reject placeholders):
    WIKIMEDIA_USER_AGENT="midnight-chaser/0.1 (you@yourdomain.tld)"
"""

import base64
import os
import ssl
import subprocess
import sys
from urllib.parse import unquote, urlparse

SCOPE = "midnight-chaser"
KEY = "lakebase-url"

PLACEHOLDER_UA = "midnight-chaser-capstone/0.1 (REPLACE_WITH_YOUR_CONTACT_EMAIL)"
WIKIMEDIA_USER_AGENT = os.environ.get("WIKIMEDIA_USER_AGENT", PLACEHOLDER_UA)

# Same window the collector requests (local Dec 31 and Jan 1)
NYE_START = "2026-12-31"
NYE_END = "2027-01-01"

# What each part of the project needs (check keys below)
READINESS = {
    "Collector": ["forecast"],
    "Embeddings": ["wikipedia", "huggingface", "lakebase", "pgvector"],
    "Agent and app": ["lakebase", "pgvector"],
}


# ---------------------------------------------------------------- pure helpers (unit-tested)

def is_placeholder_user_agent(user_agent):
    ua = (user_agent or "").lower()
    return (not ua) or "replace_with_your_contact_email" in ua or "example.com" in ua


def parse_lakebase_url(conn_str):
    """pg8000 takes keyword args, not a postgresql:// URL, so split the URL here."""
    p = urlparse(conn_str)
    if p.scheme not in ("postgresql", "postgres") or not p.hostname:
        raise ValueError("not a postgresql:// connection string")
    return {
        "user": unquote(p.username) if p.username else p.username,  # URL-encoded in the string, plain for Postgres
        "password": unquote(p.password) if p.password else p.password,
        "host": p.hostname,
        "port": p.port or 5432,
        "database": p.path.lstrip("/"),
    }


def readiness(results):
    """results: {key: 'PASS' | 'FAIL' | 'SKIP'}. Returns {part: True/False}."""
    return {
        part: all(results.get(key) == "PASS" for key in keys)
        for part, keys in READINESS.items()
    }


# ---------------------------------------------------------------- environment-dependent code

def _ensure(package, import_name=None):
    try:
        __import__(import_name or package)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet", package])


def _get(url, params=None, headers=None, timeout=15):
    import requests

    r = requests.get(url, params=params, headers=headers, timeout=timeout)
    if r.status_code >= 400:
        # The useful reason is in the body; raise_for_status() would throw it away.
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
    return r


def get_lakebase_url():
    """Returns the connection string, or None if neither LAKEBASE_URL nor the secret exists."""
    url = os.environ.get("LAKEBASE_URL")
    if url:
        return url
    try:
        from databricks.sdk import WorkspaceClient

        secret = WorkspaceClient().secrets.get_secret(scope=SCOPE, key=KEY)
        return base64.b64decode(secret.value).decode("utf-8")
    except Exception:
        return None


def connect_lakebase(conn_str):
    import pg8000.dbapi as pg8000

    kw = parse_lakebase_url(conn_str)
    return pg8000.connect(ssl_context=ssl.create_default_context(), **kw)


class Skip(Exception):
    pass


def check_user_agent():
    if is_placeholder_user_agent(WIKIMEDIA_USER_AGENT):
        raise RuntimeError(
            f"still a placeholder ({WIKIMEDIA_USER_AGENT!r}); set WIKIMEDIA_USER_AGENT to a real contact"
        )
    return WIKIMEDIA_USER_AGENT


def check_forecast():
    # The exact kind of call the collector makes: hourly NYE window, local time zone.
    r = _get(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": 60.17, "longitude": 24.94,
            "hourly": "temperature_2m,precipitation,cloud_cover,wind_gusts_10m",
            "start_date": NYE_START, "end_date": NYE_END, "timezone": "auto",
        },
    )
    body = r.json()
    n = len(body.get("hourly", {}).get("time", []))
    if n != 48:
        raise RuntimeError(f"expected 48 hourly rows for Dec 31 + Jan 1, got {n}")
    return f"HTTP 200, {n} hourly rows, tz {body.get('timezone')}"


def check_air_quality():
    r = _get(
        "https://air-quality-api.open-meteo.com/v1/air-quality",
        params={"latitude": 60.17, "longitude": 24.94, "hourly": "pm2_5", "forecast_days": 1},
    )
    return f"HTTP {r.status_code}"


def check_nager():
    r = _get("https://date.nager.at/api/v3/PublicHolidays/2026/FI")
    return f"HTTP {r.status_code}"


def check_wikipedia():
    r = _get(
        "https://en.wikipedia.org/api/rest_v1/page/summary/Helsinki",
        headers={"User-Agent": WIKIMEDIA_USER_AGENT},
    )
    return f"HTTP {r.status_code}"


def check_huggingface():
    # Metadata endpoint only; enough to confirm reachability without downloading weights.
    r = _get("https://huggingface.co/api/models/sentence-transformers/all-MiniLM-L6-v2")
    return f"HTTP {r.status_code}"


def check_lakebase():
    url = get_lakebase_url()
    if not url:
        raise Skip(f"no secret {SCOPE}/{KEY} and no LAKEBASE_URL yet (run db/secret.py after creating Lakebase)")
    conn = connect_lakebase(url)
    try:
        cur = conn.cursor()
        cur.execute("SELECT 1")
        cur.fetchone()
        cur.close()
    finally:
        conn.close()
    return "connected"


def check_pgvector():
    url = get_lakebase_url()
    if not url:
        raise Skip("needs the Lakebase secret first")
    conn = connect_lakebase(url)
    try:
        cur = conn.cursor()
        cur.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
        row = cur.fetchone()
        cur.close()
        if not row:
            raise RuntimeError("vector extension not found; run CREATE EXTENSION vector (or db/schema.sql)")
        return f"vector {row[0]}"
    finally:
        conn.close()


CHECKS = [
    ("useragent", "Wikimedia User-Agent configured", check_user_agent),
    ("forecast", "Open-Meteo forecast (collector call)", check_forecast),
    ("airquality", "Open-Meteo air quality", check_air_quality),
    ("nager", "Nager.Date public holidays", check_nager),
    ("wikipedia", "Wikipedia REST API", check_wikipedia),
    ("huggingface", "Hugging Face reachable (embedding model download)", check_huggingface),
    ("lakebase", "Lakebase connection", check_lakebase),
    ("pgvector", "pgvector extension", check_pgvector),
]


def main():
    _ensure("requests")
    _ensure("pg8000")
    _ensure("databricks-sdk", "databricks.sdk")

    status = {}
    lines = []
    for key, name, fn in CHECKS:
        try:
            detail = fn() or "ok"
            status[key] = "PASS"
        except Skip as e:
            status[key], detail = "SKIP", str(e)
        except Exception as e:
            status[key], detail = "FAIL", str(e)
        lines.append(f"[{status[key]}] {name}: {detail}")

    print("\n=== Environment check ===")
    print("\n".join(lines))

    print("\n=== What can run now ===")
    for part, ok in readiness(status).items():
        print(f"{'READY ' if ok else 'NOT YET'}  {part}")

    if status.get("forecast") != "PASS":
        print(
            "\nThe collector is blocked. If this is a network error, Free Edition may be blocking api.open-meteo.com "
            "(outbound access is limited to trusted domains and there is no published list). Report it; "
            "the fallback is to upload the forecast JSON into the Volume from outside and process it from there."
        )


if __name__ == "__main__":
    main()
