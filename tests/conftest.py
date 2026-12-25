"""Shared fixtures. Tests that need Postgres run only when TEST_PG_URL is set, for example
postgresql://postgres@localhost:5432/postgres . CI starts a Postgres service and sets it; locally they are skipped.
pgvector is not needed: vector search is tested with a stub connection, everything else against real Postgres."""
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _statements(path, keep):
    from agent.db import split_sql
    return [s for s in split_sql(path.read_text()) if keep(s)]


@pytest.fixture()
def pg_connect():
    url = os.environ.get("TEST_PG_URL")
    if not url:
        pytest.skip("TEST_PG_URL not set (needs a Postgres server)")
    pytest.importorskip("pg8000")
    from agent.db import connection_kwargs, make_connect, split_sql

    # this fixture DROPS the public schema: refuse anything that is not a local database
    if connection_kwargs(url)["host"] not in ("localhost", "127.0.0.1", "::1"):
        pytest.fail("TEST_PG_URL must point at localhost: the tests drop and recreate the public schema")

    connect = make_connect(url, require_ssl=False)
    conn = connect()
    cur = conn.cursor()
    cur.execute("SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE pid <> pg_backend_pid() AND datname = current_database()")
    cur.execute("DROP SCHEMA public CASCADE")
    cur.execute("CREATE SCHEMA public")
    # serving tables, plus the decision log and audit tables from schema.sql (the vector table is skipped)
    for stmt in split_sql((ROOT / "db" / "serving_schema.sql").read_text()):
        cur.execute(stmt)
    for stmt in split_sql((ROOT / "db" / "schema.sql").read_text()):
        if "midnight_decisions" in stmt or "agent_actions" in stmt:
            cur.execute(stmt)
    conn.commit()
    cur.close()
    conn.close()
    return connect
