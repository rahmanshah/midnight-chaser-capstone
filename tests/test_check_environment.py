"""Offline tests for the pure helpers in db/check_environment.py."""
import importlib.util
from pathlib import Path

import pytest

PATH = Path(__file__).resolve().parents[1] / "db" / "check_environment.py"
spec = importlib.util.spec_from_file_location("check_environment", PATH)
ce = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ce)  # imports nothing heavy at module level


def test_placeholder_user_agents_are_rejected():
    assert ce.is_placeholder_user_agent(ce.PLACEHOLDER_UA)
    assert ce.is_placeholder_user_agent("app/0.1 (me@example.com)")
    assert ce.is_placeholder_user_agent("")
    assert not ce.is_placeholder_user_agent("midnight-chaser/0.1 (person@realdomain.tld)")


def test_parse_lakebase_url_splits_into_pg8000_kwargs():
    kw = ce.parse_lakebase_url("postgresql://role:s3cret@host.example.net:5432/databricks_postgres?sslmode=require")
    assert kw == {
        "user": "role", "password": "s3cret", "host": "host.example.net",
        "port": 5432, "database": "databricks_postgres",
    }
    # default port when none is given
    assert ce.parse_lakebase_url("postgres://u:p@h/db")["port"] == 5432
    # special characters arrive URL-encoded in the string but must be plain for Postgres
    kw = ce.parse_lakebase_url("postgresql://us%40er:p%40ss%2Fw%3Ard@h/db")
    assert kw["user"] == "us@er" and kw["password"] == "p@ss/w:rd"


def test_parse_lakebase_url_rejects_other_strings():
    with pytest.raises(ValueError):
        ce.parse_lakebase_url("https://example.com/db")
    with pytest.raises(ValueError):
        ce.parse_lakebase_url("not a url")


def test_readiness_needs_pass_not_skip():
    only_api = {"forecast": "PASS", "wikipedia": "PASS", "huggingface": "PASS",
                "lakebase": "SKIP", "pgvector": "SKIP"}
    r = ce.readiness(only_api)
    assert r["Collector"] is True
    assert r["Embeddings"] is False      # Lakebase not set up yet
    assert r["Agent and app"] is False
    assert ce.readiness({"forecast": "FAIL"})["Collector"] is False
    assert ce.readiness({})["Collector"] is False  # missing check is not ready
