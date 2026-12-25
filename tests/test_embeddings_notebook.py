"""Offline tests for notebooks/03_city_traditions_embeddings.py and db/schema.sql.

The notebook's config/helper cell has no Databricks dependencies, so it is executed here with a fake
Wikipedia (get_json) instead of the network.
"""
import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "03_city_traditions_embeddings.py"
SCHEMA = ROOT / "db" / "schema.sql"


@pytest.fixture(scope="module")
def ns():
    src = NOTEBOOK.read_text()
    ast.parse(src)
    cells = src.split("# COMMAND ----------")
    scope = {}
    exec(next(c for c in cells if "def fetch_city_passages" in c), scope)
    exec(next(c for c in cells if "SCHEMA_SQL = " in c), scope)
    return scope


def test_chunk_text_window_and_overlap(ns):
    text = "a" * 2000
    chunks = ns["chunk_text"](text)
    assert [len(c) for c in chunks] == [800, 800, 600]  # starts at 0, 700, 1400
    assert ns["chunk_text"]("") == [] and ns["chunk_text"](None) == []
    assert ns["chunk_text"]("short") == ["short"]


def test_new_year_paragraphs_filters_and_caps(ns):
    long_hit = "Fireworks launch from the harbour bridge at midnight on New Year's Eve, watched by over a million people."
    extract = "\n".join([
        "== New Year ==", long_hit, long_hit,  # heading skipped, duplicate skipped
        "Too short New Year.",
        "A long paragraph about the city's history that never mentions the holiday at all, only trams and bridges and rivers.",
        "  Many families eat grapes at midnight as part of the New Year celebrations, one grape per chime of the clock.  ",
    ])
    got = ns["new_year_paragraphs"](extract)
    assert got == [long_hit, "Many families eat grapes at midnight as part of the New Year celebrations, one grape per chime of the clock."]
    assert ns["new_year_paragraphs"](extract, max_chars=len(long_hit)) == [long_hit]
    assert ns["new_year_paragraphs"]("") == [] and ns["new_year_paragraphs"](None) == []


def make_fake_wikipedia(pages):
    """pages: {title: extract}. Returns get_json plus the list of calls made."""
    calls = []

    def get_json(params):
        calls.append(params)
        if params.get("list") == "search":
            q = params["srsearch"]
            hits = [t for t in pages if t.split()[0] in q or "traditions" in q]
            return {"query": {"search": [{"title": t} for t in hits[: params["srlimit"]]]}}
        title = params["titles"]
        return {"query": {"pages": {"1": {"title": title, "extract": pages.get(title, "")}}}}

    return get_json, calls


PARA = "Crowds gather at the waterfront for the midnight fireworks display that marks the New Year in {}."


def test_passage_scope_uses_whole_words_and_title(ns):
    scope = ns["passage_scope"]
    assert scope("Sydney", "Australia", "Sydney New Year's Eve", "Fireworks at the harbour.") == "city"
    assert scope("Rome", "Italy", "New Year", "Rome hosts a concert at the Circus Maximus.") == "city"
    assert scope("Rome", "Italy", "Google Chrome", "A browser released on New Year.") is None  # 'Chrome' is not 'Rome'
    assert scope("Kathmandu", "Nepal", "Nepali New Year", "In Nepal the new year begins in April.") == "country"
    assert scope("San Francisco", "United States", "Sydney New Year's Eve", "Fireworks in Australia.") is None


def test_page_titled_with_another_listed_city_is_dropped(ns):
    # The Sydney article mentions Melbourne in one paragraph, but it is still Sydney's article.
    para = "Fireworks over the harbour mark the New Year in Sydney, and similar displays happen in Melbourne and across Australia."

    def get_json(params):
        if params.get("list") == "search":
            return {"query": {"search": [{"title": "Sydney New Year's Eve"}]}}
        return {"query": {"pages": {"1": {"extract": para}}}}

    others = ["Sydney", "Melbourne", "Adelaide"]
    assert ns["fetch_city_passages"]("Melbourne", "Australia", get_json, other_cities=others) == []
    # without the other-cities list the old behaviour (accepting it) would apply, so the list matters
    assert len(ns["fetch_city_passages"]("Melbourne", "Australia", get_json)) >= 1
    # and Sydney itself still gets its own page
    got = ns["fetch_city_passages"]("Sydney", "Australia", get_json, other_cities=others)
    assert got and got[0]["scope"] == "city"


def test_text_about_another_city_is_not_labelled_with_this_city(ns):
    # Reproduces the real bug: searching San Francisco returned the Sydney article.
    sydney_page = PARA.format("Sydney")

    def get_json(params):
        if params.get("list") == "search":
            return {"query": {"search": [{"title": "Sydney New Year's Eve"}]}}
        return {"query": {"pages": {"1": {"extract": sydney_page}}}}

    assert ns["fetch_city_passages"]("San Francisco", "United States", get_json) == []


def test_city_text_wins_and_country_text_is_a_capped_fallback(ns):
    page = "\n".join([
        PARA.format("Berlin"),  # city-level
        "Germans traditionally celebrate the New Year with lead pouring and fireworks across the whole of Germany tonight.",
        "In Germany the New Year is also marked by the TV sketch Dinner for One, which is shown every year without fail.",
        "Across Germany the New Year brings champagne, lucky pigs and marzipan to nearly every household in the country.",
    ])
    get_json, _ = make_fake_wikipedia({"German traditions": page})
    got = ns["fetch_city_passages"]("Berlin", "Germany", get_json)
    assert [p["scope"] for p in got] == ["city", "country", "country"]  # country text capped at 2


def test_fetch_city_passages_collects_sources_and_urls(ns):
    pages = {"Sydney New Year's Eve": PARA.format("Sydney")}
    get_json, calls = make_fake_wikipedia(pages)
    got = ns["fetch_city_passages"]("Sydney", "Australia", get_json)
    assert len(got) == 1
    assert got[0]["source_title"] == "Sydney New Year's Eve" and got[0]["scope"] == "city"
    assert got[0]["source_url"] == "https://en.wikipedia.org/wiki/Sydney_New_Year%27s_Eve"
    assert "midnight fireworks" in got[0]["text"]


def test_fetch_city_passages_falls_back_to_country_and_stops_when_enough(ns):
    # City query finds nothing relevant; the country query finds a page.
    pages = {"Nepal traditions": PARA.format("Nepal")}
    get_json, calls = make_fake_wikipedia(pages)
    got = ns["fetch_city_passages"]("Kathmandu", "Nepal", get_json)
    assert [p["source_title"] for p in got] == ["Nepal traditions"]
    assert [p["scope"] for p in got] == ["country"]

    # Plenty of text from the first query: the second query is never sent.
    big = "\n".join(f"Paragraph {i}: the New Year celebration includes bells, lights and food shared among neighbours at midnight." for i in range(30))
    get_json, calls = make_fake_wikipedia({"Madrid New Year": big})
    ns["fetch_city_passages"]("Madrid", "Spain", get_json, enough_chars=500)
    assert sum(1 for c in calls if c.get("list") == "search") == 1


def test_fetch_city_passages_with_no_text_returns_empty(ns):
    get_json, _ = make_fake_wikipedia({})
    assert ns["fetch_city_passages"]("Nowhere", "Nonland", get_json) == []


def test_user_agent_rejects_placeholders(ns):
    for bad in ["", "REPLACE_ME", "you@example.com", "your-email-here", "no-at-sign"]:
        with pytest.raises(ValueError):
            ns["build_user_agent"](bad)
    assert ns["build_user_agent"]("me@realdomain.tld") == "midnight-chaser-capstone/0.1 (me@realdomain.tld)"


def test_vector_literal_and_connection_kwargs(ns):
    assert ns["vector_literal"]([0.5, -1.0]) == "[0.50000000,-1.00000000]"
    kw = ns["connection_kwargs"]("postgresql://u:p%40ss@host.example:5432/db1")
    assert kw["host"] == "host.example" and kw["port"] == 5432 and kw["database"] == "db1" and kw["user"] == "u"
    assert kw["password"] == "p@ss"  # URL-encoded %40 must reach Postgres as a plain @
    for bad in ["mysql://u:p@h/db", "not a url", "postgresql:///db"]:
        with pytest.raises(ValueError):
            ns["connection_kwargs"](bad)


def test_notebook_schema_matches_schema_file(ns):
    assert ns["SCHEMA_SQL"].strip() == SCHEMA.read_text().strip()


def test_schema_statements_split_cleanly_and_parse_as_postgres_sql(ns):
    statements = ns["split_sql"](SCHEMA.read_text())
    assert len(statements) == 10
    assert statements[0] == "CREATE EXTENSION IF NOT EXISTS vector"
    assert all(s.split()[0] in ("CREATE", "ALTER") for s in statements)
    pglast = pytest.importorskip("pglast")
    for s in statements:
        pglast.parse_sql(s)  # raises on a syntax error
    text = SCHEMA.read_text()
    for table in ("city_tradition_chunks", "midnight_decisions", "agent_actions"):
        assert f"CREATE TABLE IF NOT EXISTS {table}" in text
    assert "vector(384)" in text and "scope" in text
