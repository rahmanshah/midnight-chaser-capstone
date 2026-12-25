"""Tests for agent/tools.py. Run against a real Postgres when TEST_PG_URL is set (see conftest.py)."""
import inspect
import json
from datetime import datetime, timezone

import pytest

from agent.prompt import system_prompt
from agent.tools import DECISIONS, MIN_SIMILARITY, TOOL_SPECS, Tools

TS = datetime(2026, 12, 25, 12, 0, tzinfo=timezone.utc)

LATEST_COLS = ("city, country, latitude, longitude, timezone, snapshot_id, snapshot_ts, risk_score, risk_band, main_driver, "
               "delta_vs_previous, midnight_temperature_c, midnight_precipitation_mm, midnight_cloud_cover_pct, "
               "midnight_wind_gusts_kmh, midnight_visibility_m, midnight_weather_code")
CITIES = [  # city, country, score, band, driver
    ("Helsinki", "Finland", 48.7, "NO_GO", "wind"),
    ("Madrid", "Spain", 4.6, "GO", "none"),
    ("Tokyo", "Japan", 49.2, "NO_GO", "rain"),
    ("Lima", "Peru", 30.1, "BACKUP", "cloud"),
    ("Sydney", "Australia", 12.0, "GO", "cloud"),
]


@pytest.fixture()
def tools(pg_connect):
    conn = pg_connect()
    cur = conn.cursor()
    for city, country, score, band, driver in CITIES:
        cur.execute(f"INSERT INTO city_midnight_latest ({LATEST_COLS}) VALUES (%s,%s,0,0,'UTC','snap-1',%s,%s,%s,%s,%s,1.5,0.2,80,30,9000,3)",
                    (city, country, TS, score, band, driver, 1.0))
    for city, country, first, latest, n in [("Helsinki", "Finland", 40.0, 48.7, 3), ("Madrid", "Spain", 9.0, 4.6, 3),
                                            ("Tokyo", "Japan", 49.2, 49.2, 1), ("Lima", "Peru", 30.1, 31.0, 2)]:
        cur.execute("INSERT INTO city_forecast_change (city, country, n_snapshots, first_score, latest_score, min_score, max_score, "
                    "first_band, latest_band, score_change, score_swing, band_changed, rank_best_first) "
                    "VALUES (%s,%s,%s,%s,%s,%s,%s,'BACKUP','NO_GO',%s,%s,true,1)",
                    (city, country, n, first, latest, min(first, latest), max(first, latest), round(latest - first, 1),
                     abs(round(latest - first, 1))))
    conn.commit()
    conn.close()
    return Tools(pg_connect)


def fetch(pg_connect, sql):
    """Run a query on a fresh connection and always close it (an open connection would block the next test's reset)."""
    conn = pg_connect()
    try:
        cur = conn.cursor()
        cur.execute(sql)
        rows = [list(r) for r in cur.fetchall()]
        cur.close()
        return rows
    finally:
        conn.close()


def count(pg_connect, table, where="true"):
    return fetch(pg_connect, f"SELECT count(*) FROM {table} WHERE {where}")[0][0]


# ---- reads -------------------------------------------------------------------------------------------------

def test_get_city_risk_is_case_insensitive_and_carries_the_caveat(tools):
    r = tools.get_city_risk("hELSINKI")
    assert r["found"] and r["city"] == "Helsinki" and r["risk_score"] == 48.7 and r["risk_band"] == "NO_GO"
    assert "not a calibrated forecast" in r["note"]
    json.dumps(r)  # must be JSON-safe (timestamps, numbers)


def test_unknown_city_suggests_names_and_does_not_guess(tools):
    r = tools.get_city_risk("Helsingi")
    assert r["found"] is False and "Helsinki" in r["did_you_mean"] and r["tracked_city_count"] == 5
    assert tools.get_city_risk("Atlantis")["did_you_mean"] == []


def test_rank_cities_best_worst_and_band_filter(tools):
    best = tools.rank_cities("best", limit=3)
    assert [c["city"] for c in best["cities"]] == ["Madrid", "Sydney", "Lima"]
    worst = tools.rank_cities("worst", limit=2)
    assert [c["city"] for c in worst["cities"]] == ["Tokyo", "Helsinki"]
    no_go = tools.rank_cities("best", band="NO_GO")
    assert {c["city"] for c in no_go["cities"]} == {"Helsinki", "Tokyo"} and no_go["count"] == 2


def test_rank_cities_clamps_and_rejects_bad_input(tools):
    assert tools.rank_cities(limit=1000)["count"] == 5            # clamped to 25, only 5 exist
    assert tools.rank_cities(limit=0)["count"] == 1               # clamped up to 1
    assert "error" in tools.rank_cities(order="sideways")
    assert "error" in tools.rank_cities(band="MAYBE")
    assert "error" in tools.rank_cities(limit="many")
    # a hostile band/limit value must never reach the SQL text
    assert "error" in tools.rank_cities(band="GO'; DROP TABLE city_midnight_latest;--")
    assert tools.rank_cities()["count"] == 5


def test_forecast_change_and_single_snapshot_note(tools):
    h = tools.get_forecast_change("Helsinki")
    assert h["found"] and h["score_change"] == 8.7 and h["n_snapshots"] == 3 and "note" not in h
    t = tools.get_forecast_change("Tokyo")
    assert t["n_snapshots"] == 1 and "no change to report" in t["note"]
    assert tools.get_forecast_change("Nowhere")["found"] is False


def test_biggest_movers_orders_by_size_and_skips_single_snapshots(tools):
    r = tools.find_biggest_movers(limit=5)
    assert [m["city"] for m in r["movers"]] == ["Helsinki", "Madrid", "Lima"]  # Tokyo has 1 snapshot
    assert tools.find_biggest_movers(limit=1)["count"] == 1


# ---- the write tool ----------------------------------------------------------------------------------------

def test_record_decision_copies_score_and_band_from_the_data(tools, pg_connect):
    r = tools.record_decision("helsinki", "backup", "Gusts are above the limit for fireworks, so move the stage indoors.",
                              backup_plan="Use the harbour hall")
    assert r["saved"] and r["city"] == "Helsinki" and r["decision"] == "BACKUP"
    assert r["risk_score"] == 48.7 and r["risk_band"] == "NO_GO" and r["snapshot_id"] == "snap-1"
    assert r["override"] is True and r["superseded_previous"] == 0
    assert fetch(pg_connect, "SELECT city, risk_score, risk_band, decision, backup_plan, decided_by, is_superseded "
                             "FROM midnight_decisions") == [["Helsinki", 48.7, "NO_GO", "BACKUP", "Use the harbour hall", "agent", False]]
    assert fetch(pg_connect, "SELECT tool_name, status, tool_input->>'city' FROM agent_actions") == [
        ["record_decision", "success", "helsinki"]]


def test_a_decision_that_matches_the_band_is_not_an_override(tools):
    r = tools.record_decision("Madrid", "GO", "Clear and calm at midnight, no reason to change plans.")
    assert r["saved"] and r["override"] is False


def test_new_decision_supersedes_the_old_one(tools, pg_connect):
    tools.record_decision("Madrid", "GO", "First look: clear and calm at midnight.")
    r2 = tools.record_decision("Madrid", "BACKUP", "A front arrived in the latest snapshot, so prepare a plan B.")
    assert r2["superseded_previous"] == 1
    assert count(pg_connect, "midnight_decisions", "NOT is_superseded") == 1
    hist = tools.get_decision_history("Madrid")
    assert hist["count"] == 2 and hist["decisions"][0]["decision"] == "BACKUP" and hist["decisions"][0]["is_superseded"] is False
    json.dumps(hist)


@pytest.mark.parametrize("args,fragment", [
    (dict(city="Madrid", decision="MAYBE", reasoning="Long enough reasoning text here."), "decision must be one of"),
    (dict(city="Madrid", decision="GO", reasoning="ok"), "reasoning is required"),
    (dict(city="Madrid", decision="GO", reasoning="   "), "reasoning is required"),
    (dict(city="Atlantis", decision="GO", reasoning="Long enough reasoning text here."), "unknown city"),
])
def test_refusals_save_nothing_but_are_logged(tools, pg_connect, args, fragment):
    r = tools.record_decision(**args)
    assert r["saved"] is False and fragment in r["error"]
    assert count(pg_connect, "midnight_decisions") == 0
    assert count(pg_connect, "agent_actions", "status = 'error'") == 1


def test_unknown_city_refusal_offers_suggestions(tools):
    r = tools.record_decision("Madrdi", "GO", "Long enough reasoning text here.")
    assert r["saved"] is False and "Madrid" in r["did_you_mean"]


def test_the_model_cannot_claim_to_be_a_human(tools, pg_connect):
    out = tools.run("record_decision", {"city": "Lima", "decision": "GO", "decided_by": "human",
                                        "reasoning": "Looks fine to me, nothing in the forecast worries me."})
    assert out["saved"] is True
    assert fetch(pg_connect, "SELECT decided_by FROM midnight_decisions") == [["agent"]]
    # but application code (the app's own button) can record a human decision directly
    assert tools.record_decision("Lima", "NO_GO", "I am the organiser and I say no.", decided_by="human")["saved"]


def test_a_failed_write_rolls_back_everything(pg_connect, tools):
    """If the log insert fails, the decision must not be saved either (one transaction)."""
    conn = pg_connect()
    cur = conn.cursor()
    cur.execute("ALTER TABLE agent_actions ADD CONSTRAINT never CHECK (false)")
    conn.commit()
    conn.close()
    out = tools.run("record_decision", {"city": "Madrid", "decision": "GO", "reasoning": "Clear and calm, so go ahead outdoors."})
    assert "error" in out
    assert count(pg_connect, "midnight_decisions") == 0


# ---- dispatch and specs (no database needed) ---------------------------------------------------------------

class Boom:
    def __call__(self):
        raise ConnectionError("db down, password=hunter2")


def test_run_never_raises_and_does_not_leak_details():
    t = Tools(Boom())
    out = t.run("get_city_risk", {"city": "Madrid"})
    assert out == {"error": "get_city_risk failed: ConnectionError"} and "hunter2" not in json.dumps(out)


def test_run_handles_bad_calls():
    t = Tools(Boom())
    assert "unknown tool" in t.run("drop_everything", {})["error"]
    assert "valid JSON" in t.run("get_city_risk", "{not json")["error"]
    assert "must be an object" in t.run("get_city_risk", "[1]")["error"]
    assert "bad arguments" in t.run("get_city_risk", {"town": "Madrid"})["error"]


def test_specs_match_the_methods():
    names = [s["function"]["name"] for s in TOOL_SPECS]
    assert len(names) == len(set(names)) == 7
    writes = [s["function"]["name"] for s in TOOL_SPECS if s["function"]["description"].startswith("WRITE")]
    assert writes == ["record_decision"]  # exactly one write tool, clearly labelled
    for spec in TOOL_SPECS:
        fn = spec["function"]
        sig = inspect.signature(getattr(Tools, fn["name"]))
        params = set(sig.parameters) - {"self"}
        declared = set(fn["parameters"]["properties"])
        assert declared <= params, (fn["name"], declared - params)
        assert "decided_by" not in declared
        required = set(fn["parameters"]["required"])
        assert required == {p for p in params if sig.parameters[p].default is inspect.Parameter.empty}, fn["name"]
    decision_enum = next(s for s in TOOL_SPECS if s["function"]["name"] == "record_decision")["function"]["parameters"]["properties"]["decision"]["enum"]
    assert tuple(decision_enum) == DECISIONS


def test_system_prompt_has_the_date_and_the_honesty_rules():
    p = system_prompt(datetime(2026, 12, 25, 9, 0, tzinfo=timezone.utc))
    assert "Friday 25 December 2026" in p
    assert "never invent a tradition" in p and "from your own" in p and "knowledge" in p and "(source:" in p and "not a calibrated forecast" in p and "only when the person asks" in p


# ---- vector search, with a stub connection (pgvector is not in the test database) ---------------------------

class StubCursor:
    def __init__(self, log, rows):
        self.log, self.rows = log, rows
        self.description = [(n,) for n in ("city", "country", "scope", "source_title", "source_url", "chunk_text", "similarity")]

    def execute(self, sql, params=()):
        self.log.append((sql, params))

    def fetchall(self):
        return self.rows

    def close(self):
        pass


class StubConn:
    def __init__(self, log, rows):
        self.log, self.rows = log, rows

    def cursor(self):
        return StubCursor(self.log, self.rows)

    def close(self):
        pass


def stub_tools(rows, log):
    return Tools(lambda: StubConn(log, rows), embed=lambda text: [0.5, -0.25] + [0.0] * 382)


ROWS = [
    ["Edinburgh", "United Kingdom", "city", "Edinburgh's Hogmanay", "https://en.wikipedia.org/wiki/Edinburgh%27s_Hogmanay", "Street party text.", 0.49],
    ["Rome", "Italy", "country", "Traditions of Italy", "https://en.wikipedia.org/wiki/Traditions_of_Italy", "Lentils at midnight.", 0.43],
    ["Lima", "Peru", "city", "Peru", "https://example.org/peru", "Barely related.", 0.20],
]


def test_search_keeps_relevant_hits_labels_scope_and_attribution():
    log = []
    r = stub_tools(ROWS, log).search_traditions("a big public countdown party", top_k=3)
    assert r["found"] and [p["city"] for p in r["passages"]] == ["Edinburgh", "Rome"]  # the 0.20 hit is dropped
    assert "Add nothing from memory" in r["instruction"]
    assert r["passages"][0]["about"] == "the city itself"
    assert r["passages"][1]["about"].startswith("the country only")
    assert all(p["license"] == "Wikipedia, CC BY-SA 4.0" and p["source_url"].startswith("https://") for p in r["passages"])
    assert MIN_SIMILARITY == 0.40
    sql, params = log[0]
    assert "<=>" in sql and "city_tradition_chunks" in sql and "lower(city)" not in sql
    assert params[0].startswith("[0.50000000,-0.25000000") and params[-1] == 3


def test_search_for_one_city_filters_in_sql():
    log = []
    stub_tools(ROWS, log).search_traditions("fireworks", city="Edinburgh")
    sql, params = log[0]
    assert "lower(city) = lower(%s)" in sql and "Edinburgh" in params


def test_search_with_nothing_relevant_says_so_instead_of_guessing():
    r = stub_tools([ROWS[2]], []).search_traditions("fireworks", city="Lima")
    assert r["found"] is False and "Do not make up traditions" in r["message"]


def test_search_input_checks():
    assert "error" in stub_tools(ROWS, []).search_traditions("   ")
    assert "error" in Tools(lambda: None).search_traditions("fireworks")  # no embedder configured
    assert "error" in stub_tools(ROWS, []).search_traditions("x", top_k="lots")


def test_search_sql_is_valid_postgres_syntax():
    pglast = pytest.importorskip("pglast")
    log = []
    stub_tools(ROWS, log).search_traditions("fireworks", city="Edinburgh")
    pglast.parse_sql(log[0][0].replace("%s", "$1"))
