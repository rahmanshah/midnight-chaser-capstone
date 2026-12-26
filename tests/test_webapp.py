"""Tests for webapp/server.py: the real Flask routes on a real Postgres (TEST_PG_URL), with a fake language model."""
import json
from datetime import datetime, timezone
from types import SimpleNamespace as NS

import pytest

pytest.importorskip("flask")

from agent.tools import Tools  # noqa: E402
from webapp.server import CHAT_LIMIT_PER_MINUTE, create_app  # noqa: E402

TS = datetime(2026, 12, 25, 12, 0, tzinfo=timezone.utc)
LATEST_COLS = ("city, country, latitude, longitude, timezone, snapshot_id, snapshot_ts, risk_score, risk_band, main_driver, "
               "delta_vs_previous, midnight_temperature_c, midnight_precipitation_mm, midnight_cloud_cover_pct, "
               "midnight_wind_gusts_kmh, midnight_visibility_m, midnight_weather_code")


class FakeLLM:
    def __init__(self, *responses):
        self.responses, self.sent = list(responses), []
        self.chat = NS(completions=NS(create=self._create))

    def _create(self, **kw):
        self.sent.append(kw)
        return self.responses.pop(0)


def say(text):
    return NS(choices=[NS(message=NS(content=text, tool_calls=None))])


def call(name, args):
    return NS(choices=[NS(message=NS(content=None, tool_calls=[NS(id="c1", function=NS(name=name, arguments=json.dumps(args)))]))])


@pytest.fixture()
def seeded(pg_connect):
    conn = pg_connect()
    cur = conn.cursor()
    for city, country, lat, lon, score, band in [("Helsinki", "Finland", 60.17, 24.94, 48.7, "NO_GO"), ("Madrid", "Spain", 40.4, -3.7, 4.6, "GO"),
                                                 ("Lima", "Peru", -12.0, -77.0, 30.1, "BACKUP")]:
        cur.execute(f"INSERT INTO city_midnight_latest ({LATEST_COLS}) VALUES (%s,%s,%s,%s,'UTC','s1',%s,%s,%s,'wind',1.0,1.5,0.2,80,30,9000,3)",
                    (city, country, lat, lon, TS, score, band))
    cur.execute("INSERT INTO city_forecast_change (city, country, n_snapshots, first_score, latest_score, min_score, max_score, first_band, latest_band, "
                "score_change, score_swing, band_changed, rank_best_first) VALUES ('Helsinki','Finland',3,40,48.7,40,48.7,'BACKUP','NO_GO',8.7,8.7,true,3)")
    conn.commit()
    conn.close()
    return pg_connect


def make_client(seeded, llm=None):
    tools = Tools(seeded)
    app = create_app(tools=tools, llm_factory=(lambda: (llm, "fake-model")) if llm else None,
                     now=lambda: datetime(2026, 12, 25, 9, 0, tzinfo=timezone.utc))
    return app.test_client()


def test_page_and_health(seeded):
    c = make_client(seeded)
    assert c.get("/healthz").get_json() == {"ok": True}
    html = c.get("/").get_data(as_text=True)
    assert "Midnight Chaser" in html and "/static/app.js" in html and "not a calibrated forecast" in html
    assert c.get("/static/app.js").status_code == 200 and c.get("/static/style.css").status_code == 200
    land = c.get("/static/land.geo.json")  # the map background is self-hosted: no tile provider or API key
    assert land.status_code == 200 and b'"coordinates"' in land.data


def test_cities_endpoint_has_everything_the_map_and_table_need(seeded):
    d = make_client(seeded).get("/api/cities").get_json()
    assert d["counts"] == {"GO": 1, "BACKUP": 1, "NO_GO": 1} and d["snapshots"] == 3
    assert datetime.fromisoformat(d["latest_snapshot"]) == TS  # same instant, whatever zone the database reports it in
    helsinki = next(r for r in d["cities"] if r["city"] == "Helsinki")
    assert helsinki["latitude"] == 60.17 and helsinki["score_change"] == 8.7 and helsinki["risk_band"] == "NO_GO"
    assert [r["city"] for r in d["cities"]] == ["Madrid", "Lima", "Helsinki"]  # best first
    assert "calibrated" in d["note"]


def test_city_endpoint_404_for_unknown_and_handles_city_names_with_spaces(seeded):
    c = make_client(seeded)
    r = c.get("/api/city/Atlantis")
    assert r.status_code == 404 and r.get_json()["found"] is False
    assert c.get("/api/city/Hel%20sinki").status_code == 404


def test_city_detail_still_loads_when_tradition_search_is_unavailable(seeded):
    d = make_client(seeded).get("/api/city/helsinki").get_json()  # no embedding model configured in this test
    assert d["risk"]["city"] == "Helsinki" and d["change"]["n_snapshots"] == 3 and d["decisions"]["count"] == 0
    assert "error" in d["traditions"] and not d["traditions"].get("found")


def test_decision_form_saves_as_human_and_shows_in_the_log(seeded):
    c = make_client(seeded)
    r = c.post("/api/decision", json={"city": "Helsinki", "decision": "BACKUP", "reasoning": "Wind is too strong for the harbour stage.", "backup_plan": "Hall"})
    assert r.status_code == 200 and r.get_json()["saved"] and r.get_json()["override"] is True
    log = c.get("/api/decisions").get_json()["decisions"]
    assert len(log) == 1 and log[0]["decided_by"] == "human" and log[0]["backup_plan"] == "Hall" and log[0]["risk_band"] == "NO_GO"
    # the form cannot claim to be the agent either way: decided_by is set by the server
    c.post("/api/decision", json={"city": "Madrid", "decision": "GO", "reasoning": "Clear and calm, nothing to worry about.", "decided_by": "agent"})
    assert {d["decided_by"] for d in c.get("/api/decisions").get_json()["decisions"]} == {"human"}


@pytest.mark.parametrize("body", [{}, {"city": "Helsinki"}, {"city": "Helsinki", "decision": "MAYBE", "reasoning": "A long enough reasoning here."},
                                  {"city": "Helsinki", "decision": "GO", "reasoning": "short"}, {"city": "Nowhere", "decision": "GO", "reasoning": "A long enough reasoning here."}])
def test_bad_decisions_return_400_and_save_nothing(seeded, body):
    c = make_client(seeded)
    r = c.post("/api/decision", json=body)
    assert r.status_code == 400 and r.get_json()["saved"] is False
    assert c.get("/api/decisions").get_json()["decisions"] == []


def test_non_json_post_is_a_clean_400(seeded):
    r = make_client(seeded).post("/api/decision", data="not json", content_type="text/plain")
    assert r.status_code == 400


def test_chat_runs_the_agent_with_real_tools(seeded):
    llm = FakeLLM(call("get_city_risk", {"city": "madrid"}), say("Madrid is a GO with a score of 4.6."))
    c = make_client(seeded, llm)
    r = c.post("/api/chat", json={"messages": [{"role": "user", "content": "How is Madrid?"}]})
    d = r.get_json()
    assert r.status_code == 200 and d["reply"] == "Madrid is a GO with a score of 4.6."
    assert d["tools_used"] == [{"name": "get_city_risk", "arguments": '{"city": "madrid"}', "ok": True}]
    tool_msg = llm.sent[1]["messages"][-1]
    assert tool_msg["role"] == "tool" and json.loads(tool_msg["content"])["risk_score"] == 4.6


def test_chat_can_write_a_decision_through_the_agent(seeded):
    llm = FakeLLM(call("record_decision", {"city": "Helsinki", "decision": "BACKUP", "reasoning": "Gusts are above the fireworks limit, so plan indoors."}), say("Saved."))
    c = make_client(seeded, llm)
    d = c.post("/api/chat", json={"messages": [{"role": "user", "content": "Decide Helsinki"}]}).get_json()
    assert d["tools_used"][0]["name"] == "record_decision" and d["tools_used"][0]["ok"] is True
    saved = c.get("/api/decisions").get_json()["decisions"]
    assert saved[0]["decided_by"] == "agent" and saved[0]["city"] == "Helsinki"


def test_chat_survives_a_model_outage_without_leaking_details(seeded):
    class Down:
        chat = NS(completions=NS(create=lambda **kw: (_ for _ in ()).throw(RuntimeError("token abc123 expired"))))

    r = make_client(seeded, Down()).post("/api/chat", json={"messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 502 and "abc123" not in r.get_data(as_text=True) and "RuntimeError" in r.get_json()["error"]
    assert make_client(seeded).get("/api/cities").status_code == 200  # the rest of the page still works


def test_chat_is_rate_limited(seeded):
    llm = FakeLLM(*[say("ok") for _ in range(CHAT_LIMIT_PER_MINUTE + 1)])
    c = make_client(seeded, llm)
    codes = [c.post("/api/chat", json={"messages": [{"role": "user", "content": "hi"}]}).status_code for _ in range(CHAT_LIMIT_PER_MINUTE + 1)]
    assert codes[:CHAT_LIMIT_PER_MINUTE] == [200] * CHAT_LIMIT_PER_MINUTE and codes[-1] == 429


def test_empty_chat_does_not_call_the_model(seeded):
    llm = FakeLLM()
    r = make_client(seeded, llm).post("/api/chat", json={"messages": []})
    assert r.status_code == 200 and llm.sent == [] and "Ask me" in r.get_json()["reply"]


class SearchStub(Tools):
    """Tools whose tradition search returns fixed passages (pgvector is not in the test database)."""
    def search_traditions(self, query, city=None, top_k=3):
        return {"found": True, "count": 3, "passages": [
            {"city": "Edinburgh", "about": "the city itself", "source_title": "Edinburgh's Hogmanay", "source_url": "https://en.wikipedia.org/wiki/Edinburgh%27s_Hogmanay", "text": "a"},
            {"city": "Edinburgh", "about": "the city itself", "source_title": "Edinburgh's Hogmanay", "source_url": "https://en.wikipedia.org/wiki/Edinburgh%27s_Hogmanay", "text": "b"},
            {"city": "Rome", "about": "the country only, not this city specifically", "source_title": "Traditions of Italy", "source_url": "https://en.wikipedia.org/wiki/Traditions_of_Italy", "text": "c"}]}


def test_chat_returns_each_source_once_so_the_page_can_show_where_text_came_from(seeded):
    llm = FakeLLM(call("search_traditions", {"query": "fireworks", "city": "Edinburgh"}), say("Cannon fire at midnight."))
    app = create_app(tools=SearchStub(seeded), llm_factory=lambda: (llm, "m"))
    d = app.test_client().post("/api/chat", json={"messages": [{"role": "user", "content": "Edinburgh?"}]}).get_json()
    assert [s["title"] for s in d["sources"]] == ["Edinburgh's Hogmanay", "Traditions of Italy"]   # deduplicated by URL
    assert d["sources"][1]["about"].startswith("the country only")


def test_chat_without_search_has_no_sources(seeded):
    d = make_client(seeded, FakeLLM(say("Hello."))).post("/api/chat", json={"messages": [{"role": "user", "content": "hi"}]}).get_json()
    assert d["sources"] == []


def test_a_rate_limited_model_gives_a_clear_429_message(seeded):
    class Busy(Exception):
        status_code = 429

    class LimitedLLM:
        chat = NS(completions=NS(create=lambda **kw: (_ for _ in ()).throw(Busy("retry after 60 s"))))

    r = make_client(seeded, LimitedLLM()).post("/api/chat", json={"messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 429 and "busy" in r.get_json()["error"] and "retry after" not in r.get_data(as_text=True)
