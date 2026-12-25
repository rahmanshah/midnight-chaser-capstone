"""Midnight Chaser: the Databricks App.

One process serves the page, a small JSON API and the agent. Everything reads and writes Lakebase through agent.tools,
so the page and the chat agent see exactly the same data. Run from the repo root:  python -m webapp.server
Databricks puts workspace sign-in in front of the app; there is no separate login here.
"""
import os
import threading
import time
from collections import deque
from datetime import datetime, timezone

from flask import Flask, jsonify, render_template, request

from agent.agent import run_agent
from agent.db import make_connect
from agent.llm import is_rate_limited, make_client, model_name
from agent.tools import DECISIONS, Tools

CHAT_LIMIT_PER_MINUTE = 20  # protects the Free Edition model quota from a runaway page


def _default_embed():
    """Load the embedding model once, in the background, so the server starts listening at once."""
    from agent import embedding
    threading.Thread(target=lambda: _safely(embedding.embed, "warm up"), daemon=True).start()
    return embedding.embed


def _safely(fn, *args):
    try:
        return fn(*args)
    except Exception as exc:  # the app must still run without search
        print(f"[startup] {type(exc).__name__}: {exc}", flush=True)


def _default_llm():
    return make_client(), model_name()


def create_app(tools=None, llm_factory=None, now=lambda: datetime.now(timezone.utc)):
    """llm_factory: zero-argument function returning (client, model_name). Called on the first chat only."""
    app = Flask(__name__)
    if tools is None:
        tools = Tools(make_connect(), embed=_default_embed())
    llm_state = {}
    chat_times = deque()

    def get_llm():
        if "client" not in llm_state:
            llm_state["client"], llm_state["model"] = (llm_factory or _default_llm)()
        return llm_state["client"], llm_state["model"]

    @app.get("/healthz")
    def healthz():
        return jsonify(ok=True)

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/api/cities")
    def cities():
        rows = tools.city_overview()
        counts = {b: sum(1 for r in rows if r["risk_band"] == b) for b in DECISIONS}
        return jsonify(cities=rows, counts=counts, snapshots=max((r["n_snapshots"] or 0 for r in rows), default=0),
                       latest_snapshot=max((r["snapshot_ts"] for r in rows), default=None),
                       note="Illustrative heuristic score (0 best, 100 worst), not a calibrated forecast.")

    @app.get("/api/city/<path:name>")
    def city(name):
        risk = tools.get_city_risk(name)
        if not risk.get("found"):
            return jsonify(risk), 404
        return jsonify(
            risk=risk,
            change=tools.get_forecast_change(risk["city"]),
            # through run() so a search problem (model still loading, table missing) shows as "no text", not a 500
            traditions=tools.run("search_traditions", {"query": "New Year's Eve celebration at midnight", "city": risk["city"], "top_k": 2}),
            decisions=tools.get_decision_history(risk["city"], limit=5),
        )

    @app.get("/api/decisions")
    def decisions():
        return jsonify(decisions=tools.recent_decisions(50))

    @app.post("/api/decision")
    def decision():
        body = request.get_json(silent=True) or {}
        result = tools.record_decision(body.get("city"), body.get("decision"), body.get("reasoning"),
                                       backup_plan=(body.get("backup_plan") or None), decided_by="human")
        return jsonify(result), (200 if result.get("saved") else 400)

    @app.post("/api/chat")
    def chat():
        t = time.monotonic()
        while chat_times and t - chat_times[0] > 60:
            chat_times.popleft()
        if len(chat_times) >= CHAT_LIMIT_PER_MINUTE:
            return jsonify(error="Too many questions in the last minute. Wait a moment and try again."), 429
        chat_times.append(t)
        body = request.get_json(silent=True) or {}
        try:
            client, name = get_llm()
            out = run_agent(client, tools, name, body.get("messages"), now=now())
        except Exception as exc:
            print(f"[chat] {type(exc).__name__}: {exc}", flush=True)
            if is_rate_limited(exc):
                return jsonify(error="The free model endpoint is busy right now (rate limit). Wait a minute and ask again."), 429
            return jsonify(error=f"The assistant could not answer right now ({type(exc).__name__}). The rest of the page still works."), 502
        sources, seen = [], set()
        for c in out["tool_calls"]:
            for p in (c["result"].get("passages") or []) if isinstance(c["result"], dict) else []:
                if p.get("source_url") not in seen:
                    seen.add(p.get("source_url"))
                    sources.append({"title": p.get("source_title"), "url": p.get("source_url"), "about": p.get("about")})
        return jsonify(reply=out["reply"], sources=sources,
                       tools_used=[{"name": c["name"], "arguments": c["arguments"], "ok": "error" not in c["result"]} for c in out["tool_calls"]])

    return app


if __name__ == "__main__":
    create_app().run(host="0.0.0.0", port=int(os.environ.get("DATABRICKS_APP_PORT", "8000")))
