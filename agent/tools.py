"""Tools the Midnight Chaser agent can call.

Read tools (never change anything): get_city_risk, rank_cities, get_forecast_change, find_biggest_movers,
search_traditions, get_decision_history.
Write tool (the only one): record_decision. It copies the score, band and snapshot from the database itself,
so the model cannot invent them, and every call is logged in agent_actions.

Every tool returns a plain dict that can be turned into JSON. A tool never raises to the model: problems come
back as {"error": ...} or {"found": False, ...} so the model can tell the person what is missing.

The risk score is an illustrative heuristic, not a calibrated forecast. The tools say so in their output.
"""
import difflib
import json
import uuid
from datetime import date, datetime
from decimal import Decimal

from agent.db import vector_literal

DECISIONS = ("GO", "BACKUP", "NO_GO")
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
MIN_SIMILARITY = 0.40        # below this a passage is treated as "no relevant text"
MIN_REASON_CHARS = 25        # a decision needs a real reason, not "ok"
MAX_LIMIT = 25

RISK_COLUMNS = (
    "city, country, timezone, snapshot_id, snapshot_ts, risk_score, risk_band, main_driver, delta_vs_previous, "
    "midnight_temperature_c, midnight_precipitation_mm, midnight_cloud_cover_pct, midnight_wind_gusts_kmh, "
    "midnight_visibility_m, midnight_weather_code"
)
CHANGE_COLUMNS = (
    "city, country, n_snapshots, first_snapshot_ts, latest_snapshot_ts, first_score, latest_score, min_score, "
    "max_score, first_band, latest_band, latest_driver, score_change, score_swing, band_changed, rank_best_first"
)

SCORE_NOTE = "Illustrative heuristic score (0 best, 100 worst), not a calibrated forecast. GO below 25, NO_GO from 45."


def _clean(value):
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, uuid.UUID):
        return str(value)
    return value


def _clean_row(row):
    return {k: _clean(v) for k, v in row.items()}


class Tools:
    """connect: zero-argument function returning a pg8000 connection. embed: text -> 384-dim list of floats."""

    def __init__(self, connect, embed=None):
        self._connect = connect
        self._embed = embed

    # ---- small database helpers -------------------------------------------------------------------------

    def _query(self, sql, params=()):
        conn = self._connect()
        try:
            cur = conn.cursor()
            cur.execute(sql, params)
            names = [d[0] for d in cur.description]
            rows = [_clean_row(dict(zip(names, r))) for r in cur.fetchall()]
            cur.close()
            return rows
        finally:
            conn.close()

    def _all_cities(self):
        return [r["city"] for r in self._query("SELECT city FROM city_midnight_latest ORDER BY city")]

    def _not_found(self, city):
        known = self._all_cities()
        return {
            "found": False,
            "message": f"No city called {city!r} is tracked. Use a name exactly as listed.",
            "did_you_mean": difflib.get_close_matches(str(city), known, n=3, cutoff=0.5),
            "tracked_city_count": len(known),
        }

    # ---- read tools --------------------------------------------------------------------------------------

    def get_city_risk(self, city):
        """Latest midnight risk for one city: score, band, main driver and the midnight weather."""
        rows = self._query(f"SELECT {RISK_COLUMNS} FROM city_midnight_latest WHERE lower(city) = lower(%s)", (str(city),))
        if not rows:
            return self._not_found(city)
        return {"found": True, "note": SCORE_NOTE, **rows[0]}

    def rank_cities(self, order="best", band=None, limit=10):
        """Cities sorted by latest midnight risk. order 'best' = lowest risk first, 'worst' = highest first."""
        if order not in ("best", "worst"):
            return {"error": "order must be 'best' or 'worst'"}
        if band is not None and band not in DECISIONS:
            return {"error": f"band must be one of {list(DECISIONS)} or omitted"}
        try:
            limit = max(1, min(int(limit), MAX_LIMIT))
        except (TypeError, ValueError):
            return {"error": "limit must be a whole number"}
        direction = "ASC" if order == "best" else "DESC"
        where, params = ("WHERE risk_band = %s", (band,)) if band else ("", ())
        rows = self._query(
            f"SELECT city, country, risk_score, risk_band, main_driver, delta_vs_previous, snapshot_ts "
            f"FROM city_midnight_latest {where} ORDER BY risk_score {direction}, city LIMIT {limit}", params)
        return {"note": SCORE_NOTE, "order": order, "band": band, "count": len(rows), "cities": rows}

    def get_forecast_change(self, city):
        """How one city's midnight risk moved between the first and the latest forecast snapshot."""
        rows = self._query(f"SELECT {CHANGE_COLUMNS} FROM city_forecast_change WHERE lower(city) = lower(%s)", (str(city),))
        if not rows:
            return self._not_found(city)
        row = rows[0]
        if row["n_snapshots"] < 2:
            row["note"] = "Only one snapshot so far, so there is no change to report yet."
        return {"found": True, **row}

    def find_biggest_movers(self, limit=5):
        """Cities whose midnight score moved most (up or down) since the first snapshot. Needs 2+ snapshots."""
        try:
            limit = max(1, min(int(limit), MAX_LIMIT))
        except (TypeError, ValueError):
            return {"error": "limit must be a whole number"}
        rows = self._query(
            f"SELECT {CHANGE_COLUMNS} FROM city_forecast_change WHERE n_snapshots >= 2 "
            f"ORDER BY abs(score_change) DESC, city LIMIT {limit}")
        out = {"count": len(rows), "movers": rows}
        if not rows:
            out["note"] = "No city has two snapshots yet, so there is nothing to compare."
        return out

    def search_traditions(self, query, city=None, top_k=3):
        """Semantic search over Wikipedia text about New Year traditions. Each hit says whether it is about the
        city itself or only about its country, and carries the source for attribution."""
        if not str(query or "").strip():
            return {"error": "query must not be empty"}
        if self._embed is None:
            return {"error": "search is not available: no embedding model is configured"}
        try:
            top_k = max(1, min(int(top_k), 8))
        except (TypeError, ValueError):
            return {"error": "top_k must be a whole number"}
        qvec = vector_literal(self._embed(str(query)))
        city_filter, params = "", [qvec, MODEL_NAME]
        if city:
            city_filter = "AND lower(city) = lower(%s)"
            params.append(str(city))
        params += [qvec, top_k]
        rows = self._query(
            f"SELECT city, country, scope, source_title, source_url, chunk_text, "
            f"1 - (embedding <=> %s::vector) AS similarity FROM city_tradition_chunks "
            f"WHERE model_name = %s {city_filter} ORDER BY embedding <=> %s::vector LIMIT %s", tuple(params))
        hits = []
        for r in rows:
            if r["similarity"] < MIN_SIMILARITY:
                continue
            hits.append({
                "city": r["city"], "country": r["country"],
                "about": "the city itself" if r["scope"] == "city" else "the country only, not this city specifically",
                "source_title": r["source_title"], "source_url": r["source_url"],
                "license": "Wikipedia, CC BY-SA 4.0",
                "similarity": round(r["similarity"], 3), "text": r["chunk_text"],
            })
        if not hits:
            return {"found": False, "message": "No passage was relevant enough. Say that no tradition text was found. "
                                               "Do not make up traditions.", "city": city}
        return {"found": True, "count": len(hits),
                "instruction": "Use only the facts in these passages. Add nothing from memory and cite the source title.",
                "passages": hits}

    def get_decision_history(self, city, limit=5):
        """Past recorded decisions for one city, newest first."""
        try:
            limit = max(1, min(int(limit), MAX_LIMIT))
        except (TypeError, ValueError):
            return {"error": "limit must be a whole number"}
        rows = self._query(
            f"SELECT id, city, decision, risk_score, risk_band, reasoning, backup_plan, decided_by, is_superseded, created_at "
            f"FROM midnight_decisions WHERE lower(city) = lower(%s) ORDER BY created_at DESC LIMIT {limit}", (str(city),))
        return {"city": city, "count": len(rows), "decisions": rows}

    # ---- used by the web page only (not offered to the model) -------------------------------------------

    def city_overview(self):
        """Every tracked city with coordinates, latest risk and score change, for the map and the table."""
        return self._query(
            "SELECT l.city, l.country, l.latitude, l.longitude, l.timezone, l.risk_score, l.risk_band, l.main_driver, "
            "l.delta_vs_previous, l.snapshot_ts, c.score_change, c.n_snapshots "
            "FROM city_midnight_latest l LEFT JOIN city_forecast_change c USING (city) ORDER BY l.risk_score, l.city")

    def recent_decisions(self, limit=50):
        return self._query(
            "SELECT id, city, decision, risk_score, risk_band, reasoning, backup_plan, decided_by, is_superseded, created_at "
            f"FROM midnight_decisions ORDER BY created_at DESC LIMIT {max(1, min(int(limit), 200))}")

    # ---- the write tool ----------------------------------------------------------------------------------

    def record_decision(self, city, decision, reasoning, backup_plan=None, decided_by="agent"):
        """Save a GO / BACKUP / NO_GO decision for one city, with the reason. The score, band and snapshot are
        taken from the latest data, not from the caller. An earlier decision for the same city is marked superseded.
        decision may differ from the band (an override); the reasoning must then explain why."""
        args = {"city": city, "decision": decision, "reasoning": reasoning, "backup_plan": backup_plan}
        decision = str(decision or "").strip().upper()
        reasoning = str(reasoning or "").strip()
        if decision not in DECISIONS:
            return self._refuse(args, f"decision must be one of {list(DECISIONS)}")
        if decided_by not in ("agent", "human"):
            return self._refuse(args, "decided_by must be 'agent' or 'human'")
        if len(reasoning) < MIN_REASON_CHARS:
            return self._refuse(args, f"reasoning is required (at least {MIN_REASON_CHARS} characters): say why")

        latest = self._query("SELECT city, country, snapshot_id, risk_score, risk_band FROM city_midnight_latest "
                             "WHERE lower(city) = lower(%s)", (str(city),))
        if not latest:
            return self._refuse(args, "unknown city", extra=self._not_found(city))
        row = latest[0]

        conn = self._connect()
        try:
            cur = conn.cursor()
            cur.execute("UPDATE midnight_decisions SET is_superseded = true WHERE lower(city) = lower(%s) AND NOT is_superseded",
                        (row["city"],))
            superseded = cur.rowcount
            cur.execute(
                "INSERT INTO midnight_decisions (city, country, snapshot_id, risk_score, risk_band, decision, reasoning, "
                "backup_plan, decided_by) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s) RETURNING id, created_at",
                (row["city"], row["country"], row["snapshot_id"], row["risk_score"], row["risk_band"], decision,
                 reasoning, backup_plan, decided_by))
            new_id, created_at = cur.fetchone()
            result = {
                "saved": True, "id": str(new_id), "city": row["city"], "decision": decision,
                "risk_score": row["risk_score"], "risk_band": row["risk_band"], "snapshot_id": row["snapshot_id"],
                "override": decision != row["risk_band"], "superseded_previous": superseded,
                "created_at": _clean(created_at),
            }
            cur.execute("INSERT INTO agent_actions (tool_name, tool_input, tool_output, status) VALUES (%s, %s::jsonb, %s::jsonb, 'success')",
                        ("record_decision", json.dumps(args, default=str), json.dumps(result, default=str)))
            conn.commit()
            cur.close()
            return result
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _refuse(self, args, message, extra=None):
        """Nothing is saved to midnight_decisions; the refusal itself is logged so it can be audited."""
        result = {"saved": False, "error": message, **(extra or {})}
        try:
            conn = self._connect()
            try:
                cur = conn.cursor()
                cur.execute("INSERT INTO agent_actions (tool_name, tool_input, tool_output, status) VALUES (%s, %s::jsonb, %s::jsonb, 'error')",
                            ("record_decision", json.dumps(args, default=str), json.dumps(result, default=str)))
                conn.commit()
                cur.close()
            finally:
                conn.close()
        except Exception:  # logging a refusal must never hide the refusal
            pass
        return result

    # ---- dispatch ----------------------------------------------------------------------------------------

    def run(self, name, arguments):
        """Call a tool by name with a dict (or JSON string) of arguments. Never raises."""
        registry = {
            "get_city_risk": self.get_city_risk, "rank_cities": self.rank_cities,
            "get_forecast_change": self.get_forecast_change, "find_biggest_movers": self.find_biggest_movers,
            "search_traditions": self.search_traditions, "get_decision_history": self.get_decision_history,
            "record_decision": self.record_decision,
        }
        if name not in registry:
            return {"error": f"unknown tool {name!r}", "available_tools": sorted(registry)}
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments or "{}")
            except json.JSONDecodeError:
                return {"error": "arguments were not valid JSON"}
        if not isinstance(arguments, dict):
            return {"error": "arguments must be an object"}
        arguments.pop("decided_by", None)  # the model may not claim to be a human
        try:
            return registry[name](**arguments)
        except TypeError as exc:
            return {"error": f"bad arguments for {name}: {exc}"}
        except Exception as exc:  # database down, etc.: tell the model, do not crash the chat
            print(f"[tool] {name} failed: {type(exc).__name__}: {exc}", flush=True)  # full cause goes to the app's log only
            return {"error": f"{name} failed: {type(exc).__name__}"}


def _fn(name, description, properties=None, required=()):
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties or {}, "required": list(required)}}}


_CITY = {"type": "string", "description": "City name exactly as returned by rank_cities, for example 'Helsinki'. Never guess a name."}

TOOL_SPECS = [
    _fn("get_city_risk", "READ. Latest New Year midnight risk for one city: score, band (GO/BACKUP/NO_GO), main driver and the "
        "forecast weather at local midnight. Use this before saying anything about a city's weather.", {"city": _CITY}, ["city"]),
    _fn("rank_cities", "READ. List cities sorted by latest midnight risk. order 'best' = lowest risk first, 'worst' = highest first. "
        "Optionally keep only one band.",
        {"order": {"type": "string", "enum": ["best", "worst"]}, "band": {"type": "string", "enum": list(DECISIONS)},
         "limit": {"type": "integer", "description": "1 to 25, default 10"}}),
    _fn("get_forecast_change", "READ. How one city's midnight score moved between the first and latest forecast snapshot.", {"city": _CITY}, ["city"]),
    _fn("find_biggest_movers", "READ. Cities whose midnight score changed most since the first snapshot.",
        {"limit": {"type": "integer", "description": "1 to 25, default 5"}}),
    _fn("search_traditions", "READ. Search Wikipedia text about New Year traditions. Pass city to look only at one city. "
        "Results say whether the text is about the city or only its country, and give the source. If nothing relevant "
        "is found, say so; never invent traditions.",
        {"query": {"type": "string", "description": "What to look for, e.g. 'fireworks over the harbour'"}, "city": _CITY,
         "top_k": {"type": "integer", "description": "1 to 8, default 3"}}, ["query"]),
    _fn("get_decision_history", "READ. Earlier saved decisions for one city, newest first.", {"city": _CITY}, ["city"]),
    _fn("record_decision", "WRITE. Save a GO / BACKUP / NO_GO decision for one city with the reason. Only call this when the person "
        "asks you to decide or to save a decision. The score and band are filled in from the data. If you choose a "
        "decision that differs from the band, the reasoning must explain why.",
        {"city": _CITY, "decision": {"type": "string", "enum": list(DECISIONS)},
         "reasoning": {"type": "string", "description": "At least one full sentence: why this decision"},
         "backup_plan": {"type": "string", "description": "Optional: what to do if the weather turns, e.g. move indoors"}},
        ["city", "decision", "reasoning"]),
]
