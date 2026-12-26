# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "2"
# dependencies = [
#   "onnxruntime",
#   "tokenizers",
#   "huggingface-hub",
#   "pg8000",
#   "openai",
# ]
# ///
# MAGIC %md
# MAGIC # Midnight Chaser: agent smoke test (run this before deploying the app)
# MAGIC
# MAGIC Checks the whole chain the app uses, one link at a time, so a failure points at the broken link:
# MAGIC 1. the repo's `agent` package can be imported from this Git folder
# MAGIC 2. Lakebase answers the tools (risk lookup, ranking, forecast change)
# MAGIC 3. the embedding model and pgvector answer a tradition search
# MAGIC 4. the language model endpoint answers, and calls tools when it should
# MAGIC
# MAGIC **Before running:** notebooks 03 and 04 have run, and the Environment side panel lists `onnxruntime`, `tokenizers`,
# MAGIC `huggingface-hub`, `pg8000` and `openai` (click **Apply**).
# MAGIC
# MAGIC The decision-writing test is **off** by default because it adds a real row to the decision log. Set `WRITE_TEST = True` in the config cell to try it.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Config and imports

# COMMAND ----------

import json
import os
import sys

SECRET_SCOPE, SECRET_KEY = "midnight-chaser", "lakebase-url"
LLM_ENDPOINT = "databricks-gpt-oss-120b"   # the same name the app gets from its serving-endpoint resource
WRITE_TEST = False                         # True adds one real decision for Tokyo to the decision log

ROOT = os.path.abspath(os.path.join(os.getcwd(), ".."))   # the Git folder root; this notebook lives in notebooks/
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
assert os.path.exists(os.path.join(ROOT, "agent", "tools.py")), (
    f"Cannot find the agent package at {ROOT}/agent. Upload the agent/ folder to the Git folder root and run again.")

from agent.agent import run_agent
from agent.db import make_connect
from agent.embedding import embed
from agent.tools import Tools

connect = make_connect(os.environ.get("LAKEBASE_URL") or dbutils.secrets.get(scope=SECRET_SCOPE, key=SECRET_KEY))
tools = Tools(connect, embed=embed)
print("agent package imported from", ROOT)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Tools against Lakebase (no language model yet)

# COMMAND ----------

def show(label, value):
    print(f"\n--- {label}")
    print(json.dumps(value, indent=2, default=str)[:1500])


risk = tools.get_city_risk("Helsinki")
show("get_city_risk('Helsinki')", {k: risk.get(k) for k in ("found", "city", "risk_score", "risk_band", "main_driver", "snapshot_ts")})
assert risk["found"], "Helsinki not found: has notebook 04 run?"

best = tools.rank_cities("best", limit=3)
show("rank_cities('best', limit=3)", [(c["city"], c["risk_score"], c["risk_band"]) for c in best["cities"]])
assert best["count"] == 3

show("get_city_risk('Helsingi')  (a typo should give suggestions)", tools.get_city_risk("Helsingi"))
show("find_biggest_movers(3)", [(m["city"], m["score_change"]) for m in tools.find_biggest_movers(3)["movers"]])

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Tradition search (embedding model + pgvector)

# COMMAND ----------

hits = tools.search_traditions("a big public countdown party", city="Edinburgh", top_k=2)
show("search_traditions in Edinburgh", [(p["similarity"], p["about"], p["source_title"]) for p in hits.get("passages", [])] or hits)
assert hits.get("found"), "No tradition text for Edinburgh: has notebook 03 run?"

# The app embeds questions with ONNX Runtime, but notebook 03 stored the passages with sentence-transformers.
# Re-embed stored passages here: the two must agree (cosine similarity about 1.0).
conn = connect()
cur = conn.cursor()
cur.execute("SELECT chunk_text, embedding::text FROM city_tradition_chunks ORDER BY city, chunk_index LIMIT 5")
for text, stored in cur.fetchall():
    cosine = sum(a * b for a, b in zip(embed(text), json.loads(stored)))
    print(f"cosine {cosine:.5f}  {text[:60]}")
    assert cosine > 0.999, "ONNX embeddings differ from the stored ones: search results would be wrong"
conn.close()

nothing = tools.search_traditions("fireworks", city="Madrid")
show("search_traditions in Madrid (no relevant text expected)", {k: nothing.get(k) for k in ("found", "message")})

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. The language model and the agent loop

# COMMAND ----------

from agent.llm import make_client   # the same client the app uses

client = make_client()


def ask(question):
    out = run_agent(client, tools, LLM_ENDPOINT, [{"role": "user", "content": question}])
    print(f"\nQ: {question}\nTools used: {[c['name'] for c in out['tool_calls']]}  (model calls: {out['steps']})\nA: {out['reply']}")
    return out


out1 = ask("Which 3 cities have the best midnight weather right now, and what is their score?")
assert out1["tool_calls"], "The model answered without using a tool. Check the endpoint supports tool calling."

out2 = ask("How did Helsinki's forecast change since the first snapshot?")
out3 = ask("What are the New Year traditions in Edinburgh?")
out4 = ask("Tell me about the New Year traditions in Atlantis.")   # must say it cannot find that city, not invent anything

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Writing a decision (optional)

# COMMAND ----------

if WRITE_TEST:
    out5 = ask("Please decide Tokyo for me and save the decision with your reasoning.")
    assert any(c["name"] == "record_decision" and c["result"].get("saved") for c in out5["tool_calls"]), "No decision was saved"
    print("\nSaved. Latest decision for Tokyo:", tools.get_decision_history("Tokyo", limit=1)["decisions"])
else:
    print("Skipped: set WRITE_TEST = True in the config cell to test the write tool.")
