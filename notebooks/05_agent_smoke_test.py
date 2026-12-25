# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "2"
# dependencies = [
#   "sentence-transformers",
#   "pg8000",
#   "databricks-openai",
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
# MAGIC **Before running:** notebooks 03 and 04 have run, and the Environment side panel lists `sentence-transformers`, `pg8000`,
# MAGIC and `databricks-openai` (click **Apply**). Do not `%pip install` here: installing torch mid-session crashed the kernel before.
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

# COMMAND ----------

r = tools.search_traditions("New Year traditions", city="Edinburgh", top_k=3)
for p in r["passages"]:
    print(p["similarity"], p["source_title"], "\n", p["text"], "\n")

# COMMAND ----------


#import time
#for model in ["databricks-gpt-oss-120b", "databricks-gpt-oss-20b", #"databricks-meta-llama-3-3-70b-instruct"]:
 #   t = time.time()
 #   try:
  #      out = run_agent(client, tools, model, [{"role": "user", "content": "Which 3 cities have the best #midnight weather right now?"}])
   #     print(f"{model}: {time.time()-t:.1f}s, tools {[c['name'] for c in out['tool_calls']]}")
    #    print("  ", out["reply"][:200].replace("\n", " "))
    #except Exception as e:
     #   print(f"{model}: failed ({type(e).__name__}) {str(e)[:150]}")

# COMMAND ----------

import time
for i in range(5):
    t = time.time()
    try:
        r = client.chat.completions.create(model=LLM_ENDPOINT, messages=[{"role": "user", "content": "Reply with the single word OK"}], max_tokens=50)
        print(i, f"{time.time()-t:.1f}s", repr(r.choices[0].message.content)[:60])
    except Exception as e:
        print(i, f"{time.time()-t:.1f}s FAILED", type(e).__name__, str(e)[:200])
    time.sleep(2)

# COMMAND ----------

out = run_agent(client, tools, LLM_ENDPOINT, [{"role": "user", "content": "What are the New Year traditions in Edinburgh?"}])
for c in out["tool_calls"]:
    print("TOOL:", c["name"], c["arguments"])
    for p in c["result"].get("passages", []):
        print("  -", p["similarity"], p["source_title"], "|", p["text"], "\n")
print("ANSWER:\n", out["reply"])
