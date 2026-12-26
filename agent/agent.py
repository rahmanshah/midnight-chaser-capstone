"""The agent loop: send the conversation and the tool list to the model, run the tools it asks for, repeat.

The model is any OpenAI-compatible chat endpoint (on Databricks: a Foundation Model endpoint). The client is passed in,
so tests use a scripted fake and the app uses agent.llm.make_client().
"""
import json

from agent.prompt import system_prompt
from agent.tools import TOOL_SPECS

MAX_STEPS = 6                 # model calls per question: enough for a few tool rounds, then it must answer
MAX_TOOL_RESULT_CHARS = 6000  # keeps one huge result from filling the context
MAX_HISTORY_MESSAGES = 10
MAX_MESSAGE_CHARS = 2000


def extract_text(content):
    """Chat models return a string, or (some reasoning models) a list of blocks such as
    [{'type': 'reasoning', ...}, {'type': 'text', 'text': '...'}]. Keep only the visible text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") in ("text", "output_text") and isinstance(block.get("text"), str):
                parts.append(block["text"])
        return "".join(parts)
    return ""


def clean_history(messages):
    """Browser-supplied history: keep only plain user/assistant text, the last few messages, each capped."""
    out = []
    for m in messages or []:
        if not isinstance(m, dict) or m.get("role") not in ("user", "assistant"):
            continue
        text = m.get("content")
        if isinstance(text, str) and text.strip():
            out.append({"role": m["role"], "content": text.strip()[:MAX_MESSAGE_CHARS]})
    out = out[-MAX_HISTORY_MESSAGES:]
    while out and out[0]["role"] != "user":
        out.pop(0)
    return out


def _tool_result_text(result):
    text = json.dumps(result, default=str)
    if len(text) > MAX_TOOL_RESULT_CHARS:  # still valid JSON, so the model can read it
        text = json.dumps({"truncated": True, "partial_result": text[:MAX_TOOL_RESULT_CHARS]})
    return text


def _saved_note(calls):
    """What was written during this question, or None. Said even if the model then fails, so a save is never hidden."""
    saved = [c["result"] for c in calls if c["name"] == "record_decision" and c["result"].get("saved")]
    if not saved:
        return None
    what = ", ".join(f"{r['city']}: {r['decision'].replace('_', ' ')}" for r in saved)
    return f"Saved the decision ({what}). The model could not write its summary just now; see the Decision log."


def run_agent(client, tools, model, history, now=None, max_steps=MAX_STEPS):
    """history: list of {'role','content'} ending with the user's question.
    Returns {'reply': str, 'tool_calls': [{'name','arguments','result'}], 'steps': int}."""
    messages = [{"role": "system", "content": system_prompt(now)}] + clean_history(history)
    if len(messages) < 2 or messages[-1]["role"] != "user":
        return {"reply": "Ask me something about New Year's Eve midnight in one of the 64 cities.", "tool_calls": [], "steps": 0}
    calls = []
    for step in range(1, max_steps + 1):
        try:
            response = client.chat.completions.create(model=model, messages=messages, tools=TOOL_SPECS, temperature=0)
        except Exception as exc:
            if not _saved_note(calls):
                raise  # nothing was written: the caller reports the error
            print(f"[agent] model failed after a save: {type(exc).__name__}: {exc}", flush=True)
            return {"reply": _saved_note(calls), "tool_calls": calls, "steps": step}
        msg = response.choices[0].message
        tool_calls = getattr(msg, "tool_calls", None) or []
        if not tool_calls:
            reply = extract_text(msg.content).strip()
            return {"reply": reply or _saved_note(calls) or "I did not get an answer from the model. Please try again.", "tool_calls": calls, "steps": step}
        messages.append({
            "role": "assistant", "content": extract_text(msg.content),
            "tool_calls": [{"id": tc.id, "type": "function",
                            "function": {"name": tc.function.name, "arguments": tc.function.arguments or "{}"}} for tc in tool_calls],
        })
        for tc in tool_calls:
            result = tools.run(tc.function.name, tc.function.arguments or "{}")
            calls.append({"name": tc.function.name, "arguments": tc.function.arguments or "{}", "result": result})
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": _tool_result_text(result)})
    return {"reply": "I needed too many steps to answer that. Try a narrower question, for example about one city.",
            "tool_calls": calls, "steps": max_steps}
