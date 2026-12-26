"""agent/llm.py against a small local HTTP server that stands in for the model endpoint."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace

import pytest

from agent import llm

pytest.importorskip("openai")


def test_model_name_default_and_override(monkeypatch):
    monkeypatch.delenv("LLM_ENDPOINT", raising=False)
    assert llm.model_name() == "databricks-gpt-oss-120b"
    monkeypatch.setenv("LLM_ENDPOINT", "my-endpoint")
    assert llm.model_name() == "my-endpoint"


@pytest.fixture()
def endpoint():
    seen, status = [], [200]

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append((self.path, self.headers["Authorization"], body))
            reply = json.dumps({"id": "x", "object": "chat.completion", "created": 0, "model": "m", "choices": [
                {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "OK"}}]}).encode()
            self.send_response(status[0])
            self.send_header("Content-Type", "application/json")
            self.send_header("Retry-After", "60")
            self.send_header("Content-Length", str(len(reply)))
            self.end_headers()
            self.wfile.write(reply)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}", seen, status
    server.shutdown()


def config(host):
    tokens = iter(["first", "second"])
    return SimpleNamespace(host=host + "/", authenticate=lambda: {"Authorization": f"Bearer {next(tokens)}"})


def ask(client):
    return client.chat.completions.create(model="m", messages=[{"role": "user", "content": "hi"}])


def test_requests_go_to_serving_endpoints_with_fresh_credentials_each_time(endpoint, monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    host, seen, _ = endpoint
    client = llm.make_client(config(host))
    assert ask(client).choices[0].message.content == "OK"
    ask(client)
    assert [s[0] for s in seen] == ["/serving-endpoints/chat/completions"] * 2
    assert [s[1] for s in seen] == ["Bearer first", "Bearer second"]  # not cached: an expired token is replaced


def test_a_rate_limit_fails_at_once_instead_of_sleeping(endpoint, monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    host, seen, status = endpoint
    status[0] = 429
    with pytest.raises(Exception) as err:
        ask(llm.make_client(config(host)))
    assert llm.is_rate_limited(err.value) and len(seen) == 1


def test_rate_limit_detection():
    class RateLimitError(Exception):
        pass

    class Other(Exception):
        status_code = 500

    assert llm.is_rate_limited(RateLimitError())
    assert not llm.is_rate_limited(Other()) and not llm.is_rate_limited(ValueError("429"))
