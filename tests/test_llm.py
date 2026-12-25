"""agent/llm.py: the client comes from the databricks-openai package; the model name from LLM_ENDPOINT."""
import sys
import types

from agent import llm


def test_model_name_default_and_override(monkeypatch):
    monkeypatch.delenv("LLM_ENDPOINT", raising=False)
    assert llm.model_name() == "databricks-gpt-oss-120b"
    monkeypatch.setenv("LLM_ENDPOINT", "my-endpoint")
    assert llm.model_name() == "my-endpoint"


def test_make_client_prefers_the_databricks_openai_package(monkeypatch):
    fake = types.ModuleType("databricks_openai")
    fake.DatabricksOpenAI = lambda: "new-client"   # a plain string has no with_options: the client is returned as is
    monkeypatch.setitem(sys.modules, "databricks_openai", fake)
    assert llm.make_client() == "new-client"


def test_make_client_falls_back_to_the_old_call_when_the_package_is_missing(monkeypatch):
    monkeypatch.setitem(sys.modules, "databricks_openai", None)  # makes "import databricks_openai" raise ImportError
    sdk = types.ModuleType("databricks.sdk")
    sdk.WorkspaceClient = lambda: types.SimpleNamespace(serving_endpoints=types.SimpleNamespace(get_open_ai_client=lambda: "old-client"))
    pkg = types.ModuleType("databricks")
    pkg.sdk = sdk
    monkeypatch.setitem(sys.modules, "databricks", pkg)
    monkeypatch.setitem(sys.modules, "databricks.sdk", sdk)
    assert llm.make_client() == "old-client"


def test_client_is_configured_to_fail_fast_instead_of_sleeping_on_rate_limits(monkeypatch):
    class Client:
        def with_options(self, **kw):
            self.options = kw
            return self

    fake = types.ModuleType("databricks_openai")
    fake.DatabricksOpenAI = Client
    monkeypatch.setitem(sys.modules, "databricks_openai", fake)
    client = llm.make_client()
    assert client.options == {"max_retries": 0, "timeout": llm.TIMEOUT_SECONDS}


def test_rate_limit_detection():
    class RateLimitError(Exception):
        pass

    class Http(Exception):
        status_code = 429

    class Other(Exception):
        status_code = 500

    assert llm.is_rate_limited(RateLimitError()) and llm.is_rate_limited(Http())
    assert not llm.is_rate_limited(Other()) and not llm.is_rate_limited(ValueError("429"))
