"""LLM client and model name. In a Databricks App the app's own service principal signs the calls
(default authentication, no token to store). The service principal needs CAN_QUERY on the endpoint:
add the serving endpoint as an App resource."""
import os

DEFAULT_ENDPOINT = "databricks-gpt-oss-120b"
TIMEOUT_SECONDS = 60.0


def model_name():
    return os.environ.get("LLM_ENDPOINT", DEFAULT_ENDPOINT)


def make_client():
    """An OpenAI-compatible client for Databricks model serving. Uses the databricks-openai package
    (WorkspaceClient().serving_endpoints.get_open_ai_client() is deprecated and needs extra packages).

    Retries are off on purpose: when the free endpoint is rate limited it replies "retry after 60 seconds", and the OpenAI
    library would silently sleep that long, so the chat looked frozen. Failing fast lets the page say what happened."""
    try:
        from databricks_openai import DatabricksOpenAI
    except ImportError:  # older environment: fall back to the deprecated call
        from databricks.sdk import WorkspaceClient
        client = WorkspaceClient().serving_endpoints.get_open_ai_client()
    else:
        client = DatabricksOpenAI()
    try:
        return client.with_options(max_retries=0, timeout=TIMEOUT_SECONDS)
    except AttributeError:
        return client


def is_rate_limited(exc):
    return getattr(exc, "status_code", None) == 429 or type(exc).__name__ == "RateLimitError"
