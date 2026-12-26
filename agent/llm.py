"""LLM client and model name. In a Databricks App the app's own service principal signs the calls
(default authentication, no token to store). The service principal needs CAN_QUERY on the endpoint:
add the serving endpoint as an App resource."""
import os

DEFAULT_ENDPOINT = "databricks-gpt-oss-120b"
TIMEOUT_SECONDS = 60.0


def model_name():
    return os.environ.get("LLM_ENDPOINT", DEFAULT_ENDPOINT)


def make_client(config=None):
    """An OpenAI client pointed at Databricks model serving. Every request is signed with the Databricks SDK's current
    credentials, so tokens that expire are refreshed. (The databricks-openai package does the same, but its dependency
    tree made the App install time out.)

    Retries are off on purpose: when the free endpoint is rate limited it replies "retry after 60 seconds", and the OpenAI
    library would silently sleep that long, so the chat looked frozen. Failing fast lets the page say what happened."""
    import httpx2
    from openai import DefaultHttpxClient, OpenAI

    if config is None:
        from databricks.sdk.core import Config
        config = Config()

    class DatabricksAuth(httpx2.Auth):
        def auth_flow(self, request):
            request.headers.update(config.authenticate())
            yield request

    return OpenAI(base_url=config.host.rstrip("/") + "/serving-endpoints", api_key="unused",
                  http_client=DefaultHttpxClient(auth=DatabricksAuth()), max_retries=0, timeout=TIMEOUT_SECONDS)


def is_rate_limited(exc):
    return getattr(exc, "status_code", None) == 429 or type(exc).__name__ == "RateLimitError"
