"""LLM client and model name. In a Databricks App the app's own service principal signs the calls
(WorkspaceClient() with no arguments), so there is no token to store. The service principal needs CAN_QUERY on the endpoint:
add the serving endpoint as an App resource."""
import os

DEFAULT_ENDPOINT = "databricks-gpt-oss-120b"


def model_name():
    return os.environ.get("LLM_ENDPOINT", DEFAULT_ENDPOINT)


def make_client():
    from databricks.sdk import WorkspaceClient
    return WorkspaceClient().serving_endpoints.get_open_ai_client()
