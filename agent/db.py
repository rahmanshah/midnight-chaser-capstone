"""Lakebase (Postgres) connection helpers shared by the agent tools and the app.

pg8000 takes keyword arguments, not a postgresql:// URL, so the URL is split here.
The URL comes from the LAKEBASE_URL environment variable (in a Databricks App it is filled from a secret
resource with valueFrom). Never log the URL: it holds a password.
"""
import os
import ssl
from urllib.parse import unquote, urlparse


def connection_kwargs(conn_str):
    p = urlparse(conn_str)
    if p.scheme not in ("postgresql", "postgres") or not p.hostname:
        raise ValueError("Lakebase URL must look like postgresql://user:password@host:5432/dbname")
    return dict(user=unquote(p.username or ""), password=unquote(p.password or ""), host=p.hostname,
                port=p.port or 5432, database=p.path.lstrip("/"))


def make_connect(conn_str=None, require_ssl=None):
    """Return a zero-argument function that opens a new connection.

    TLS is on for any host except localhost (Lakebase needs it; a local test database usually has none).
    """
    conn_str = conn_str or os.environ.get("LAKEBASE_URL")
    if not conn_str:
        raise RuntimeError("LAKEBASE_URL is not set")
    kwargs = connection_kwargs(conn_str)
    if require_ssl is None:
        require_ssl = kwargs["host"] not in ("localhost", "127.0.0.1", "::1")

    def connect():
        import pg8000.dbapi as pg8000
        extra = {"ssl_context": ssl.create_default_context()} if require_ssl else {}
        return pg8000.connect(timeout=20, **extra, **kwargs)

    return connect


def split_sql(script):
    """Split a plain SQL script (no function bodies) into statements, dropping -- comments."""
    lines = [ln for ln in script.splitlines() if not ln.strip().startswith("--")]
    return [part.strip() for part in "\n".join(lines).split(";") if part.strip()]


def vector_literal(values):
    """pg8000 has no pgvector adapter: send the text form and cast with ::vector in SQL."""
    return "[" + ",".join(f"{v:.8f}" for v in values) + "]"
