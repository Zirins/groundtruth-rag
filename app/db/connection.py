"""PostgreSQL + pgvector connection and schema initialization helpers."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

DEFAULT_DATABASE_URL = "postgresql://groundtruth:groundtruth_dev@localhost:5433/groundtruth"
SCHEMA_PATH = Path(__file__).resolve().parent / "schema.sql"


def get_database_url() -> str:
    """Return DATABASE_URL from environment or local docker-compose default."""
    return os.environ.get("DATABASE_URL", DEFAULT_DATABASE_URL)


def connect_db(database_url: str | None = None) -> Any:
    """Open a psycopg connection, ensuring pgvector extension is enabled and registered."""
    import psycopg
    from pgvector.psycopg import register_vector

    conn = psycopg.connect(database_url or get_database_url())
    with conn.cursor() as cur:
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
    conn.commit()
    register_vector(conn)
    return conn


def init_db(conn: Any) -> None:
    """Apply the idempotent pgvector schema init script."""
    schema_sql = SCHEMA_PATH.read_text(encoding="utf-8")
    with conn.cursor() as cur:
        cur.execute(schema_sql)
    conn.commit()
