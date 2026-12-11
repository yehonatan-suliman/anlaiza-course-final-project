"""LangGraph checkpointer in the app's SQL database (same rule as sql_db.py).

Saves paused graphs (e.g. an order waiting for the customer's "yes") so they survive a restart.
SQLite -> AsyncSqliteSaver on the same .db file; PostgreSQL -> AsyncPostgresSaver.
The saver creates and manages its own tables (not Alembic: see LANGGRAPH_TABLES in migrations/env.py).
"""
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from langgraph.checkpoint.base import BaseCheckpointSaver

from my_init import settings

# Tables the savers create; Alembic must ignore them
LANGGRAPH_TABLES = {"checkpoints", "writes", "checkpoint_blobs", "checkpoint_writes", "checkpoint_migrations"}


@asynccontextmanager
async def open_checkpointer() -> AsyncIterator[BaseCheckpointSaver]:
    """Open the saver for the configured database and create its tables if missing."""
    url = settings.sql_url
    if url.startswith("sqlite"):
        from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

        async with AsyncSqliteSaver.from_conn_string(url.removeprefix("sqlite:///")) as saver:
            await saver.setup()
            yield saver
    else:
        from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

        # psycopg wants a plain postgresql:// URL, without SQLAlchemy's "+psycopg" driver part
        conn = url.replace("postgresql+psycopg://", "postgresql://", 1)
        async with AsyncPostgresSaver.from_conn_string(conn) as saver:
            await saver.setup()
            yield saver
