import sys
from logging.config import fileConfig
from pathlib import Path

from alembic import context
from sqlalchemy import create_engine, pool

# Make backend/ importable no matter where alembic is run from
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

import database.models  # noqa: E402,F401  (registers all tables on Base.metadata)
from database.checkpointer import LANGGRAPH_TABLES  # noqa: E402
from database.sql_db import Base  # noqa: E402
from my_init import settings  # noqa: E402

config = context.config

# Only set up logging when run from the alembic CLI, not when called from the app
if config.config_file_name is not None and config.attributes.get("configure_logger", True):
    fileConfig(config.config_file_name)

# The URL comes from .env (PostgreSQL if SQL_HOST is set, otherwise local SQLite)
db_url = settings.sql_url
target_metadata = Base.metadata
is_sqlite = db_url.startswith("sqlite")


def include_object(obj, name, type_, reflected, compare_to):
    """Skip LangGraph's checkpoint tables (and their indexes): the checkpointer manages them,
    so autogenerate must not create a migration that drops them."""
    table_name = name if type_ == "table" else getattr(getattr(obj, "table", None), "name", None)
    return table_name not in LANGGRAPH_TABLES


def run_migrations_offline() -> None:
    """Generate SQL without a database connection (`alembic upgrade head --sql`)."""
    context.configure(
        url=db_url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        render_as_batch=is_sqlite,
        include_object=include_object,
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """Run migrations against the live database."""
    connectable = create_engine(db_url, poolclass=pool.NullPool)
    with connectable.connect() as connection:
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
            # SQLite can't ALTER most things; batch mode rebuilds the table instead
            render_as_batch=is_sqlite,
            include_object=include_object,
        )
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
