"""SQL connection: PostgreSQL when SQL_HOST is set in .env, otherwise a local SQLite file."""
from collections.abc import Iterator

from sqlalchemy import create_engine, text
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from my_init import ROOT_DIR, settings

is_sqlite = settings.sql_url.startswith("sqlite")

engine = create_engine(
    settings.sql_url,
    # SQLite connections may be used from the bot's worker threads
    connect_args={"check_same_thread": False} if is_sqlite else {},
    pool_pre_ping=not is_sqlite,
)

SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


class Base(DeclarativeBase):
    """Base class for all table models."""


def init_db() -> None:
    """Check the connection and apply all pending migrations (the SQLite file is created if needed)."""
    from alembic import command
    from alembic.config import Config

    with engine.connect() as conn:
        conn.execute(text("SELECT 1"))
    print(f"Connected to {'local SQLite' if is_sqlite else 'PostgreSQL'} database")

    config = Config(str(ROOT_DIR / "alembic.ini"))
    config.set_main_option("script_location", str(ROOT_DIR / "migrations"))
    config.attributes["configure_logger"] = False  # keep uvicorn's logging as is
    command.upgrade(config, "head")


def get_session() -> Iterator[Session]:
    """FastAPI dependency: `session: Session = Depends(get_session)`."""
    with SessionLocal() as session:
        yield session
