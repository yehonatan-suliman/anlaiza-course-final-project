"""Settings loaded from .env and validated with Pydantic, shared by the whole backend."""
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).parent
ROOT_DIR = BACKEND_DIR.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=BACKEND_DIR / ".env", extra="ignore")

    discord_token: str | None = None
    # ChromaDB: the chroma server (e.g. chroma:8000 in Docker); if CHROMA_HOST is empty, the local
    # folder DB_PATH is used instead
    chroma_host: str | None = None
    chroma_port: int = 8000
    db_path: str = "./chroma_db"
    embedding_model: str = "nomic-embed-text"
    llm_model: str = "qwen3:4b-instruct"
    ollama_base_url: str = "http://localhost:11434"
    reference_pdf: Path = Path("./data/docs/store_info.pdf")
    chunking_api_url: str = "http://127.0.0.1:8001"  # chunking_api/main.py: PDF -> chunks
    # MCP server over HTTP (e.g. http://mcp:8002/mcp in Docker). Empty: started as a subprocess (stdio)
    mcp_url: str | None = None

    # SQL database: if SQL_HOST is empty, a local SQLite file is used instead
    sql_host: str | None = None
    sql_port: int = 5432
    sql_user: str = "postgres"
    sql_password: str = ""
    sql_db_name: str = "store"
    sqlite_path: Path = ROOT_DIR / "store.db"

    # Redis: the active interaction (graph run) of each customer (database/interaction_store.py)
    redis_url: str = "redis://localhost:6379/0"
    redis_interaction_ttl: int = 24 * 3600  # seconds until an abandoned interaction is forgotten

    @property
    def sql_url(self) -> str:
        if self.sql_host:
            return (
                f"postgresql+psycopg://{self.sql_user}:{self.sql_password}"
                f"@{self.sql_host}:{self.sql_port}/{self.sql_db_name}"
            )
        return f"sqlite:///{self.sqlite_path}"


settings = Settings()
