"""Settings loaded from .env and validated with Pydantic, shared by the whole backend."""
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=BACKEND_DIR / ".env", extra="ignore")

    discord_token: str | None = None
    db_path: str = "./chroma_db"
    embedding_model: str = "nomic-embed-text"
    llm_model: str = "qwen3:4b-instruct"
    ollama_base_url: str = "http://localhost:11434"
    reference_pdf: Path = Path("./data/docs/store_info.pdf")


settings = Settings()
