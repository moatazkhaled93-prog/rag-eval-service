"""Runtime configuration, loaded from environment variables (or a .env file)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RAG_", env_file=".env", extra="ignore")

    # Storage
    chroma_dir: Path = Field(default=Path("./data/chroma"))
    collection: str = "documents"
    # Directory that /ingest is allowed to read from (prevents reading arbitrary paths).
    allowed_ingest_base: Path = Field(default=Path("./docs"))

    # Chunking (character based)
    chunk_size: int = 600
    chunk_overlap: int = 100

    # Embeddings: "local" (sentence-transformers), "openai", or "hash" (offline, tests only)
    embedding_provider: str = "local"
    local_embedding_model: str = "all-MiniLM-L6-v2"
    openai_embedding_model: str = "text-embedding-3-small"

    # Generation: "auto" | "extractive" | "ollama" | "openai"
    generation_provider: str = "auto"
    ollama_host: str = Field(default="http://localhost:11434", validation_alias="OLLAMA_HOST")
    ollama_model: str = "llama3.2"
    openai_api_key: str | None = Field(default=None, validation_alias="OPENAI_API_KEY")
    openai_chat_model: str = "gpt-4o-mini"
    # Seconds to wait when probing / calling remote generators.
    generation_timeout: float = 30.0

    # Retrieval
    default_top_k: int = 3
    max_top_k: int = 20


@lru_cache
def get_settings() -> Settings:
    return Settings()
