"""
Centralized application settings using pydantic-settings.

Why this pattern:
- Single source of truth for all configuration (no scattered os.environ calls)
- Type-validated at startup — the app fails fast with a clear error if a
  required env var is missing or malformed, rather than failing deep inside
  some unrelated function at request time.
- Easy to mock/override in tests by instantiating Settings(...) directly.
"""

from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # --- App metadata ---
    app_name: str = "DocQA-RAG"
    environment: str = "development"  # development | staging | production
    debug: bool = True

    # --- LLM / embeddings provider ---
    # "openai" or "ollama" — keeps the provider swappable without touching
    # business logic elsewhere in the app.
    llm_provider: str = "openai"
    openai_api_key: str | None = None
    llm_model_name: str = "gpt-4o-mini"
    embedding_model_name: str = "text-embedding-3-small"

    # Local fallback (used if llm_provider == "ollama", no API cost)
    ollama_base_url: str = "http://localhost:11434"
    ollama_model_name: str = "llama3"

    # --- Vector store ---
    vector_store_dir: str = "./chroma_db"
    collection_name: str = "documents"

    # --- Chunking ---
    chunk_size: int = 1000
    chunk_overlap: int = 150

    # --- Retrieval ---
    retrieval_top_k: int = 4

    # --- Auth / JWT ---
    jwt_secret_key: str = "CHANGE_ME_IN_PRODUCTION"
    jwt_algorithm: str = "HS256"
    access_token_expire_minutes: int = 60

    # --- Redis (caching + rate limiting) ---
    redis_url: str = "redis://localhost:6379/0"
    cache_ttl_seconds: int = 3600

    # --- Rate limiting (token bucket) ---
    rate_limit_requests_per_minute: int = 20
    rate_limit_burst: int = 5

    # --- File upload ---
    max_upload_size_mb: int = 25
    allowed_extensions: tuple[str, ...] = (".pdf", ".txt", ".md", ".docx")

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    """
    Cached settings accessor.

    Using lru_cache means Settings() is only constructed once per process
    (env parsing + validation happens a single time), and every part of the
    app that calls get_settings() shares the same instance. FastAPI's
    dependency injection can call this directly: `Depends(get_settings)`.
    """
    return Settings()