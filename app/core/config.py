from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str
    app_version: str
    app_env: str
    debug: bool
    database_url: str
    pinecone_api_key: str
    pinecone_index_name: str
    pinecone_similarity_threshold: float = 0.60

    # When set, write endpoints require the `X-API-Key` header.
    # Empty in local development; required when APP_ENV=production.
    api_key: str = ""

    # CORS: comma-separated origins, e.g. "http://localhost:5173,https://app.vercel.app"
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"

    # RAG / LLM
    llm_provider: str = "ollama"  # "ollama" (local) or "groq" (hosted)
    ollama_model: str = "qwen2.5:3b"
    groq_api_key: str | None = None
    groq_model: str = "llama-3.1-8b-instant"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )

    @model_validator(mode="after")
    def require_api_key_in_production(self) -> "Settings":
        if self.app_env.lower() in {"production", "prod"} and not self.api_key:
            raise ValueError("API_KEY must be set when APP_ENV=production")
        return self

    @property
    def sqlalchemy_database_url(self) -> str:
        """Normalize Postgres URLs for SQLAlchemy + psycopg v3.

        Neon/Heroku-style URLs may start with ``postgres://`` or
        ``postgresql://``; SQLAlchemy needs ``postgresql+psycopg://`` when
        using psycopg v3.
        """
        url = self.database_url
        if url.startswith("postgres://"):
            return url.replace("postgres://", "postgresql+psycopg://", 1)
        if url.startswith("postgresql://"):
            return url.replace("postgresql://", "postgresql+psycopg://", 1)
        return url

    @property
    def cors_origins_list(self) -> list[str]:
        return [
            origin.strip()
            for origin in self.cors_origins.split(",")
            if origin.strip()
        ]


settings = Settings()