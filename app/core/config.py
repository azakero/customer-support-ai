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

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )

settings = Settings()