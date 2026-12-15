
from functools import lru_cache
from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy import URL


class Settings(BaseSettings):
    """Central application settings."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Application
    app_env: str = "development"
    log_level: str = "INFO"

    # Ollama
    ollama_base_url: str = "http://localhost:11434"
    ollama_chat_model: str = "qwen3:4b"
    ollama_fallback_model: str = "qwen3:1.7b"
    ollama_embedding_model: str = "nomic-embed-text"

    ollama_temperature: float = Field(
        default=0.2,
        ge=0.0,
        le=2.0,
        allow_inf_nan=False,
    )
    ollama_num_predict: int = Field(default=1024, ge=1)
    ollama_timeout: float = Field(
        default=120.0,
        gt=0.0,
        allow_inf_nan=False,
    )

    # Embeddings
    embedding_batch_size: int = Field(default=32, ge=1)

    # PostgreSQL
    postgres_db: str = "rag_db"
    postgres_user: str = "rag_user"
    postgres_password: SecretStr = SecretStr("change_me")
    postgres_host: str = "localhost"
    postgres_port: int = Field(default=5432, ge=1, le=65535)

    # Retrieval
    retrieval_candidate_limit: int = Field(default=20, ge=1, le=100)
    retrieval_result_limit: int = Field(default=5, ge=1, le=100)
    retrieval_rrf_k: int = Field(default=60, ge=1)
    retrieval_vector_weight: float = Field(
        default=1.0,
        gt=0,
        allow_inf_nan=False,
    )
    retrieval_keyword_weight: float = Field(
        default=1.0,
        gt=0,
        allow_inf_nan=False,
    )

    @property
    def database_url(self) -> URL:
        """Build a SQLAlchemy URL for PostgreSQL using Psycopg 3."""

        return URL.create(
            drivername="postgresql+psycopg",
            username=self.postgres_user,
            password=self.postgres_password.get_secret_value(),
            host=self.postgres_host,
            port=self.postgres_port,
            database=self.postgres_db,
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached application settings instance."""

    return Settings()
