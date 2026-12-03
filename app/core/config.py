from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    APP_NAME: str = "Enterprise RAG Boilerplate"
    APP_ENV: Literal["development", "test", "staging", "production"] = "development"
    APP_HOST: str = "127.0.0.1"
    APP_PORT: int = Field(default=8000, ge=1, le=65535)
    API_KEY: str = ""
    CORS_ALLOWED_ORIGINS: str = "http://localhost:3000,http://localhost:8000"

    # Selection is explicit: keys alone never silently switch runtime modes.
    EMBEDDING_PROVIDER: Literal["local", "openai"] = "local"
    GENERATION_PROVIDER: Literal["extractive", "anthropic"] = "extractive"
    EMBEDDING_DIMENSIONS: int = Field(default=1536, ge=64, le=3072)
    EMBEDDING_MODEL: str = "text-embedding-3-small"
    ANTHROPIC_MODEL: str = "claude-sonnet-4-6"
    ANTHROPIC_API_KEY: str | None = None
    OPENAI_API_KEY: str | None = None
    PROVIDER_TIMEOUT_SECONDS: float = Field(default=30, gt=0, le=300)

    VECTOR_DB_TYPE: Literal["sqlite", "pgvector", "qdrant", "pinecone"] = "sqlite"
    SQLITE_PATH: str = ".data/rag.sqlite3"
    SQLITE_MAX_DOCUMENTS: int = Field(default=10000, ge=1, le=100000)
    DATABASE_URL: str = "postgresql+asyncpg://postgres:postgres@localhost:5432/rag_db"
    QDRANT_URL: str = "http://localhost:6333"
    QDRANT_API_KEY: str | None = None
    QDRANT_COLLECTION_NAME: str = "rag_documents"
    PINECONE_API_KEY: str | None = None
    PINECONE_INDEX_NAME: str = "rag-index"

    CHUNK_SIZE: int = Field(default=1000, ge=1, le=8192)
    CHUNK_OVERLAP: int = Field(default=200, ge=0)
    RETRIEVAL_MIN_SCORE: float = Field(default=0.05, ge=-1, le=1)
    RETRIEVAL_CANDIDATE_MULTIPLIER: int = Field(default=4, ge=1, le=10)
    MAX_CONTEXT_CHARS: int = Field(default=24000, ge=256, le=100000)
    PII_MASKING_ENABLED: bool = True

    @model_validator(mode="after")
    def validate_configuration(self):
        if self.CHUNK_OVERLAP >= self.CHUNK_SIZE:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")
        if self.APP_ENV in {"staging", "production"} and not self.API_KEY.strip():
            raise ValueError("API_KEY is required outside development/test")
        if self.EMBEDDING_PROVIDER == "openai" and not self.OPENAI_API_KEY:
            raise ValueError("OPENAI_API_KEY is required for openai embeddings")
        if self.GENERATION_PROVIDER == "anthropic" and not self.ANTHROPIC_API_KEY:
            raise ValueError("ANTHROPIC_API_KEY is required for anthropic generation")
        if self.VECTOR_DB_TYPE == "pinecone" and not self.PINECONE_API_KEY:
            raise ValueError("PINECONE_API_KEY is required for pinecone storage")
        if self.VECTOR_DB_TYPE == "pgvector" and self.EMBEDDING_DIMENSIONS != 1536:
            raise ValueError("The pgvector reference schema requires 1536 dimensions")
        return self

    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore", hide_input_in_errors=True
    )


settings = Settings()
