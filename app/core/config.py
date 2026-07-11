from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = Field(default="cost-efficient-rag", alias="APP_NAME")
    app_env: str = Field(default="development", alias="APP_ENV")
    app_host: str = Field(default="0.0.0.0", alias="APP_HOST")
    app_port: int = Field(default=8000, alias="APP_PORT")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    data_dir: Path = Field(default=Path("./data"), alias="DATA_DIR")
    chunk_size: int = Field(default=800, alias="CHUNK_SIZE")
    chunk_overlap: int = Field(default=120, alias="CHUNK_OVERLAP")
    ingest_batch_size: int = Field(default=64, alias="INGEST_BATCH_SIZE")

    chroma_persist_dir: Path = Field(default=Path("./data/chroma"), alias="CHROMA_PERSIST_DIR")
    chroma_collection_name: str = Field(default="rag_documents", alias="CHROMA_COLLECTION_NAME")

    embedding_model_name: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2",
        alias="EMBEDDING_MODEL_NAME",
    )

    default_top_k: int = Field(default=5, alias="DEFAULT_TOP_K")
    min_relevance_score: float = Field(default=0.35, alias="MIN_RELEVANCE_SCORE")

    openai_api_key: str | None = Field(default=None, alias="OPENAI_API_KEY")
    generation_model: str = Field(default="gpt-4o-mini", alias="GENERATION_MODEL")
    max_context_chunks: int = Field(default=5, alias="MAX_CONTEXT_CHUNKS")

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @field_validator("chunk_size")
    @classmethod
    def validate_chunk_size(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("CHUNK_SIZE must be greater than 0")
        return value

    @field_validator("chunk_overlap")
    @classmethod
    def validate_chunk_overlap(cls, value: int) -> int:
        if value < 0:
            raise ValueError("CHUNK_OVERLAP must be greater than or equal to 0")
        return value

    @field_validator("default_top_k", "max_context_chunks", "ingest_batch_size")
    @classmethod
    def validate_positive_int(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("value must be greater than 0")
        return value

    @field_validator("min_relevance_score")
    @classmethod
    def validate_relevance_score(cls, value: float) -> float:
        if not 0 <= value <= 1:
            raise ValueError("MIN_RELEVANCE_SCORE must be between 0 and 1")
        return value

    def validate_chunk_settings(self) -> None:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")


def get_settings() -> Settings:
    settings = Settings()
    settings.validate_chunk_settings()
    return settings
