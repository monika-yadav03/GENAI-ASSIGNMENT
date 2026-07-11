from typing import Any

from pydantic import BaseModel, Field


class MetadataFilter(BaseModel):
    document_id: str | None = None
    filename: str | None = None
    page_number: int | None = Field(default=None, ge=1)
    source: str | None = None

    def to_chroma_where(self) -> dict[str, Any] | None:
        filters: list[dict[str, Any]] = []
        for key, value in self.model_dump(exclude_none=True).items():
            filters.append({key: {"$eq": value}})

        if not filters:
            return None
        if len(filters) == 1:
            return filters[0]
        return {"$and": filters}


class IngestRequest(BaseModel):
    data_dir: str | None = None


class IngestResponse(BaseModel):
    files_discovered: int
    files_processed: int
    files_skipped: int
    pages_processed: int
    chunks_created: int
    chunks_inserted: int
    chunks_skipped: int
    documents_skipped_as_duplicates: int


class Citation(BaseModel):
    document_id: str
    filename: str
    page_number: int
    chunk_id: str
    source: str
    score: float


class QueryRequest(BaseModel):
    question: str = Field(min_length=1)
    top_k: int | None = Field(default=None, ge=1, le=20)
    filters: MetadataFilter | None = None


class QueryResponse(BaseModel):
    answer: str
    citations: list[Citation]
    retrieved_chunk_count: int
    latency_ms: float
    token_usage: dict[str, int]


class RetrievedChunkResponse(BaseModel):
    text: str
    metadata: dict[str, Any]
    score: float


class RetrieveRequest(BaseModel):
    query: str = Field(min_length=1)
    top_k: int | None = Field(default=None, ge=1, le=20)
    filters: MetadataFilter | None = None


class RetrieveResponse(BaseModel):
    chunks: list[RetrievedChunkResponse]
    retrieved_chunk_count: int
    latency_ms: float


class HealthResponse(BaseModel):
    status: str
    app_name: str
    collection_name: str
    vector_count: int
