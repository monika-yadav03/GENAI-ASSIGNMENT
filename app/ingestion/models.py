from pydantic import BaseModel, Field


class ChunkMetadata(BaseModel):
    document_id: str
    filename: str
    page_number: int = Field(ge=1)
    chunk_id: str
    source: str
    file_hash: str


class DocumentChunk(BaseModel):
    text: str
    metadata: ChunkMetadata


class IngestionResult(BaseModel):
    files_discovered: int
    files_processed: int
    files_skipped: int
    pages_processed: int
    chunks_created: int
    chunks: list[DocumentChunk]
