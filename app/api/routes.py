import time
from pathlib import Path

from fastapi import APIRouter, HTTPException

from app.api.dependencies import embedding_service, rag_service, retriever, settings, vector_store
from app.ingestion import DocumentIngestionPipeline
from app.schemas.api import (
    HealthResponse,
    IngestRequest,
    IngestResponse,
    QueryRequest,
    QueryResponse,
    RetrieveRequest,
    RetrieveResponse,
    RetrievedChunkResponse,
)

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    current = settings()
    return HealthResponse(
        status="ok",
        app_name=current.app_name,
        collection_name=current.chroma_collection_name,
        vector_count=vector_store().count(),
    )


@router.post("/ingest", response_model=IngestResponse)
def ingest_documents(request: IngestRequest) -> IngestResponse:
    current = settings()
    data_dir = Path(request.data_dir) if request.data_dir else current.data_dir
    try:
        pipeline = DocumentIngestionPipeline(
            data_dir=data_dir,
            chunk_size=current.chunk_size,
            chunk_overlap=current.chunk_overlap,
        )
        result = pipeline.run()
        if result.chunks:
            vector_summary = vector_store().add_chunks(
                chunks=result.chunks,
                embedding_service=embedding_service(),
                batch_size=current.ingest_batch_size,
            )
        else:
            vector_summary = {
                "chunks_inserted": 0,
                "chunks_skipped": 0,
                "documents_skipped_as_duplicates": 0,
            }
        return IngestResponse(**result.model_dump(exclude={"chunks"}), **vector_summary)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Document ingestion failed") from exc


@router.post("/retrieve", response_model=RetrieveResponse)
def retrieve_chunks(request: RetrieveRequest) -> RetrieveResponse:
    current = settings()
    top_k = request.top_k or current.default_top_k
    where = request.filters.to_chroma_where() if request.filters else None
    started = time.perf_counter()
    try:
        chunks, _ = retriever().retrieve(request.query, top_k=top_k, where=where)
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Retrieval failed") from exc

    latency_ms = (time.perf_counter() - started) * 1000
    return RetrieveResponse(
        chunks=[
            RetrievedChunkResponse(
                text=chunk["text"],
                metadata=chunk["metadata"],
                score=chunk["score"],
            )
            for chunk in chunks
        ],
        retrieved_chunk_count=len(chunks),
        latency_ms=latency_ms,
    )


@router.post("/query", response_model=QueryResponse)
def query(request: QueryRequest) -> QueryResponse:
    current = settings()
    top_k = request.top_k or current.default_top_k
    where = request.filters.to_chroma_where() if request.filters else None
    try:
        result = rag_service().answer(request.question, top_k=top_k, where=where)
        return QueryResponse(**result)
    except Exception as exc:
        raise HTTPException(status_code=500, detail="RAG query failed") from exc
