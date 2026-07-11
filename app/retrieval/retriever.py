import logging
import time
from collections.abc import Callable
from typing import Any

from app.services.embedding_service import EmbeddingService
from app.services.vector_store import ChromaVectorStore

logger = logging.getLogger(__name__)


class Retriever:
    def __init__(
        self,
        vector_store: ChromaVectorStore,
        embedding_service_factory: Callable[[], EmbeddingService],
        min_relevance_score: float,
    ) -> None:
        self.vector_store = vector_store
        self.embedding_service_factory = embedding_service_factory
        self.min_relevance_score = min_relevance_score

    def retrieve(
        self,
        query: str,
        top_k: int,
        where: dict[str, Any] | None = None,
    ) -> tuple[list[dict[str, Any]], float]:
        started = time.perf_counter()
        if self.vector_store.count() == 0:
            latency_ms = (time.perf_counter() - started) * 1000
            logger.info(
                "retrieval_completed latency_ms=%.2f retrieved_chunk_count=0",
                latency_ms,
            )
            return [], latency_ms

        query_embedding = self.embedding_service_factory().embed_query(query)
        chunks = self.vector_store.query(query_embedding=query_embedding, top_k=top_k, where=where)
        relevant_chunks = [
            chunk for chunk in chunks if chunk["score"] >= self.min_relevance_score
        ]
        latency_ms = (time.perf_counter() - started) * 1000
        logger.info(
            "retrieval_completed latency_ms=%.2f retrieved_chunk_count=%s",
            latency_ms,
            len(relevant_chunks),
        )
        return relevant_chunks, latency_ms
