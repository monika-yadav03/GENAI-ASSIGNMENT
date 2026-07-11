import logging
import time
from typing import Any

from app.retrieval.retriever import Retriever
from app.schemas.api import Citation
from app.services.generation_service import AnswerGenerator

logger = logging.getLogger(__name__)


class RAGService:
    def __init__(
        self,
        retriever: Retriever,
        answer_generator: AnswerGenerator,
        max_context_chunks: int,
    ) -> None:
        self.retriever = retriever
        self.answer_generator = answer_generator
        self.max_context_chunks = max_context_chunks

    def answer(
        self,
        question: str,
        top_k: int,
        where: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        started = time.perf_counter()
        chunks, _ = self.retriever.retrieve(question, top_k=top_k, where=where)
        context_chunks = chunks[: self.max_context_chunks]
        answer, token_usage = self.answer_generator.generate(question, context_chunks)
        latency_ms = (time.perf_counter() - started) * 1000
        citations = [
            Citation(
                document_id=chunk["metadata"]["document_id"],
                filename=chunk["metadata"]["filename"],
                page_number=chunk["metadata"]["page_number"],
                chunk_id=chunk["metadata"]["chunk_id"],
                source=chunk["metadata"]["source"],
                score=chunk["score"],
            )
            for chunk in context_chunks
        ]
        logger.info(
            "rag_answer_completed latency_ms=%.2f retrieved_chunk_count=%s token_usage=%s",
            latency_ms,
            len(context_chunks),
            token_usage,
        )
        return {
            "answer": answer,
            "citations": citations,
            "retrieved_chunk_count": len(context_chunks),
            "latency_ms": latency_ms,
            "token_usage": token_usage,
        }
