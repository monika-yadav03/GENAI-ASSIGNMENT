from functools import lru_cache

from app.core.config import Settings, get_settings
from app.retrieval.retriever import Retriever
from app.services.embedding_service import EmbeddingService
from app.services.generation_service import AnswerGenerator
from app.services.rag_service import RAGService
from app.services.vector_store import ChromaVectorStore


@lru_cache
def settings() -> Settings:
    return get_settings()


@lru_cache
def embedding_service() -> EmbeddingService:
    return EmbeddingService(settings().embedding_model_name)


@lru_cache
def vector_store() -> ChromaVectorStore:
    current = settings()
    return ChromaVectorStore(
        persist_dir=current.chroma_persist_dir,
        collection_name=current.chroma_collection_name,
    )


@lru_cache
def retriever() -> Retriever:
    return Retriever(
        vector_store=vector_store(),
        embedding_service_factory=embedding_service,
        min_relevance_score=settings().min_relevance_score,
    )


@lru_cache
def rag_service() -> RAGService:
    current = settings()
    return RAGService(
        retriever=retriever(),
        answer_generator=AnswerGenerator(
            model=current.generation_model,
            api_key=current.openai_api_key,
        ),
        max_context_chunks=current.max_context_chunks,
    )
