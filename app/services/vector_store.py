import logging
from collections import defaultdict
from pathlib import Path
from typing import Any

import chromadb

from app.ingestion.models import DocumentChunk
from app.services.embedding_service import EmbeddingService

logger = logging.getLogger(__name__)


class ChromaVectorStore:
    def __init__(self, persist_dir: Path, collection_name: str) -> None:
        persist_dir.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(persist_dir))
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def count(self) -> int:
        return self.collection.count()

    def close(self) -> None:
        close = getattr(self.client, "close", None)
        if callable(close):
            close()

    def document_exists(self, document_id: str) -> bool:
        result = self.collection.get(
            where={"document_id": {"$eq": document_id}},
            limit=1,
            include=[],
        )
        return bool(result.get("ids"))

    def existing_chunk_ids(self, chunk_ids: list[str]) -> set[str]:
        if not chunk_ids:
            return set()
        result = self.collection.get(ids=chunk_ids, include=[])
        return set(result.get("ids", []))

    def add_chunks(
        self,
        chunks: list[DocumentChunk],
        embedding_service: EmbeddingService,
        batch_size: int = 64,
    ) -> dict[str, int]:
        grouped: dict[str, list[DocumentChunk]] = defaultdict(list)
        for chunk in chunks:
            grouped[chunk.metadata.document_id].append(chunk)

        chunks_inserted = 0
        chunks_skipped = 0
        duplicate_documents = 0

        for document_id, document_chunks in grouped.items():
            if self.document_exists(document_id):
                duplicate_documents += 1
                chunks_skipped += len(document_chunks)
                logger.info("Skipping duplicate document_id=%s", document_id)
                continue

            existing_ids = self.existing_chunk_ids(
                [chunk.metadata.chunk_id for chunk in document_chunks]
            )
            new_chunks = [
                chunk for chunk in document_chunks if chunk.metadata.chunk_id not in existing_ids
            ]
            chunks_skipped += len(document_chunks) - len(new_chunks)

            for start in range(0, len(new_chunks), batch_size):
                batch = new_chunks[start : start + batch_size]
                texts = [chunk.text for chunk in batch]
                embeddings = embedding_service.embed_documents(texts)
                metadatas = [chunk.metadata.model_dump() for chunk in batch]
                ids = [chunk.metadata.chunk_id for chunk in batch]

                self.collection.add(
                    ids=ids,
                    documents=texts,
                    metadatas=metadatas,
                    embeddings=embeddings,
                )
                chunks_inserted += len(batch)
                logger.info("Inserted %s chunk(s) into ChromaDB", len(batch))

        return {
            "chunks_inserted": chunks_inserted,
            "chunks_skipped": chunks_skipped,
            "documents_skipped_as_duplicates": duplicate_documents,
        }

    def query(
        self,
        query_embedding: list[float],
        top_k: int,
        where: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        result = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=where,
            include=["documents", "metadatas", "distances"],
        )

        documents = result.get("documents", [[]])[0]
        metadatas = result.get("metadatas", [[]])[0]
        distances = result.get("distances", [[]])[0]

        rows = []
        for text, metadata, distance in zip(documents, metadatas, distances):
            score = max(0.0, min(1.0, 1.0 - float(distance)))
            rows.append({"text": text, "metadata": metadata, "score": score})
        return rows
