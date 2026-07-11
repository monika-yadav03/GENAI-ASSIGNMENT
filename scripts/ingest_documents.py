import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.core.config import get_settings
from app.core.logging import configure_logging
from app.ingestion import DocumentIngestionPipeline
from app.services.embedding_service import EmbeddingService
from app.services.vector_store import ChromaVectorStore


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ingest PDF documents into ChromaDB.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Directory containing PDF files. Defaults to DATA_DIR from .env.",
    )
    parser.add_argument(
        "--preview",
        action="store_true",
        help="Print the first chunk object before writing to ChromaDB.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    settings = get_settings()
    configure_logging(settings.log_level)

    pipeline = DocumentIngestionPipeline(
        data_dir=args.data_dir or settings.data_dir,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    result = pipeline.run()
    if result.chunks:
        vector_store = ChromaVectorStore(
            persist_dir=settings.chroma_persist_dir,
            collection_name=settings.chroma_collection_name,
        )
        embedding_service = EmbeddingService(settings.embedding_model_name)
        vector_summary = vector_store.add_chunks(
            chunks=result.chunks,
            embedding_service=embedding_service,
            batch_size=settings.ingest_batch_size,
        )
        vector_store.close()
    else:
        vector_summary = {
            "chunks_inserted": 0,
            "chunks_skipped": 0,
            "documents_skipped_as_duplicates": 0,
        }

    summary = result.model_dump(exclude={"chunks"}) | vector_summary
    print(json.dumps(summary, indent=2))

    if args.preview and result.chunks:
        print(json.dumps(result.chunks[0].model_dump(), indent=2))


if __name__ == "__main__":
    main()
