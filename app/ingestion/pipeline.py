import logging
from pathlib import Path

from app.ingestion.chunker import DocumentChunker
from app.ingestion.models import IngestionResult
from app.ingestion.pdf_loader import PDFLoader

logger = logging.getLogger(__name__)


class DocumentIngestionPipeline:
    def __init__(
        self,
        data_dir: Path,
        chunk_size: int,
        chunk_overlap: int,
    ) -> None:
        self.loader = PDFLoader(data_dir=data_dir)
        self.chunker = DocumentChunker(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

    def run(self) -> IngestionResult:
        pdf_files = self.loader.discover_pdfs()
        files_processed = 0
        pages_processed = 0
        all_chunks = []

        for pdf_path in pdf_files:
            logger.info("Processing PDF: %s", pdf_path)
            pages = self.loader.load_pages(pdf_path)
            if not pages:
                continue

            files_processed += 1
            pages_processed += len(pages)
            all_chunks.extend(self.chunker.chunk_pages(pages))

        result = IngestionResult(
            files_discovered=len(pdf_files),
            files_processed=files_processed,
            files_skipped=len(pdf_files) - files_processed,
            pages_processed=pages_processed,
            chunks_created=len(all_chunks),
            chunks=all_chunks,
        )

        logger.info(
            "Ingestion completed: files_discovered=%s files_processed=%s "
            "files_skipped=%s pages_processed=%s chunks_created=%s",
            result.files_discovered,
            result.files_processed,
            result.files_skipped,
            result.pages_processed,
            result.chunks_created,
        )
        return result
