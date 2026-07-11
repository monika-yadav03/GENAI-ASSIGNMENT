import hashlib
import logging

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.ingestion.models import ChunkMetadata, DocumentChunk
from app.ingestion.pdf_loader import PdfPage

logger = logging.getLogger(__name__)


class DocumentChunker:
    def __init__(self, chunk_size: int, chunk_overlap: int) -> None:
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    def chunk_pages(self, pages: list[PdfPage]) -> list[DocumentChunk]:
        chunks: list[DocumentChunk] = []

        for page in pages:
            page_chunks = self.text_splitter.split_text(page.text)
            logger.debug(
                "Split %s page %s into %s chunk(s)",
                page.filename,
                page.page_number,
                len(page_chunks),
            )

            for chunk_index, text in enumerate(page_chunks, start=1):
                clean_text = text.strip()
                if not clean_text:
                    continue

                chunk_id = self._chunk_id(
                    page.document_id,
                    page.page_number,
                    chunk_index,
                    clean_text,
                )
                chunks.append(
                    DocumentChunk(
                        text=clean_text,
                        metadata=ChunkMetadata(
                            document_id=page.document_id,
                            filename=page.filename,
                            page_number=page.page_number,
                            chunk_id=chunk_id,
                            source=page.source,
                            file_hash=page.file_hash,
                        ),
                    )
                )

        logger.info("Created %s chunk(s)", len(chunks))
        return chunks

    @staticmethod
    def _chunk_id(
        document_id: str,
        page_number: int,
        chunk_index: int,
        text: str,
    ) -> str:
        text_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
        return f"{document_id}:p{page_number}:c{chunk_index}:{text_hash}"
