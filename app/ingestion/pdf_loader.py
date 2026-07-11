import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PdfReadError

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PdfPage:
    document_id: str
    filename: str
    page_number: int
    text: str
    source: str
    file_hash: str


class PDFLoader:
    def __init__(self, data_dir: Path) -> None:
        self.data_dir = data_dir

    def discover_pdfs(self) -> list[Path]:
        if not self.data_dir.exists():
            logger.warning("Data directory does not exist: %s", self.data_dir)
            return []

        pdf_files = sorted(self.data_dir.rglob("*.pdf"))
        logger.info("Discovered %s PDF file(s) in %s", len(pdf_files), self.data_dir)
        return pdf_files

    def load_pages(self, pdf_path: Path) -> list[PdfPage]:
        try:
            reader = PdfReader(str(pdf_path))
        except PdfReadError as exc:
            logger.warning("Skipping corrupted PDF %s: %s", pdf_path.name, exc)
            return []
        except Exception as exc:
            logger.exception("Failed to read PDF %s: %s", pdf_path.name, exc)
            return []

        file_hash = self._file_hash(pdf_path)
        document_id = file_hash[:16]
        pages: list[PdfPage] = []

        for index, page in enumerate(reader.pages, start=1):
            try:
                text = page.extract_text() or ""
            except Exception as exc:
                logger.warning(
                    "Skipping unreadable page %s in %s: %s",
                    index,
                    pdf_path.name,
                    exc,
                )
                continue

            clean_text = self._clean_text(text)
            if not clean_text:
                logger.debug("Skipping empty page %s in %s", index, pdf_path.name)
                continue

            pages.append(
                PdfPage(
                    document_id=document_id,
                    filename=pdf_path.name,
                    page_number=index,
                    text=clean_text,
                    source=f"{pdf_path.name}#page={index}",
                    file_hash=file_hash,
                )
            )

        if not pages:
            logger.warning("No extractable text found in PDF: %s", pdf_path.name)
        else:
            logger.info("Loaded %s text page(s) from %s", len(pages), pdf_path.name)

        return pages

    @staticmethod
    def _clean_text(text: str) -> str:
        return " ".join(text.split())

    @staticmethod
    def _file_hash(pdf_path: Path) -> str:
        digest = hashlib.sha256()
        with pdf_path.open("rb") as file:
            for block in iter(lambda: file.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()
