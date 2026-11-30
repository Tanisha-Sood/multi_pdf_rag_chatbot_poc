from pathlib import Path

from langchain_core.documents import Document
from pypdf import PdfReader

from pdf_rag.core.config import get_settings
from pdf_rag.core.logging import get_logger
from pdf_rag.ingestion import ocr

logger = get_logger(__name__)


class EmptyPDFError(ValueError):
    pass


def load_pdf(pdf_path: Path) -> list[Document]:
    """Extract text page by page, falling back to OCR for scanned pages.

    Metadata: `source` is the bare filename, `page` is 0-based, `ocr` marks OCR'd pages.
    """
    pdf_path = Path(pdf_path)
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF not found: {pdf_path.name}")

    try:
        reader = PdfReader(pdf_path)
        texts = [page.extract_text() or "" for page in reader.pages]
    except Exception as error:
        raise ValueError(f"Could not read {pdf_path.name}: {error}") from error

    scanned = [i for i, text in enumerate(texts) if ocr.needs_ocr(text)]
    ocr_used: set[int] = set()
    if scanned and get_settings().ocr_enabled:
        try:
            for number, text in ocr.ocr_pages(pdf_path, scanned).items():
                if text.strip():
                    texts[number] = text
                    ocr_used.add(number)
        except ocr.OCRUnavailableError as error:
            if len(scanned) == len(texts):
                raise EmptyPDFError(f"{pdf_path.name} looks like a scanned PDF. {error}") from error
            logger.warning("Skipping OCR for %d page(s) of %s: %s", len(scanned), pdf_path.name, error)

    pages = [
        Document(
            page_content=text,
            metadata={"source": pdf_path.name, "page": number, "ocr": number in ocr_used},
        )
        for number, text in enumerate(texts)
        if text.strip()
    ]
    if not pages:
        raise EmptyPDFError(f"{pdf_path.name} has no readable text.")
    return pages


def pages_to_text(pages: list[Document]) -> str:
    return "\n\n".join(page.page_content for page in pages)
