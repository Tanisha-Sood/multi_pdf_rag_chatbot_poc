"""OCR fallback for scanned pages, using the free Tesseract engine (no API cost)."""

import shutil
from functools import lru_cache
from pathlib import Path

from pdf_rag.core.config import get_settings
from pdf_rag.core.logging import get_logger

logger = get_logger(__name__)

RENDER_DPI = 300


class OCRUnavailableError(RuntimeError):
    pass


@lru_cache
def tesseract_available() -> bool:
    return shutil.which(get_settings().tesseract_cmd) is not None


def needs_ocr(text: str) -> bool:
    return len("".join(text.split())) < get_settings().ocr_min_chars


def ocr_pages(pdf_path: Path, page_numbers: list[int]) -> dict[int, str]:
    """Render the given 0-based pages and return their OCR text."""
    if not page_numbers:
        return {}
    if not tesseract_available():
        raise OCRUnavailableError(
            "Tesseract is not installed, so scanned pages cannot be read. "
            "Install it (macOS: `brew install tesseract`, Debian/Ubuntu: "
            "`apt install tesseract-ocr`) or use the Docker image."
        )

    import pypdfium2 as pdfium
    import pytesseract

    settings = get_settings()
    pytesseract.pytesseract.tesseract_cmd = settings.tesseract_cmd
    texts: dict[int, str] = {}
    pdf = pdfium.PdfDocument(str(pdf_path))
    try:
        for number in page_numbers:
            image = pdf[number].render(scale=RENDER_DPI / 72).to_pil()
            texts[number] = pytesseract.image_to_string(image, lang=settings.ocr_languages)
            logger.info("OCR %s page %d: %d chars", pdf_path.name, number + 1, len(texts[number]))
    finally:
        pdf.close()
    return texts
