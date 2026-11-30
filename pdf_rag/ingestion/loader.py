from pathlib import Path

from langchain_core.documents import Document
from pypdf import PdfReader


class EmptyPDFError(ValueError):
    pass


def load_pdf(pdf_path: Path) -> list[Document]:
    """Extract text page by page.

    Metadata: `source` is the bare filename, `page` is 0-based.
    """
    pdf_path = Path(pdf_path)
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF not found: {pdf_path.name}")

    try:
        reader = PdfReader(pdf_path)
        texts = [page.extract_text() or "" for page in reader.pages]
    except Exception as error:
        raise ValueError(f"Could not read {pdf_path.name}: {error}") from error

    pages = [
        Document(page_content=text, metadata={"source": pdf_path.name, "page": number})
        for number, text in enumerate(texts)
        if text.strip()
    ]
    if not pages:
        raise EmptyPDFError(
            f"{pdf_path.name} has no extractable text (it may be a scanned PDF)."
        )
    return pages


def pages_to_text(pages: list[Document]) -> str:
    return "\n\n".join(page.page_content for page in pages)
