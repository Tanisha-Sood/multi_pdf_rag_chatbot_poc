import uuid
from dataclasses import asdict, dataclass

from pdf_rag.core.config import get_settings
from pdf_rag.core.logging import get_logger
from pdf_rag.ingestion.chunking import split_documents
from pdf_rag.ingestion.loader import load_pdf
from pdf_rag.retrieval import vector_store
from pdf_rag.utils import existing_upload_path, upload_path

logger = get_logger(__name__)


class DuplicateDocumentError(ValueError):
    pass


@dataclass
class IngestResult:
    document_id: str
    filename: str
    total_pages: int
    total_chunks: int
    message: str = "PDF uploaded and processed successfully."

    def to_dict(self) -> dict:
        return asdict(self)


def _index_file(path) -> IngestResult:
    pages = load_pdf(path)
    document_id = str(uuid.uuid4())
    for page in pages:
        page.metadata["document_id"] = document_id

    chunks = split_documents(pages)
    vector_store.add_chunks(chunks)
    logger.info("Indexed %s | pages=%d chunks=%d", path.name, len(pages), len(chunks))
    return IngestResult(document_id, path.name, len(pages), len(chunks))


def ingest_pdf(filename: str, data: bytes) -> IngestResult:
    """Save an uploaded PDF and index it. Used by both the API and the UI."""
    path = upload_path(filename)
    max_bytes = get_settings().max_upload_mb * 1024 * 1024

    if not data:
        raise ValueError("The uploaded PDF is empty.")
    if len(data) > max_bytes:
        raise ValueError(f"PDF is larger than {get_settings().max_upload_mb} MB.")
    if not data.startswith(b"%PDF"):
        raise ValueError(f"{filename} is not a valid PDF file.")
    if path.exists():
        raise DuplicateDocumentError(f"{filename} is already uploaded.")

    path.write_bytes(data)
    try:
        return _index_file(path)
    except Exception:
        logger.exception("Processing failed, removing %s", filename)
        path.unlink(missing_ok=True)
        vector_store.delete_source(filename)
        raise


def list_documents() -> list[dict]:
    indexed = vector_store.indexed_sources()
    return [
        {
            "filename": path.name,
            "size_kb": round(path.stat().st_size / 1024, 2),
            "indexed": path.name in indexed,
        }
        for path in sorted(get_settings().upload_dir.glob("*.pdf"))
    ]


def delete_document(filename: str) -> dict:
    path = existing_upload_path(filename)
    removed = vector_store.delete_source(filename)
    path.unlink()
    logger.info("Deleted %s and %d vectors", filename, removed)
    return {"message": f"{filename} deleted successfully.", "vectors_removed": removed}


def index_missing_documents() -> list[IngestResult]:
    """Index PDFs that exist in the upload folder but not in the vector store."""
    indexed = vector_store.indexed_sources()
    results = []
    for path in sorted(get_settings().upload_dir.glob("*.pdf")):
        if path.name not in indexed:
            results.append(_index_file(path))
    return results
