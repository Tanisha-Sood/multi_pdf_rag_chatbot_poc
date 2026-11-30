from dataclasses import asdict, dataclass
from pathlib import Path

from sqlalchemy import func, select

from pdf_rag.core.config import get_settings
from pdf_rag.core import llm
from pdf_rag.core.logging import get_logger
from pdf_rag.db.models import Chunk, Document
from pdf_rag.db.session import session_scope
from pdf_rag.ingestion.chunking import split_documents
from pdf_rag.ingestion.loader import load_pdf
from pdf_rag.utils import safe_pdf_name, upload_path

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


def _index_file(path: Path) -> IngestResult:
    pages = load_pdf(path)
    chunks = split_documents(pages)
    vectors = llm.get_embeddings().embed_documents([c.page_content for c in chunks])

    with session_scope() as session:
        document = Document(
            filename=path.name, size_bytes=path.stat().st_size, total_pages=len(pages)
        )
        document.chunks = [
            Chunk(
                chunk_index=i,
                page=chunk.metadata.get("page", 0),
                content=chunk.page_content,
                embedding=vector,
            )
            for i, (chunk, vector) in enumerate(zip(chunks, vectors, strict=True))
        ]
        session.add(document)
        session.flush()
        document_id = str(document.id)

    logger.info("Indexed %s | pages=%d chunks=%d", path.name, len(pages), len(chunks))
    return IngestResult(document_id, path.name, len(pages), len(chunks))


def _is_indexed(filename: str) -> bool:
    with session_scope() as session:
        return session.scalar(select(Document.id).where(Document.filename == filename)) is not None


def ingest_pdf(filename: str, data: bytes) -> IngestResult:
    """Save an uploaded PDF and index it. Used by both the API and the UI."""
    path = upload_path(filename)
    settings = get_settings()

    if not data:
        raise ValueError("The uploaded PDF is empty.")
    if len(data) > settings.max_upload_mb * 1024 * 1024:
        raise ValueError(f"PDF is larger than {settings.max_upload_mb} MB.")
    if not data.startswith(b"%PDF"):
        raise ValueError(f"{filename} is not a valid PDF file.")
    if path.exists() or _is_indexed(filename):
        raise DuplicateDocumentError(f"{filename} is already uploaded.")

    path.write_bytes(data)
    try:
        return _index_file(path)
    except Exception:
        logger.exception("Processing failed, removing %s", filename)
        path.unlink(missing_ok=True)
        raise


def list_documents() -> list[dict]:
    with session_scope() as session:
        rows = session.execute(
            select(Document.filename, Document.total_pages, func.count(Chunk.id))
            .outerjoin(Chunk)
            .group_by(Document.id)
        ).all()
    indexed = {name: (pages, chunks) for name, pages, chunks in rows}

    documents = []
    for path in sorted(get_settings().upload_dir.glob("*.pdf")):
        pages, chunks = indexed.get(path.name, (None, 0))
        documents.append({
            "filename": path.name,
            "size_kb": round(path.stat().st_size / 1024, 2),
            "indexed": path.name in indexed,
            "total_pages": pages,
            "total_chunks": chunks,
        })
    return documents


def delete_document(filename: str) -> dict:
    safe_pdf_name(filename)
    with session_scope() as session:
        document = session.scalar(select(Document).where(Document.filename == filename))
        path = upload_path(filename)
        if document is None and not path.exists():
            raise FileNotFoundError(f"PDF not found: {filename}")
        removed = 0
        if document is not None:
            removed = session.scalar(
                select(func.count(Chunk.id)).where(Chunk.document_id == document.id)
            )
            session.delete(document)
    path.unlink(missing_ok=True)
    logger.info("Deleted %s and %d chunks", filename, removed)
    return {"message": f"{filename} deleted successfully.", "vectors_removed": removed}


def index_missing_documents() -> list[IngestResult]:
    """Index PDFs that exist in the upload folder but not in the database."""
    with session_scope() as session:
        indexed = set(session.scalars(select(Document.filename)))
    return [
        _index_file(path)
        for path in sorted(get_settings().upload_dir.glob("*.pdf"))
        if path.name not in indexed
    ]
