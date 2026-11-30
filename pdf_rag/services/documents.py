import uuid
from dataclasses import asdict, dataclass
from pathlib import Path

from sqlalchemy import func, select

from pdf_rag.core import llm
from pdf_rag.core.config import get_settings
from pdf_rag.core.logging import get_logger
from pdf_rag.core.usage import check_budget, usage_context
from pdf_rag.db.models import Chunk, Document
from pdf_rag.db.session import session_scope
from pdf_rag.ingestion.chunking import split_documents
from pdf_rag.ingestion.loader import load_pdf
from pdf_rag.utils import safe_pdf_name, upload_path, user_upload_dir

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


def _index_file(user_id: uuid.UUID, path: Path) -> IngestResult:
    pages = load_pdf(path)
    chunks = split_documents(pages)
    check_budget()
    with usage_context(user_id, "ingest"):
        vectors = llm.get_embeddings().embed_documents([c.page_content for c in chunks])

    with session_scope() as session:
        document = Document(
            user_id=user_id,
            filename=path.name,
            size_bytes=path.stat().st_size,
            total_pages=len(pages),
            ocr_pages=sum(1 for p in pages if p.metadata.get("ocr")),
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

    logger.info("Indexed %s for user %s | pages=%d chunks=%d", path.name, user_id, len(pages), len(chunks))
    return IngestResult(document_id, path.name, len(pages), len(chunks))


def _find(session, user_id: uuid.UUID, filename: str) -> Document | None:
    return session.scalar(
        select(Document).where(Document.user_id == user_id, Document.filename == filename)
    )


def ingest_pdf(user_id: uuid.UUID, filename: str, data: bytes) -> IngestResult:
    """Save an uploaded PDF in the user's folder and index it."""
    path = upload_path(user_id, filename)
    settings = get_settings()

    if not data:
        raise ValueError("The uploaded PDF is empty.")
    if len(data) > settings.max_upload_mb * 1024 * 1024:
        raise ValueError(f"PDF is larger than {settings.max_upload_mb} MB.")
    if not data.startswith(b"%PDF"):
        raise ValueError(f"{filename} is not a valid PDF file.")
    with session_scope() as session:
        already_indexed = _find(session, user_id, filename) is not None
    if path.exists() or already_indexed:
        raise DuplicateDocumentError(f"{filename} is already uploaded.")

    path.write_bytes(data)
    try:
        return _index_file(user_id, path)
    except Exception:
        logger.exception("Processing failed, removing %s", filename)
        path.unlink(missing_ok=True)
        raise


def list_documents(user_id: uuid.UUID) -> list[dict]:
    with session_scope() as session:
        rows = session.execute(
            select(Document.filename, Document.total_pages, Document.ocr_pages, func.count(Chunk.id))
            .outerjoin(Chunk)
            .where(Document.user_id == user_id)
            .group_by(Document.id)
        ).all()
    indexed = {name: (pages, ocr_pages, chunks) for name, pages, ocr_pages, chunks in rows}

    documents = []
    for path in sorted(user_upload_dir(user_id).glob("*.pdf")):
        pages, ocr_pages, chunks = indexed.get(path.name, (None, 0, 0))
        documents.append({
            "filename": path.name,
            "size_kb": round(path.stat().st_size / 1024, 2),
            "indexed": path.name in indexed,
            "total_pages": pages,
            "total_chunks": chunks,
            "ocr_pages": ocr_pages,
        })
    return documents


def delete_document(user_id: uuid.UUID, filename: str) -> dict:
    safe_pdf_name(filename)
    path = upload_path(user_id, filename)
    with session_scope() as session:
        document = _find(session, user_id, filename)
        if document is None and not path.exists():
            raise FileNotFoundError(f"PDF not found: {filename}")
        removed = 0
        if document is not None:
            removed = session.scalar(
                select(func.count(Chunk.id)).where(Chunk.document_id == document.id)
            )
            session.delete(document)
    path.unlink(missing_ok=True)
    logger.info("Deleted %s for user %s (%d chunks)", filename, user_id, removed)
    return {"message": f"{filename} deleted successfully.", "vectors_removed": removed}


def index_missing_documents(user_id: uuid.UUID) -> list[IngestResult]:
    """Index PDFs in the user's folder that are not in the database yet."""
    with session_scope() as session:
        indexed = set(
            session.scalars(select(Document.filename).where(Document.user_id == user_id))
        )
    return [
        _index_file(user_id, path)
        for path in sorted(user_upload_dir(user_id).glob("*.pdf"))
        if path.name not in indexed
    ]
