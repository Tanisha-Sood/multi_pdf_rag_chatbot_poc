from langchain_core.documents import Document as LCDocument
from sqlalchemy import select

from pdf_rag.core.config import get_settings
from pdf_rag.core import llm
from pdf_rag.db.models import Chunk, Document
from pdf_rag.db.session import session_scope


def _to_lc_document(chunk: Chunk, filename: str, score: float) -> LCDocument:
    return LCDocument(
        page_content=chunk.content,
        metadata={
            "source": filename,
            "page": chunk.page,
            "document_id": str(chunk.document_id),
            "chunk_id": str(chunk.id),
            "score": score,
        },
    )


def vector_search(query: str, filename: str | None = None, k: int | None = None) -> list[LCDocument]:
    """Nearest chunks by cosine distance, optionally restricted to one PDF."""
    k = k or get_settings().top_k
    query_embedding = llm.get_embeddings().embed_query(query)
    distance = Chunk.embedding.cosine_distance(query_embedding).label("distance")

    stmt = (
        select(Chunk, Document.filename, distance)
        .join(Document, Chunk.document_id == Document.id)
        .order_by(distance)
        .limit(k)
    )
    if filename:
        stmt = stmt.where(Document.filename == filename)

    with session_scope() as session:
        rows = session.execute(stmt).all()
        return [_to_lc_document(chunk, name, 1 - dist) for chunk, name, dist in rows]
