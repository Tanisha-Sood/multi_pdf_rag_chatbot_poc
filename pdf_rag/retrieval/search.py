"""Hybrid retrieval: pgvector similarity + Postgres full-text search, fused with RRF,
then optionally reranked by a local cross-encoder (FlashRank, no API cost)."""

import uuid
from functools import lru_cache

from langchain_core.documents import Document as LCDocument
from sqlalchemy import Select, Text, cast, func, select
from sqlalchemy.dialects.postgresql import TSQUERY

from pdf_rag.core import llm
from pdf_rag.core.config import get_settings
from pdf_rag.core.logging import get_logger
from pdf_rag.db.models import Chunk, Document
from pdf_rag.db.session import session_scope

logger = get_logger(__name__)

RRF_K = 60  # standard constant from the original RRF paper


def _to_lc_document(chunk: Chunk, filename: str, score: float) -> LCDocument:
    return LCDocument(
        page_content=chunk.content,
        metadata={
            "source": filename,
            "page": chunk.page,
            "document_id": str(chunk.document_id),
            "chunk_id": str(chunk.id),
            "score": float(score),
        },
    )


def _scoped(stmt: Select, user_id: uuid.UUID, filename: str | None) -> Select:
    stmt = stmt.join(Document, Chunk.document_id == Document.id).where(Document.user_id == user_id)
    return stmt.where(Document.filename == filename) if filename else stmt


def vector_search(
    query: str, user_id: uuid.UUID, filename: str | None = None, k: int | None = None
) -> list[LCDocument]:
    """Nearest chunks by cosine similarity."""
    k = k or get_settings().top_k
    query_embedding = llm.get_embeddings().embed_query(query)
    distance = Chunk.embedding.cosine_distance(query_embedding)

    stmt = _scoped(select(Chunk, Document.filename, (1 - distance).label("score")), user_id, filename)
    with session_scope() as session:
        rows = session.execute(stmt.order_by(distance).limit(k)).all()
    return [_to_lc_document(*row) for row in rows]


def keyword_search(
    query: str, user_id: uuid.UUID, filename: str | None = None, k: int | None = None
) -> list[LCDocument]:
    """Full-text search; any query term may match (OR), ranked by ts_rank_cd."""
    k = k or get_settings().top_k
    # plainto_tsquery ANDs every word, which is too strict for natural questions.
    ts_query = cast(
        func.replace(cast(func.plainto_tsquery("english", query), Text), "&", "|"), TSQUERY
    )
    rank = func.ts_rank_cd(Chunk.tsv, ts_query)

    stmt = _scoped(select(Chunk, Document.filename, rank.label("score")), user_id, filename)
    stmt = stmt.where(Chunk.tsv.op("@@")(ts_query)).order_by(rank.desc()).limit(k)
    with session_scope() as session:
        rows = session.execute(stmt).all()
    return [_to_lc_document(*row) for row in rows]


def reciprocal_rank_fusion(*ranked_lists: list[LCDocument]) -> list[LCDocument]:
    scores: dict[str, float] = {}
    by_id: dict[str, LCDocument] = {}
    for ranked in ranked_lists:
        for rank, doc in enumerate(ranked):
            chunk_id = doc.metadata["chunk_id"]
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (RRF_K + rank + 1)
            by_id.setdefault(chunk_id, doc)

    fused = sorted(by_id.values(), key=lambda d: scores[d.metadata["chunk_id"]], reverse=True)
    for doc in fused:
        doc.metadata["score"] = scores[doc.metadata["chunk_id"]]
    return fused


@lru_cache
def _get_ranker():
    from flashrank import Ranker

    settings = get_settings()
    cache_dir = settings.data_dir / "models"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return Ranker(model_name=settings.reranker_model, cache_dir=str(cache_dir), log_level="WARNING")


def rerank(query: str, docs: list[LCDocument], k: int) -> list[LCDocument]:
    if not docs:
        return docs
    from flashrank import RerankRequest

    passages = [{"id": i, "text": d.page_content} for i, d in enumerate(docs)]
    results = _get_ranker().rerank(RerankRequest(query=query, passages=passages))
    reranked = []
    for result in results[:k]:
        doc = docs[result["id"]]
        doc.metadata["score"] = float(result["score"])
        reranked.append(doc)
    return reranked


def search(
    query: str, user_id: uuid.UUID, filename: str | None = None, k: int | None = None
) -> list[LCDocument]:
    """Main retrieval entry point used by the chat agent."""
    settings = get_settings()
    k = k or settings.top_k

    if settings.retrieval_mode == "vector":
        candidates = vector_search(query, user_id, filename, settings.candidate_k)
    else:
        candidates = reciprocal_rank_fusion(
            vector_search(query, user_id, filename, settings.candidate_k),
            keyword_search(query, user_id, filename, settings.candidate_k),
        )

    if settings.reranker == "flashrank":
        try:
            return rerank(query, candidates, k)
        except Exception:
            logger.exception("Reranking failed; falling back to fused order")
    return candidates[:k]
