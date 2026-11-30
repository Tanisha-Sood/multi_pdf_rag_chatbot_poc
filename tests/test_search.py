from langchain_core.documents import Document

from pdf_rag.core.config import get_settings
from pdf_rag.retrieval import search
from pdf_rag.services import documents


def _doc(chunk_id: str) -> Document:
    return Document(page_content=chunk_id, metadata={"chunk_id": chunk_id})


def test_rrf_rewards_documents_found_by_both_retrievers():
    fused = search.reciprocal_rank_fusion(
        [_doc("a"), _doc("b"), _doc("c")],
        [_doc("c"), _doc("d")],
    )
    assert [d.metadata["chunk_id"] for d in fused][0] == "c"
    assert {d.metadata["chunk_id"] for d in fused} == {"a", "b", "c", "d"}


def test_keyword_search_matches_exact_terms(user, sample_pdf_bytes):
    documents.ingest_pdf(user.id, "sample.pdf", sample_pdf_bytes)

    hits = search.keyword_search("what is an HNSW index?", user.id)

    assert hits
    assert hits[0].metadata["page"] == 1
    assert "HNSW" in hits[0].page_content


def test_keyword_search_ignores_unrelated_queries(user, sample_pdf_bytes):
    documents.ingest_pdf(user.id, "sample.pdf", sample_pdf_bytes)
    assert search.keyword_search("banana smoothie recipe", user.id) == []


def test_hybrid_search_returns_top_k(user, sample_pdf_bytes, monkeypatch):
    documents.ingest_pdf(user.id, "sample.pdf", sample_pdf_bytes)
    monkeypatch.setenv("TOP_K", "1")
    get_settings.cache_clear()

    hits = search.search("HNSW index", user.id)

    assert len(hits) == 1
    assert "HNSW" in hits[0].page_content


def test_flashrank_reranker_orders_by_relevance(monkeypatch):
    monkeypatch.setenv("RERANKER_MODEL", "ms-marco-TinyBERT-L-2-v2")
    get_settings.cache_clear()
    search._get_ranker.cache_clear()
    docs = [
        Document(page_content="Bananas are a good source of potassium.", metadata={}),
        Document(page_content="HNSW is a graph index for nearest neighbour search.", metadata={}),
    ]

    [best] = search.rerank("Which index does approximate nearest neighbour search?", docs, k=1)

    assert "HNSW" in best.page_content
    search._get_ranker.cache_clear()
