import pytest

from pdf_rag.retrieval.search import vector_search
from pdf_rag.services import documents


def test_ingest_list_search_delete(db, sample_pdf_bytes, isolated_settings):
    result = documents.ingest_pdf("sample.pdf", sample_pdf_bytes)
    assert result.total_pages == 2
    assert result.total_chunks >= 2

    [listed] = documents.list_documents()
    assert listed["filename"] == "sample.pdf"
    assert listed["indexed"] is True
    assert listed["total_chunks"] == result.total_chunks

    hits = vector_search("anything", k=10)
    assert {h.metadata["source"] for h in hits} == {"sample.pdf"}
    assert {h.metadata["page"] for h in hits} == {0, 1}

    deleted = documents.delete_document("sample.pdf")
    assert deleted["vectors_removed"] == result.total_chunks
    assert documents.list_documents() == []
    assert vector_search("anything") == []


def test_ingest_rejects_duplicates(db, sample_pdf_bytes):
    documents.ingest_pdf("sample.pdf", sample_pdf_bytes)
    with pytest.raises(documents.DuplicateDocumentError):
        documents.ingest_pdf("sample.pdf", sample_pdf_bytes)


def test_search_can_filter_by_filename(db, sample_pdf_bytes):
    documents.ingest_pdf("a.pdf", sample_pdf_bytes)
    documents.ingest_pdf("b.pdf", sample_pdf_bytes)

    hits = vector_search("anything", filename="b.pdf", k=10)

    assert hits
    assert {h.metadata["source"] for h in hits} == {"b.pdf"}


def test_index_missing_documents(db, sample_pdf_bytes, isolated_settings):
    (isolated_settings.upload_dir / "orphan.pdf").write_bytes(sample_pdf_bytes)

    [result] = documents.index_missing_documents()

    assert result.filename == "orphan.pdf"
    assert documents.index_missing_documents() == []
