import pytest

from pdf_rag.retrieval.search import vector_search
from pdf_rag.services import documents
from pdf_rag.utils import user_upload_dir


def test_ingest_list_search_delete(user, sample_pdf_bytes, isolated_settings):
    result = documents.ingest_pdf(user.id, "sample.pdf", sample_pdf_bytes)
    assert result.total_pages == 2
    assert result.total_chunks >= 2

    [listed] = documents.list_documents(user.id)
    assert listed["filename"] == "sample.pdf"
    assert listed["indexed"] is True
    assert listed["total_chunks"] == result.total_chunks

    hits = vector_search("anything", user.id, k=10)
    assert {h.metadata["source"] for h in hits} == {"sample.pdf"}
    assert {h.metadata["page"] for h in hits} == {0, 1}

    deleted = documents.delete_document(user.id, "sample.pdf")
    assert deleted["vectors_removed"] == result.total_chunks
    assert documents.list_documents(user.id) == []
    assert vector_search("anything", user.id) == []


def test_ingest_rejects_duplicates(user, sample_pdf_bytes):
    documents.ingest_pdf(user.id, "sample.pdf", sample_pdf_bytes)
    with pytest.raises(documents.DuplicateDocumentError):
        documents.ingest_pdf(user.id, "sample.pdf", sample_pdf_bytes)


def test_search_can_filter_by_filename(user, sample_pdf_bytes):
    documents.ingest_pdf(user.id, "a.pdf", sample_pdf_bytes)
    documents.ingest_pdf(user.id, "b.pdf", sample_pdf_bytes)

    hits = vector_search("anything", user.id, filename="b.pdf", k=10)

    assert hits
    assert {h.metadata["source"] for h in hits} == {"b.pdf"}


def test_index_missing_documents(user, sample_pdf_bytes):
    (user_upload_dir(user.id) / "orphan.pdf").write_bytes(sample_pdf_bytes)

    [result] = documents.index_missing_documents(user.id)

    assert result.filename == "orphan.pdf"
    assert documents.index_missing_documents(user.id) == []


def test_users_cannot_see_each_others_documents(user, other_user, sample_pdf_bytes):
    documents.ingest_pdf(user.id, "private.pdf", sample_pdf_bytes)

    assert documents.list_documents(other_user.id) == []
    assert vector_search("anything", other_user.id, k=10) == []
    with pytest.raises(FileNotFoundError):
        documents.delete_document(other_user.id, "private.pdf")
    assert len(documents.list_documents(user.id)) == 1


def test_same_filename_allowed_for_different_users(user, other_user, sample_pdf_bytes):
    documents.ingest_pdf(user.id, "notes.pdf", sample_pdf_bytes)
    documents.ingest_pdf(other_user.id, "notes.pdf", sample_pdf_bytes)
