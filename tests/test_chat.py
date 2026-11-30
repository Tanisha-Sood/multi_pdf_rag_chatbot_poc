import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from pdf_rag.core import llm
from pdf_rag.services import chat_history, documents
from pdf_rag.services.chat import NO_CONTEXT_ANSWER, answer_question


@pytest.fixture
def fake_llm(monkeypatch):
    """Replies are consumed in order, one per LLM call."""

    def install(*responses: str) -> FakeListChatModel:
        model = FakeListChatModel(responses=list(responses))
        monkeypatch.setattr(llm, "get_llm", lambda: model)
        return model

    return install


def test_first_question_skips_rewrite_and_saves_session(user, sample_pdf_bytes, fake_llm):
    documents.ingest_pdf(user.id, "sample.pdf", sample_pdf_bytes)
    fake_llm("RAG combines retrieval with generation (sample.pdf, page 1).")

    result = answer_question(user.id, "What is RAG?")

    assert result["search_query"] == "What is RAG?"
    assert result["answer"].startswith("RAG combines")
    assert result["sources"]
    [session] = chat_history.list_sessions(user.id)
    assert session["title"] == "What is RAG?"
    messages = chat_history.get_messages(user.id, result["session_id"])
    assert [m["role"] for m in messages] == ["user", "assistant"]
    assert messages[1]["sources"] == result["sources"]


def test_follow_up_is_rewritten_using_history(user, sample_pdf_bytes, fake_llm):
    documents.ingest_pdf(user.id, "sample.pdf", sample_pdf_bytes)
    fake_llm("pgvector stores embeddings.")
    first = answer_question(user.id, "What does pgvector do?")

    fake_llm("Which index does pgvector use?", "It uses an HNSW index.")
    second = answer_question(user.id, "Which index does it use?", session_id=first["session_id"])

    assert second["session_id"] == first["session_id"]
    assert second["search_query"] == "Which index does pgvector use?"
    assert second["answer"] == "It uses an HNSW index."
    assert len(chat_history.get_messages(user.id, first["session_id"])) == 4


def test_no_documents_returns_fallback_without_calling_llm(user, fake_llm):
    fake_llm()  # any LLM call would raise because there are no responses
    result = answer_question(user.id, "Anything?")
    assert result["answer"] == NO_CONTEXT_ANSWER


def test_sessions_are_private(user, other_user, sample_pdf_bytes, fake_llm):
    documents.ingest_pdf(user.id, "sample.pdf", sample_pdf_bytes)
    fake_llm("answer")
    session_id = answer_question(user.id, "What is RAG?")["session_id"]

    assert chat_history.list_sessions(other_user.id) == []
    with pytest.raises(chat_history.SessionNotFoundError):
        chat_history.get_messages(other_user.id, session_id)
    with pytest.raises(chat_history.SessionNotFoundError):
        answer_question(other_user.id, "hi", session_id=session_id)


def test_delete_session(user, sample_pdf_bytes, fake_llm):
    documents.ingest_pdf(user.id, "sample.pdf", sample_pdf_bytes)
    fake_llm("answer")
    session_id = answer_question(user.id, "What is RAG?")["session_id"]

    chat_history.delete_session(user.id, session_id)

    assert chat_history.list_sessions(user.id) == []
