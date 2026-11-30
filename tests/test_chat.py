import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from pdf_rag.agent import decisions
from pdf_rag.agent.graph import NO_CONTEXT_ANSWER
from pdf_rag.core import llm
from pdf_rag.services import chat_history, documents
from pdf_rag.services.chat import answer_question


@pytest.fixture
def fake_llm(monkeypatch):
    """Install fake models; replies are consumed in order, one per call."""

    def install(answers=(), fast=()) -> None:
        answer_model = FakeListChatModel(responses=list(answers) or ["unused"])
        fast_model = FakeListChatModel(responses=list(fast) or ["unused"])
        monkeypatch.setattr(llm, "get_llm", lambda: answer_model)
        monkeypatch.setattr(llm, "get_fast_llm", lambda: fast_model)

    return install


@pytest.fixture
def agent(monkeypatch):
    """Control the agent's router and grader decisions."""

    class Controls:
        route = decisions.Route(action="search", reason="factual question")
        keep_all = True
        rewrites: list[str] = []

    controls = Controls()
    monkeypatch.setattr(decisions, "route", lambda q, files, scope: controls.route)
    monkeypatch.setattr(decisions, "grade", lambda q, docs: docs if controls.keep_all else [])

    def fake_rewrite(question):
        controls.rewrites.append(question)
        return f"{question} (rewritten)"

    monkeypatch.setattr(decisions, "rewrite", fake_rewrite)
    return controls


@pytest.fixture
def indexed(user, sample_pdf_bytes):
    documents.ingest_pdf(user.id, "sample.pdf", sample_pdf_bytes)
    return user


def test_search_route_answers_with_sources_and_saves_session(indexed, fake_llm, agent):
    fake_llm(answers=["RAG combines retrieval with generation (sample.pdf, page 1)."])

    result = answer_question(indexed.id, "What is RAG?")

    assert result["route"] == "search"
    assert result["answer"].startswith("RAG combines")
    assert result["sources"]
    assert any("Grader kept" in step for step in result["agent_steps"])
    [session] = chat_history.list_sessions(indexed.id)
    assert session["title"] == "What is RAG?"
    messages = chat_history.get_messages(indexed.id, result["session_id"])
    assert [m["role"] for m in messages] == ["user", "assistant"]


def test_follow_up_is_rewritten_using_history(indexed, fake_llm, agent):
    fake_llm(answers=["pgvector stores embeddings."])
    first = answer_question(indexed.id, "What does pgvector do?")

    fake_llm(answers=["It uses an HNSW index."], fast=["Which index does pgvector use?"])
    second = answer_question(indexed.id, "Which index does it use?", session_id=first["session_id"])

    assert second["session_id"] == first["session_id"]
    assert second["search_query"] == "Which index does pgvector use?"
    assert second["answer"] == "It uses an HNSW index."
    assert len(chat_history.get_messages(indexed.id, first["session_id"])) == 4


def test_irrelevant_results_trigger_one_rewrite_then_fallback(indexed, fake_llm, agent):
    agent.keep_all = False
    fake_llm()

    result = answer_question(indexed.id, "Who won the 1998 World Cup?")

    assert agent.rewrites == ["Who won the 1998 World Cup?"]
    assert result["answer"] == NO_CONTEXT_ANSWER
    assert result["search_query"] == "Who won the 1998 World Cup? (rewritten)"
    assert any("retrying search" in step for step in result["agent_steps"])


def test_summarize_route_uses_summarizer(indexed, fake_llm, agent):
    agent.route = decisions.Route(action="summarize", filenames=["sample.pdf"])
    fake_llm(answers=["A short summary."])

    result = answer_question(indexed.id, "Summarize sample.pdf")

    assert result["route"] == "summarize"
    assert result["answer"] == "A short summary."
    assert result["sources"] == [{"filename": "sample.pdf", "page": None}]


def test_general_route_skips_retrieval(indexed, fake_llm, agent):
    agent.route = decisions.Route(action="general")
    fake_llm(answers=["Hi! Ask me about your PDFs."])

    result = answer_question(indexed.id, "hello")

    assert result["route"] == "general"
    assert result["retrieved_contexts"] == []
    assert result["sources"] == []


def test_no_documents_goes_to_general_without_router(user, fake_llm, monkeypatch):
    monkeypatch.setattr(decisions, "route", lambda *a: pytest.fail("router should not run"))
    fake_llm(answers=["Please upload a PDF first."])

    result = answer_question(user.id, "What is RAG?")

    assert result["route"] == "general"


def test_sessions_are_private(indexed, other_user, fake_llm, agent):
    fake_llm(answers=["answer"])
    session_id = answer_question(indexed.id, "What is RAG?")["session_id"]

    assert chat_history.list_sessions(other_user.id) == []
    with pytest.raises(chat_history.SessionNotFoundError):
        chat_history.get_messages(other_user.id, session_id)
    with pytest.raises(chat_history.SessionNotFoundError):
        answer_question(other_user.id, "hi", session_id=session_id)


def test_delete_session(indexed, fake_llm, agent):
    fake_llm(answers=["answer"])
    session_id = answer_question(indexed.id, "What is RAG?")["session_id"]

    chat_history.delete_session(indexed.id, session_id)

    assert chat_history.list_sessions(indexed.id) == []


@pytest.mark.parametrize(
    ("requested", "expected"),
    [(["Report.PDF"], ["report.pdf"]), (["report"], ["report.pdf"]), (["nope.pdf"], [])],
)
def test_router_filename_matching(requested, expected):
    assert decisions._match_filenames(requested, ["report.pdf", "notes.pdf"]) == expected


# ---------------------------------------------------------------- streaming


def test_stream_emits_session_steps_tokens_then_done(indexed, fake_llm, agent):
    from pdf_rag.services.chat import stream_answer

    fake_llm(answers=["Streamed answer."])

    events = list(stream_answer(indexed.id, "What is RAG?"))

    kinds = [e["type"] for e in events]
    assert kinds[0] == "session"
    assert kinds[-1] == "done"
    assert "step" in kinds
    tokens = "".join(e["text"] for e in events if e["type"] == "token")
    assert tokens == "Streamed answer."
    done = events[-1]
    assert done["answer"] == "Streamed answer."
    assert done["sources"]
    assert len(chat_history.get_messages(indexed.id, done["session_id"])) == 2


def test_stream_sends_one_piece_answers_as_a_token(indexed, fake_llm, agent):
    from pdf_rag.services.chat import stream_answer

    agent.keep_all = False
    fake_llm()

    events = list(stream_answer(indexed.id, "Unrelated question"))

    assert [e["text"] for e in events if e["type"] == "token"] == [NO_CONTEXT_ANSWER]
