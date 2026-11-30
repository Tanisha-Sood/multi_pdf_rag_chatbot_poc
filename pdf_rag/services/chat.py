import uuid

from pdf_rag.agent.graph import build_agent
from pdf_rag.core.logging import get_logger
from pdf_rag.services import chat_history, documents

logger = get_logger(__name__)

HISTORY_MESSAGES = 6  # last 3 question/answer pairs


def _initial_state(
    user_id: uuid.UUID, question: str, filename: str | None, session_id: uuid.UUID
) -> dict:
    return {
        "question": question,
        "user_id": user_id,
        "filename": filename,
        "available_files": [d["filename"] for d in documents.list_documents(user_id) if d["indexed"]],
        "history": chat_history.recent_history(user_id, session_id, HISTORY_MESSAGES),
        "retries": 0,
        "steps": [],
    }


def _prepare(user_id: uuid.UUID, question: str, session_id: uuid.UUID | None) -> tuple[str, uuid.UUID]:
    if not question or not question.strip():
        raise ValueError("Please enter a question.")
    if session_id is None:
        session_id = chat_history.create_session(user_id)["id"]
    else:
        chat_history.get_messages(user_id, session_id)  # ownership check
    return question.strip(), session_id


def _finish(user_id: uuid.UUID, session_id: uuid.UUID, question: str, result: dict) -> dict:
    sources = result.get("sources", [])
    chat_history.add_exchange(user_id, session_id, question, result["answer"], sources)
    route = result.get("route")
    return {
        "session_id": session_id,
        "answer": result["answer"],
        "sources": sources,
        "route": route.action if route else "search",
        "search_query": result.get("search_query", question),
        "agent_steps": result.get("steps", []),
        "retrieved_contexts": [d.page_content for d in result.get("documents", [])],
    }


def answer_question(
    user_id: uuid.UUID,
    question: str,
    filename: str | None = None,
    session_id: uuid.UUID | None = None,
) -> dict:
    """Run the agent on a question, remembering earlier turns of the same chat."""
    question, session_id = _prepare(user_id, question, session_id)
    logger.info("Question (session=%s, filter=%s): %s", session_id, filename, question)
    result = build_agent().invoke(_initial_state(user_id, question, filename, session_id))
    for step in result.get("steps", []):
        logger.info("Agent step: %s", step)
    return _finish(user_id, session_id, question, result)
