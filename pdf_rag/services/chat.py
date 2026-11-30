import uuid
from collections.abc import Iterator

from pdf_rag.agent.graph import ANSWER_NODES, build_agent
from pdf_rag.core.logging import get_logger
from pdf_rag.core.usage import check_budget, usage_context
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
    check_budget()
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


def _within_usage_context(iterator: Iterator, user_id: uuid.UUID, operation: str) -> Iterator:
    """Advance `iterator` inside a usage context on every step.

    A streaming response may resume this generator from a different thread each
    time, so the context is set around each next() instead of across yields.
    """
    while True:
        with usage_context(user_id, operation):
            try:
                item = next(iterator)
            except StopIteration:
                return
        yield item


def stream_answer(
    user_id: uuid.UUID,
    question: str,
    filename: str | None = None,
    session_id: uuid.UUID | None = None,
) -> Iterator[dict]:
    """Run the agent and yield events as they happen:

    {"type": "session", "session_id"} first, then any number of
    {"type": "step", "text"} and {"type": "token", "text"}, then
    {"type": "done", ...same fields as answer_question}.
    """
    question, session_id = _prepare(user_id, question, session_id)
    yield {"type": "session", "session_id": str(session_id)}

    state = _initial_state(user_id, question, filename, session_id)
    streamed_tokens = False
    agent_events = build_agent().stream(state, stream_mode=["updates", "messages"])
    for mode, payload in _within_usage_context(agent_events, user_id, "chat"):
        if mode == "messages":
            chunk, metadata = payload
            is_answer = metadata.get("langgraph_node") in ANSWER_NODES
            if is_answer and isinstance(chunk.content, str) and chunk.content:
                streamed_tokens = True
                yield {"type": "token", "text": chunk.content}
            continue

        for update in payload.values():
            if not update:
                continue
            for step in update.get("steps", []):
                logger.info("Agent step: %s", step)
                yield {"type": "step", "text": step}
            state = {**state, **update, "steps": state["steps"] + update.get("steps", [])}

    if not streamed_tokens and state.get("answer"):
        # summarize / compare / no-context answers are produced in one piece
        yield {"type": "token", "text": state["answer"]}

    result = _finish(user_id, session_id, question, state)
    yield {"type": "done", **result, "session_id": str(session_id)}


def answer_question(
    user_id: uuid.UUID,
    question: str,
    filename: str | None = None,
    session_id: uuid.UUID | None = None,
) -> dict:
    """Run the agent on a question, remembering earlier turns of the same chat."""
    question, session_id = _prepare(user_id, question, session_id)
    logger.info("Question (session=%s, filter=%s): %s", session_id, filename, question)
    with usage_context(user_id, "chat"):
        result = build_agent().invoke(_initial_state(user_id, question, filename, session_id))
    for step in result.get("steps", []):
        logger.info("Agent step: %s", step)
    return _finish(user_id, session_id, question, result)
