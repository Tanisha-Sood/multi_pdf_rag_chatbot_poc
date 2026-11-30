import uuid
from functools import lru_cache
from typing import TypedDict

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langgraph.graph import END, START, StateGraph

from pdf_rag.core import llm
from pdf_rag.core.logging import get_logger
from pdf_rag.prompts import CONTEXTUALIZE_PROMPT, QA_PROMPT
from pdf_rag.retrieval.search import search
from pdf_rag.services import chat_history

logger = get_logger(__name__)

NO_CONTEXT_ANSWER = "No relevant information was found in the selected PDF(s)."
HISTORY_MESSAGES = 6  # last 3 question/answer pairs


class RAGState(TypedDict, total=False):
    question: str
    user_id: uuid.UUID
    filename: str | None
    history: list[tuple[str, str]]
    search_query: str
    documents: list[Document]
    answer: str


def _page_number(document: Document) -> int | None:
    page = document.metadata.get("page")
    return page + 1 if isinstance(page, int) else None


def _format_context(documents: list[Document]) -> str:
    return "\n\n".join(
        f"[{d.metadata.get('source', 'Unknown')}, page {_page_number(d) or '?'}]\n"
        f"{d.page_content}"
        for d in documents
    )


def _history_messages(state: RAGState) -> list[tuple[str, str]]:
    return [("human" if role == "user" else "ai", text) for role, text in state.get("history", [])]


def contextualize(state: RAGState) -> RAGState:
    """Turn a follow-up ("what about its cost?") into a standalone search query."""
    if not state.get("history"):
        return {"search_query": state["question"]}
    chain = CONTEXTUALIZE_PROMPT | llm.get_llm() | StrOutputParser()
    query = chain.invoke({"history": _history_messages(state), "question": state["question"]})
    logger.info("Rewrote follow-up %r -> %r", state["question"], query)
    return {"search_query": query.strip() or state["question"]}


def retrieve(state: RAGState) -> RAGState:
    return {"documents": search(state["search_query"], state["user_id"], state.get("filename"))}


def generate(state: RAGState) -> RAGState:
    documents = state.get("documents") or []
    if not documents:
        return {"answer": NO_CONTEXT_ANSWER}

    chain = QA_PROMPT | llm.get_llm() | StrOutputParser()
    answer = chain.invoke({
        "context": _format_context(documents),
        "history": _history_messages(state),
        "question": state["question"],
    })
    return {"answer": answer}


@lru_cache
def get_rag_graph():
    workflow = StateGraph(RAGState)
    workflow.add_node("contextualize", contextualize)
    workflow.add_node("retrieve", retrieve)
    workflow.add_node("generate", generate)
    workflow.add_edge(START, "contextualize")
    workflow.add_edge("contextualize", "retrieve")
    workflow.add_edge("retrieve", "generate")
    workflow.add_edge("generate", END)
    return workflow.compile()


def _unique_sources(documents: list[Document]) -> list[dict]:
    seen, sources = set(), []
    for d in documents:
        key = (d.metadata.get("source", "Unknown"), _page_number(d))
        if key not in seen:
            seen.add(key)
            sources.append({"filename": key[0], "page": key[1]})
    return sources


def answer_question(
    user_id: uuid.UUID,
    question: str,
    filename: str | None = None,
    session_id: uuid.UUID | None = None,
) -> dict:
    """Answer a question, remembering earlier turns of the same chat session."""
    if not question or not question.strip():
        raise ValueError("Please enter a question.")
    question = question.strip()

    if session_id is None:
        session_id = chat_history.create_session(user_id)["id"]
    history = chat_history.recent_history(user_id, session_id, HISTORY_MESSAGES)

    logger.info("Question (session=%s, filter=%s): %s", session_id, filename, question)
    result = get_rag_graph().invoke({
        "question": question,
        "user_id": user_id,
        "filename": filename,
        "history": history,
    })
    documents = result.get("documents", [])
    sources = _unique_sources(documents)
    chat_history.add_exchange(user_id, session_id, question, result["answer"], sources)

    return {
        "session_id": session_id,
        "answer": result["answer"],
        "sources": sources,
        "search_query": result.get("search_query", question),
        "retrieved_contexts": [d.page_content for d in documents],
    }
