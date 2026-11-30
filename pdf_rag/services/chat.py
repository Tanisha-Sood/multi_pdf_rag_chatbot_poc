import uuid
from functools import lru_cache
from typing import TypedDict

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langgraph.graph import END, START, StateGraph

from pdf_rag.core import llm
from pdf_rag.core.logging import get_logger
from pdf_rag.prompts import QA_PROMPT
from pdf_rag.retrieval.search import search

logger = get_logger(__name__)

NO_CONTEXT_ANSWER = "No relevant information was found in the selected PDF(s)."


class RAGState(TypedDict, total=False):
    question: str
    user_id: uuid.UUID
    filename: str | None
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


def retrieve(state: RAGState) -> RAGState:
    return {"documents": search(state["question"], state["user_id"], state.get("filename"))}


def generate(state: RAGState) -> RAGState:
    documents = state.get("documents") or []
    if not documents:
        return {"answer": NO_CONTEXT_ANSWER}

    chain = QA_PROMPT | llm.get_llm() | StrOutputParser()
    answer = chain.invoke(
        {"context": _format_context(documents), "question": state["question"]}
    )
    return {"answer": answer}


@lru_cache
def get_rag_graph():
    workflow = StateGraph(RAGState)
    workflow.add_node("retrieve", retrieve)
    workflow.add_node("generate", generate)
    workflow.add_edge(START, "retrieve")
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


def answer_question(user_id: uuid.UUID, question: str, filename: str | None = None) -> dict:
    """Answer a question from all PDFs, or only from `filename` if given."""
    if not question or not question.strip():
        raise ValueError("Please enter a question.")

    logger.info("Question (filter=%s): %s", filename, question)
    result = get_rag_graph().invoke(
        {"question": question.strip(), "user_id": user_id, "filename": filename}
    )
    documents = result.get("documents", [])

    return {
        "answer": result["answer"],
        "sources": _unique_sources(documents),
        "retrieved_contexts": [d.page_content for d in documents],
    }
