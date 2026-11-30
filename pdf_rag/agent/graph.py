"""Agentic RAG graph.

    contextualize -> route --search----> retrieve -> grade --relevant--> generate
                          |                  ^          |
                          |                  +-rewrite<-+ (nothing relevant, retry once)
                          +--summarize--> summarize
                          +--compare----> compare
                          +--general----> general
"""

import operator
import uuid
from functools import lru_cache
from typing import Annotated, TypedDict

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langgraph.graph import END, START, StateGraph

from pdf_rag.agent import decisions
from pdf_rag.core import llm
from pdf_rag.core.config import get_settings
from pdf_rag.core.logging import get_logger
from pdf_rag.prompts import CONTEXTUALIZE_PROMPT, GENERAL_PROMPT, QA_PROMPT
from pdf_rag.retrieval.search import search
from pdf_rag.services.comparator import compare_pdfs
from pdf_rag.services.summarizer import summarize_pdf

logger = get_logger(__name__)

NO_CONTEXT_ANSWER = "No relevant information was found in the selected PDF(s)."

# Nodes whose LLM tokens are the user-facing answer (used when streaming).
ANSWER_NODES = frozenset({"generate", "general"})


class AgentState(TypedDict, total=False):
    question: str
    user_id: uuid.UUID
    filename: str | None
    available_files: list[str]
    history: list[tuple[str, str]]
    search_query: str
    route: decisions.Route
    documents: list[Document]
    retries: int
    answer: str
    sources: list[dict]
    steps: Annotated[list[str], operator.add]


def page_number(document: Document) -> int | None:
    page = document.metadata.get("page")
    return page + 1 if isinstance(page, int) else None


def unique_sources(documents: list[Document]) -> list[dict]:
    seen, sources = set(), []
    for d in documents:
        key = (d.metadata.get("source", "Unknown"), page_number(d))
        if key not in seen:
            seen.add(key)
            sources.append({"filename": key[0], "page": key[1]})
    return sources


def _format_context(documents: list[Document]) -> str:
    return "\n\n".join(
        f"[{d.metadata.get('source', 'Unknown')}, page {page_number(d) or '?'}]\n{d.page_content}"
        for d in documents
    )


def _history_messages(state: AgentState) -> list[tuple[str, str]]:
    return [("human" if role == "user" else "ai", text) for role, text in state.get("history", [])]


# ---------------------------------------------------------------- nodes


def contextualize(state: AgentState) -> AgentState:
    """Turn a follow-up ("what about its cost?") into a standalone question."""
    if not state.get("history"):
        return {"search_query": state["question"]}
    chain = CONTEXTUALIZE_PROMPT | llm.get_fast_llm() | StrOutputParser()
    query = chain.invoke({"history": _history_messages(state), "question": state["question"]})
    query = query.strip() or state["question"]
    return {"search_query": query, "steps": [f"Understood follow-up as: “{query}”"]}


def route(state: AgentState) -> AgentState:
    if not state.get("available_files"):
        decision = decisions.Route(action="general", reason="no PDFs uploaded yet")
    else:
        decision = decisions.route(
            state["search_query"], state["available_files"], state.get("filename")
        )
    target = f" ({', '.join(decision.filenames)})" if decision.filenames else ""
    reason = f": {decision.reason}" if decision.reason else ""
    return {"route": decision, "steps": [f"Router chose **{decision.action}**{target}{reason}"]}


def retrieve(state: AgentState) -> AgentState:
    documents = search(state["search_query"], state["user_id"], state.get("filename"))
    return {"documents": documents, "steps": [f"Hybrid search returned {len(documents)} excerpt(s)"]}


def grade(state: AgentState) -> AgentState:
    retrieved = state.get("documents") or []
    relevant = decisions.grade(state["search_query"], retrieved)
    return {"documents": relevant, "steps": [f"Grader kept {len(relevant)} of {len(retrieved)} excerpt(s)"]}


def rewrite(state: AgentState) -> AgentState:
    query = decisions.rewrite(state["search_query"])
    return {
        "search_query": query,
        "retries": state.get("retries", 0) + 1,
        "steps": [f"Nothing relevant; retrying search as: “{query}”"],
    }


def generate(state: AgentState) -> AgentState:
    documents = state.get("documents") or []
    if not documents:
        return {"answer": NO_CONTEXT_ANSWER, "sources": []}
    chain = QA_PROMPT | llm.get_llm() | StrOutputParser()
    answer = chain.invoke({
        "context": _format_context(documents),
        "history": _history_messages(state),
        "question": state["question"],
    })
    return {"answer": answer, "sources": unique_sources(documents)}


def summarize(state: AgentState) -> AgentState:
    [filename] = state["route"].filenames
    summary = summarize_pdf(state["user_id"], filename)
    return {"answer": summary, "sources": [{"filename": filename, "page": None}]}


def compare(state: AgentState) -> AgentState:
    first, second = state["route"].filenames
    result = compare_pdfs(state["user_id"], first, second)
    return {
        "answer": result["comparison"],
        "sources": [{"filename": first, "page": None}, {"filename": second, "page": None}],
    }


def general(state: AgentState) -> AgentState:
    chain = GENERAL_PROMPT | llm.get_llm() | StrOutputParser()
    answer = chain.invoke({
        "documents": "\n".join(f"- {n}" for n in state.get("available_files", [])) or "(none)",
        "history": _history_messages(state),
        "question": state["question"],
    })
    return {"answer": answer, "sources": []}


# ---------------------------------------------------------------- edges


def after_route(state: AgentState) -> str:
    return {"search": "retrieve"}.get(state["route"].action, state["route"].action)


def after_grade(state: AgentState) -> str:
    if state.get("documents"):
        return "generate"
    if state.get("retries", 0) < get_settings().max_agent_retries:
        return "rewrite"
    return "generate"


@lru_cache
def build_agent():
    graph = StateGraph(AgentState)
    for name, node in [
        ("contextualize", contextualize),
        ("route", route),
        ("retrieve", retrieve),
        ("grade", grade),
        ("rewrite", rewrite),
        ("generate", generate),
        ("summarize", summarize),
        ("compare", compare),
        ("general", general),
    ]:
        graph.add_node(name, node)

    graph.add_edge(START, "contextualize")
    graph.add_edge("contextualize", "route")
    graph.add_conditional_edges(
        "route", after_route, ["retrieve", "summarize", "compare", "general"]
    )
    graph.add_edge("retrieve", "grade")
    graph.add_conditional_edges("grade", after_grade, ["generate", "rewrite"])
    graph.add_edge("rewrite", "retrieve")
    for terminal in ("generate", "summarize", "compare", "general"):
        graph.add_edge(terminal, END)
    return graph.compile()
