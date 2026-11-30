"""Small LLM decisions the agent makes. Each returns plain Python values,
which keeps the graph testable without a model."""

from typing import Literal

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from pydantic import BaseModel, Field

from pdf_rag.core import llm
from pdf_rag.prompts import GRADER_PROMPT, REWRITE_PROMPT, ROUTER_PROMPT

Action = Literal["search", "summarize", "compare", "general"]


class Route(BaseModel):
    action: Action
    filenames: list[str] = Field(default_factory=list)
    reason: str = Field("", description="One short sentence explaining the choice")


class RelevantExcerpts(BaseModel):
    relevant: list[int] = Field(default_factory=list, description="1-based excerpt numbers")


def _match_filenames(requested: list[str], available: list[str]) -> list[str]:
    by_lower = {name.lower(): name for name in available}
    matched = []
    for name in requested:
        key = name.strip().lower()
        hit = by_lower.get(key) or by_lower.get(f"{key}.pdf")
        if hit is None:
            candidates = [n for low, n in by_lower.items() if key and key in low]
            hit = candidates[0] if len(candidates) == 1 else None
        if hit and hit not in matched:
            matched.append(hit)
    return matched


def route(question: str, filenames: list[str], scope: str | None) -> Route:
    chain = ROUTER_PROMPT | llm.get_fast_llm().with_structured_output(Route)
    decision: Route = chain.invoke({
        "question": question,
        "documents": "\n".join(f"- {name}" for name in filenames) or "(none uploaded)",
        "scope": f"The user restricted this chat to: {scope}" if scope else "",
    })

    if decision.action in ("summarize", "compare"):
        matched = _match_filenames(decision.filenames, filenames)
        if not matched and scope:
            matched = [scope]
        needed = 1 if decision.action == "summarize" else 2
        if len(matched) < needed:
            return Route(action="search", reason=f"{decision.action} needs {needed} known PDF(s)")
        decision.filenames = matched[:needed]
    return decision


def grade(question: str, documents: list[Document]) -> list[Document]:
    """Keep only the excerpts the model judges relevant."""
    if not documents:
        return []
    excerpts = "\n\n".join(f"[{i}] {d.page_content[:1500]}" for i, d in enumerate(documents, 1))
    chain = GRADER_PROMPT | llm.get_fast_llm().with_structured_output(RelevantExcerpts)
    result: RelevantExcerpts = chain.invoke({"question": question, "excerpts": excerpts})
    return [documents[i - 1] for i in sorted(set(result.relevant)) if 1 <= i <= len(documents)]


def rewrite(question: str) -> str:
    chain = REWRITE_PROMPT | llm.get_fast_llm() | StrOutputParser()
    return chain.invoke({"question": question}).strip() or question
