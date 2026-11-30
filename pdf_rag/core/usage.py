"""Token / cost tracking for every OpenAI call, plus a monthly budget guard.

Services wrap work in `usage_context(user_id, "chat")`; the callback attached to the
chat models and the tracked embeddings record each call under that context.
"""

import time
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import lru_cache
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult
from langchain_openai import OpenAIEmbeddings
from sqlalchemy import func, select

from pdf_rag.core.config import get_settings
from pdf_rag.core.logging import get_logger

logger = get_logger(__name__)

# USD per 1M tokens (input, output). Check https://openai.com/api/pricing when changing models.
MODEL_PRICES: dict[str, tuple[float, float]] = {
    "gpt-5-nano": (0.05, 0.40),
    "gpt-5-mini": (0.25, 2.00),
    "gpt-5": (1.25, 10.00),
    "gpt-4.1-nano": (0.10, 0.40),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4o-mini": (0.15, 0.60),
    "text-embedding-3-small": (0.02, 0.0),
    "text-embedding-3-large": (0.13, 0.0),
}


class BudgetExceededError(RuntimeError):
    pass


@dataclass(frozen=True)
class UsageContext:
    user_id: uuid.UUID | None
    operation: str


# UsageContext is a frozen dataclass, so sharing it as the default is safe.
_current: ContextVar[UsageContext] = ContextVar(
    "usage_context", default=UsageContext(None, "other")  # noqa: B039
)


@contextmanager
def usage_context(user_id: uuid.UUID | None, operation: str):
    token = _current.set(UsageContext(user_id, operation))
    try:
        yield
    finally:
        _current.reset(token)


def price_for(model: str) -> tuple[float, float]:
    # Responses name dated snapshots (gpt-5-mini-2025-08-07): match the longest known prefix.
    for name in sorted(MODEL_PRICES, key=len, reverse=True):
        if model.startswith(name):
            return MODEL_PRICES[name]
    logger.warning("No price known for model %s; recording cost as 0", model)
    return (0.0, 0.0)


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    input_price, output_price = price_for(model)
    return (input_tokens * input_price + output_tokens * output_price) / 1_000_000


def record(kind: str, model: str, input_tokens: int, output_tokens: int, latency_ms: int | None) -> None:
    """Persist one call. Never raises: tracking must not break a user request."""
    from pdf_rag.db.models import UsageEvent
    from pdf_rag.db.session import session_scope

    context = _current.get()
    try:
        with session_scope() as session:
            session.add(UsageEvent(
                user_id=context.user_id,
                operation=context.operation,
                kind=kind,
                model=model,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cost_usd=cost_usd(model, input_tokens, output_tokens),
                latency_ms=latency_ms,
            ))
    except Exception:
        logger.exception("Could not record usage")


class UsageCallback(BaseCallbackHandler):
    """Records token usage of every chat model call (streamed or not)."""

    def __init__(self) -> None:
        self._started: dict[uuid.UUID, float] = {}

    def on_chat_model_start(self, serialized, messages, *, run_id: uuid.UUID, **kwargs: Any) -> None:
        self._started[run_id] = time.perf_counter()

    def on_llm_end(self, response: LLMResult, *, run_id: uuid.UUID, **kwargs: Any) -> None:
        started = self._started.pop(run_id, None)
        latency = int((time.perf_counter() - started) * 1000) if started else None
        for generations in response.generations:
            for generation in generations:
                message = getattr(generation, "message", None)
                usage = getattr(message, "usage_metadata", None)
                if not usage:
                    continue
                model = (getattr(message, "response_metadata", {}) or {}).get(
                    "model_name", get_settings().openai_chat_model
                )
                record("chat", model, usage.get("input_tokens", 0), usage.get("output_tokens", 0), latency)

    def on_llm_error(self, error: BaseException, *, run_id: uuid.UUID, **kwargs: Any) -> None:
        self._started.pop(run_id, None)


@lru_cache
def _encoding():
    import tiktoken

    return tiktoken.get_encoding("cl100k_base")


class TrackedOpenAIEmbeddings(OpenAIEmbeddings):
    """OpenAI embeddings that record token counts (the API client does not report them)."""

    def _track(self, texts: list[str], started: float) -> None:
        tokens = sum(len(_encoding().encode(text)) for text in texts)
        record("embedding", self.model, tokens, 0, int((time.perf_counter() - started) * 1000))

    def embed_documents(self, texts: list[str], chunk_size: int | None = None, **kwargs) -> list[list[float]]:
        started = time.perf_counter()
        vectors = super().embed_documents(texts, chunk_size, **kwargs)
        self._track(texts, started)
        return vectors

    def embed_query(self, text: str, **kwargs) -> list[float]:
        started = time.perf_counter()
        vector = super().embed_query(text, **kwargs)
        self._track([text], started)
        return vector


# ---------------------------------------------------------------- reporting


def month_start() -> datetime:
    now = datetime.now(UTC)
    return now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)


def spent_this_month() -> float:
    from pdf_rag.db.models import UsageEvent
    from pdf_rag.db.session import session_scope

    with session_scope() as session:
        total = session.scalar(
            select(func.coalesce(func.sum(UsageEvent.cost_usd), 0)).where(
                UsageEvent.created_at >= month_start()
            )
        )
    return float(total)


def check_budget() -> None:
    """Refuse new OpenAI work once this month's spend (all users) reaches BUDGET_USD."""
    budget = get_settings().budget_usd
    if budget is None:
        return
    spent = spent_this_month()
    if spent >= budget:
        raise BudgetExceededError(
            f"Monthly OpenAI budget of ${budget:.2f} reached (spent ${spent:.4f}). "
            "Raise BUDGET_USD to continue."
        )
