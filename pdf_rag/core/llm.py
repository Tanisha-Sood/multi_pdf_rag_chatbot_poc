from functools import lru_cache

from langchain_openai import ChatOpenAI

from pdf_rag.core.config import get_settings
from pdf_rag.core.usage import TrackedOpenAIEmbeddings, UsageCallback

REASONING_MODEL_PREFIXES = ("gpt-5", "o1", "o3", "o4")


def _is_reasoning_model(model: str) -> bool:
    return model.startswith(REASONING_MODEL_PREFIXES)


def _chat_model(reasoning_effort: str | None) -> ChatOpenAI:
    settings = get_settings()
    kwargs = {
        "model": settings.openai_chat_model,
        "api_key": settings.openai_api_key,
        "base_url": settings.openai_base_url,
        "max_retries": 3,
        "timeout": 120,
        # Report token usage on streamed responses too (needed for cost tracking).
        "stream_usage": True,
        "callbacks": [UsageCallback()],
    }
    if settings.openai_temperature is not None:
        kwargs["temperature"] = settings.openai_temperature
    if reasoning_effort and _is_reasoning_model(settings.openai_chat_model):
        kwargs["reasoning_effort"] = reasoning_effort
    return ChatOpenAI(**kwargs)


@lru_cache
def get_llm() -> ChatOpenAI:
    """Model for user-facing answers, summaries and comparisons."""
    return _chat_model(get_settings().answer_reasoning_effort)


@lru_cache
def get_fast_llm() -> ChatOpenAI:
    """Same model with minimal reasoning, for routing, grading and query rewriting."""
    return _chat_model(get_settings().fast_reasoning_effort)


@lru_cache
def get_embeddings() -> TrackedOpenAIEmbeddings:
    settings = get_settings()
    return TrackedOpenAIEmbeddings(
        model=settings.openai_embedding_model,
        api_key=settings.openai_api_key,
        base_url=settings.openai_base_url,
    )
