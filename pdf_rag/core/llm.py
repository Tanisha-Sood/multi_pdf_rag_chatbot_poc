from functools import lru_cache

from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from pdf_rag.core.config import get_settings


@lru_cache
def get_llm() -> ChatOpenAI:
    settings = get_settings()
    kwargs = {
        "model": settings.openai_chat_model,
        "api_key": settings.openai_api_key,
        "base_url": settings.openai_base_url,
        "max_retries": 3,
        "timeout": 120,
    }
    if settings.openai_temperature is not None:
        kwargs["temperature"] = settings.openai_temperature
    return ChatOpenAI(**kwargs)


@lru_cache
def get_embeddings() -> OpenAIEmbeddings:
    settings = get_settings()
    return OpenAIEmbeddings(
        model=settings.openai_embedding_model,
        api_key=settings.openai_api_key,
        base_url=settings.openai_base_url,
    )
