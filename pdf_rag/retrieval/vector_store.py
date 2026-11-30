from functools import lru_cache

from langchain_chroma import Chroma
from langchain_core.documents import Document

from pdf_rag.core.config import get_settings
from pdf_rag.core.llm import get_embeddings


@lru_cache
def get_vector_store() -> Chroma:
    settings = get_settings()
    return Chroma(
        collection_name=settings.collection_name,
        embedding_function=get_embeddings(),
        persist_directory=str(settings.chroma_dir),
        collection_metadata={"embedding_model": settings.openai_embedding_model},
    )


def add_chunks(chunks: list[Document]) -> None:
    ids = [
        f"{c.metadata['document_id']}:{c.metadata.get('page', 0)}:{c.metadata.get('start_index', i)}"
        for i, c in enumerate(chunks)
    ]
    get_vector_store().add_documents(chunks, ids=ids)


def delete_source(filename: str) -> int:
    store = get_vector_store()
    ids = store.get(where={"source": filename}, include=[]).get("ids", [])
    if ids:
        store.delete(ids=ids)
    return len(ids)


def indexed_sources() -> set[str]:
    metadatas = get_vector_store().get(include=["metadatas"]).get("metadatas") or []
    return {m["source"] for m in metadatas if m and "source" in m}


def get_retriever(filename: str | None = None):
    search_kwargs: dict = {"k": get_settings().top_k}
    if filename:
        search_kwargs["filter"] = {"source": filename}
    return get_vector_store().as_retriever(search_kwargs=search_kwargs)
