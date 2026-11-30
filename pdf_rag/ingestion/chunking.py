from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from pdf_rag.core.config import get_settings


def split_documents(documents: list[Document]) -> list[Document]:
    if not documents:
        raise ValueError("No documents provided for chunking.")

    settings = get_settings()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        add_start_index=True,
    )
    chunks = splitter.split_documents(documents)
    if not chunks:
        raise ValueError("No text chunks were generated.")
    return chunks


def split_text(text: str, chunk_size: int) -> list[str]:
    """Split long text on natural boundaries (used for map-reduce summaries)."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=0)
    return splitter.split_text(text)
