import uuid

import pytest
from langchain_core.documents import Document

from pdf_rag.ingestion.chunking import split_documents
from pdf_rag.utils import InvalidFilenameError, existing_upload_path, safe_pdf_name


@pytest.mark.parametrize("name", ["report.pdf", "My Resume 1.PDF"])
def test_safe_pdf_name_accepts_plain_names(name):
    assert safe_pdf_name(name) == name


@pytest.mark.parametrize(
    "name", ["", "../config.py", "../../etc/passwd.pdf", "sub/dir.pdf", ".env", "notes.txt"]
)
def test_safe_pdf_name_rejects_unsafe_names(name):
    with pytest.raises(InvalidFilenameError):
        safe_pdf_name(name)


def test_existing_upload_path_missing_file():
    with pytest.raises(FileNotFoundError):
        existing_upload_path(uuid.uuid4(), "missing.pdf")


def test_split_documents_keeps_metadata():
    page = Document(page_content="word " * 600, metadata={"source": "a.pdf", "page": 0})
    chunks = split_documents([page])
    assert len(chunks) > 1
    assert all(c.metadata["source"] == "a.pdf" for c in chunks)
    assert all("start_index" in c.metadata for c in chunks)


def test_split_documents_rejects_empty():
    with pytest.raises(ValueError):
        split_documents([])
