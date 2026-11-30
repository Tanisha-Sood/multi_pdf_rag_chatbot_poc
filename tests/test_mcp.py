import asyncio
import json

import pytest

from pdf_rag import mcp_server
from pdf_rag.services import documents


@pytest.fixture
def mcp_user(user, sample_pdf_bytes, monkeypatch):
    documents.ingest_pdf(user.id, "sample.pdf", sample_pdf_bytes)
    monkeypatch.setenv(mcp_server.USER_ENV, user.email)
    mcp_server.current_user_id.cache_clear()
    yield user
    mcp_server.current_user_id.cache_clear()


def _call(name: str, **arguments):
    result = asyncio.run(mcp_server.server.call_tool(name, arguments))
    assert not result.is_error, result
    structured = result.structured_content
    if structured is not None:
        return structured.get("result", structured)
    return json.loads(result.content[0].text)


def test_tools_are_registered_and_read_only():
    tools = {t.name: t for t in asyncio.run(mcp_server.server.list_tools())}
    assert set(tools) == {
        "list_documents", "search_documents", "ask", "summarize_document", "compare_documents"
    }
    assert all(t.annotations.read_only_hint for t in tools.values())
    assert "query" in tools["search_documents"].input_schema["properties"]


def test_list_documents_tool(mcp_user):
    assert _call("list_documents") == [{"filename": "sample.pdf", "pages": 2, "chunks": 2}]


def test_search_documents_tool_returns_cited_excerpts(mcp_user):
    hits = _call("search_documents", query="HNSW index", k=1)
    assert len(hits) == 1
    assert hits[0]["filename"] == "sample.pdf"
    assert hits[0]["page"] == 2
    assert "HNSW" in hits[0]["text"]


def test_unknown_user_fails_clearly(db, monkeypatch):
    monkeypatch.setenv(mcp_server.USER_ENV, "nobody@example.com")
    mcp_server.current_user_id.cache_clear()
    with pytest.raises(RuntimeError, match="No account"):
        mcp_server.current_user_id()
    mcp_server.current_user_id.cache_clear()
