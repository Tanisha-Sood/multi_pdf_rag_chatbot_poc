"""MCP server: expose one user's PDF library as tools for Claude Desktop, Cursor, etc.

    PDF_RAG_USER_EMAIL=you@example.com pdf-rag-mcp            # stdio (desktop clients)
    PDF_RAG_USER_EMAIL=you@example.com pdf-rag-mcp --http     # streamable HTTP on :8765/mcp
"""

import argparse
import os
import uuid
from functools import lru_cache

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations

from pdf_rag.core.logging import get_logger
from pdf_rag.retrieval.search import search
from pdf_rag.services import auth, documents
from pdf_rag.services.chat import answer_question
from pdf_rag.services.comparator import compare_pdfs
from pdf_rag.services.summarizer import summarize_pdf

logger = get_logger(__name__)

USER_ENV = "PDF_RAG_USER_EMAIL"
READ_ONLY = ToolAnnotations(read_only_hint=True, open_world_hint=False)

server = MCPServer(
    name="pdf-rag",
    log_level="WARNING",
    title="Multi-PDF RAG",
    instructions=(
        "Tools over the user's private PDF library. Prefer `search_documents` to fetch "
        "cited excerpts and answer yourself; use `ask` for the built-in agent's answer, "
        "`summarize_document` / `compare_documents` for whole-document tasks. "
        "Call `list_documents` first to learn the exact filenames."
    ),
)


@lru_cache
def current_user_id() -> uuid.UUID:
    email = os.environ.get(USER_ENV)
    if not email:
        raise RuntimeError(f"Set {USER_ENV} to the account whose PDFs this server should use.")
    user = auth.get_user_by_email(email)
    if user is None:
        raise RuntimeError(f"No account for {email}. Create one in the app first.")
    return user.id


@server.tool(annotations=READ_ONLY)
def list_documents() -> list[dict]:
    """List the user's PDFs with page and chunk counts."""
    return [
        {"filename": d["filename"], "pages": d["total_pages"], "chunks": d["total_chunks"]}
        for d in documents.list_documents(current_user_id())
        if d["indexed"]
    ]


@server.tool(annotations=READ_ONLY)
def search_documents(query: str, filename: str | None = None, k: int = 5) -> list[dict]:
    """Hybrid (semantic + keyword) search over the PDFs, reranked.

    Returns excerpts with filename and 1-based page so answers can cite them.
    Pass `filename` to search a single PDF.
    """
    hits = search(query, current_user_id(), filename, k=max(1, min(k, 20)))
    return [
        {
            "filename": hit.metadata["source"],
            "page": hit.metadata["page"] + 1,
            "score": round(hit.metadata["score"], 4),
            "text": hit.page_content,
        }
        for hit in hits
    ]


@server.tool(annotations=READ_ONLY)
def ask(question: str, filename: str | None = None) -> dict:
    """Ask the app's RAG agent; returns its answer, cited sources and reasoning steps."""
    result = answer_question(current_user_id(), question, filename)
    return {
        "answer": result["answer"],
        "sources": result["sources"],
        "agent_steps": result["agent_steps"],
    }


@server.tool(annotations=READ_ONLY)
def summarize_document(filename: str) -> str:
    """Structured summary of one whole PDF."""
    return summarize_pdf(current_user_id(), filename)


@server.tool(annotations=READ_ONLY)
def compare_documents(filename_1: str, filename_2: str) -> str:
    """Similarities and differences between two PDFs."""
    return compare_pdfs(current_user_id(), filename_1, filename_2)["comparison"]


def main() -> None:
    parser = argparse.ArgumentParser(description="PDF RAG MCP server")
    parser.add_argument("--http", action="store_true", help="serve streamable HTTP instead of stdio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    current_user_id()  # fail fast on a missing or unknown account
    if args.http:
        server.run("streamable-http", host=args.host, port=args.port)
    else:
        server.run("stdio")


if __name__ == "__main__":
    main()
