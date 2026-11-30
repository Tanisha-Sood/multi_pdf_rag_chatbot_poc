import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from openai import APIError
from prometheus_fastapi_instrumentator import Instrumentator

from pdf_rag import __version__
from pdf_rag.api.routes import auth, chat, documents, usage
from pdf_rag.core.config import DEV_JWT_SECRET, get_settings
from pdf_rag.core.logging import get_logger
from pdf_rag.core.usage import BudgetExceededError
from pdf_rag.services.documents import DuplicateDocumentError

logger = get_logger(__name__)
access_logger = get_logger("pdf_rag.access")


@asynccontextmanager
async def lifespan(_: FastAPI):
    if get_settings().jwt_secret == DEV_JWT_SECRET:
        logger.warning("JWT_SECRET is the development default; set it in .env before deploying.")
    yield


app = FastAPI(
    title="Multi-PDF RAG API",
    description=(
        "Upload PDFs, then chat with, summarize and compare them "
        "(OpenAI + LangGraph + PostgreSQL/pgvector). Authenticate with /auth/token."
    ),
    version=__version__,
    lifespan=lifespan,
)
app.include_router(auth.router)
app.include_router(documents.router)
app.include_router(chat.router)
app.include_router(usage.router)

# Prometheus metrics (request counts, latency histograms) at /metrics.
Instrumentator(excluded_handlers=["/metrics", "/health"]).instrument(app).expose(
    app, include_in_schema=False
)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    """Give every request an ID (echoed as X-Request-ID) and log its latency."""
    request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
    started = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - started) * 1000
    response.headers["X-Request-ID"] = request_id
    if request.url.path not in ("/health", "/metrics"):
        access_logger.info(
            "%s %s %s %.0fms id=%s",
            request.method, request.url.path, response.status_code, elapsed_ms, request_id,
        )
    return response


@app.exception_handler(FileNotFoundError)
async def not_found_handler(_: Request, error: FileNotFoundError):
    return JSONResponse(status_code=404, content={"detail": str(error)})


@app.exception_handler(DuplicateDocumentError)
async def duplicate_handler(_: Request, error: Exception):
    return JSONResponse(status_code=409, content={"detail": str(error)})


@app.exception_handler(ValueError)
async def bad_request_handler(_: Request, error: ValueError):
    return JSONResponse(status_code=400, content={"detail": str(error)})


@app.exception_handler(BudgetExceededError)
async def budget_handler(_: Request, error: BudgetExceededError):
    return JSONResponse(status_code=402, content={"detail": str(error)})


@app.exception_handler(APIError)
async def openai_error_handler(_: Request, error: APIError):
    logger.exception("OpenAI request failed")
    return JSONResponse(status_code=502, content={"detail": f"OpenAI error: {error.message}"})


@app.get("/health", tags=["meta"])
def health():
    return {"status": "healthy", "version": __version__}
