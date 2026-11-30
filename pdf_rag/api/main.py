from fastapi import FastAPI, File, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from openai import APIError

from pdf_rag import __version__
from pdf_rag.api.schemas import (
    ChatRequest,
    ChatResponse,
    CompareRequest,
    CompareResponse,
    DeleteResponse,
    DocumentInfo,
    SummarizeRequest,
    SummarizeResponse,
    UploadResponse,
)
from pdf_rag.core.logging import get_logger
from pdf_rag.services import documents
from pdf_rag.services.chat import answer_question
from pdf_rag.services.comparator import compare_pdfs
from pdf_rag.services.summarizer import summarize_pdfs

logger = get_logger(__name__)

app = FastAPI(
    title="Multi-PDF RAG API",
    description="Upload PDFs, then chat with, summarize and compare them (OpenAI + LangGraph + ChromaDB).",
    version=__version__,
)


@app.exception_handler(FileNotFoundError)
async def not_found_handler(_: Request, error: FileNotFoundError):
    return JSONResponse(status_code=404, content={"detail": str(error)})


@app.exception_handler(documents.DuplicateDocumentError)
async def duplicate_handler(_: Request, error: Exception):
    return JSONResponse(status_code=409, content={"detail": str(error)})


@app.exception_handler(ValueError)
async def bad_request_handler(_: Request, error: ValueError):
    return JSONResponse(status_code=400, content={"detail": str(error)})


@app.exception_handler(APIError)
async def openai_error_handler(_: Request, error: APIError):
    logger.exception("OpenAI request failed")
    return JSONResponse(status_code=502, content={"detail": f"OpenAI error: {error.message}"})


@app.get("/health")
def health():
    return {"status": "healthy", "version": __version__}


@app.get("/documents", response_model=list[DocumentInfo])
def list_documents():
    return documents.list_documents()


@app.post("/documents", response_model=UploadResponse, status_code=201)
async def upload_document(file: UploadFile = File(...)):
    data = await file.read()
    result = await run_in_threadpool(documents.ingest_pdf, file.filename or "", data)
    return result.to_dict()


@app.delete("/documents/{filename}", response_model=DeleteResponse)
def delete_document(filename: str):
    return documents.delete_document(filename)


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    return answer_question(request.question, request.filename)


@app.post("/compare", response_model=CompareResponse)
def compare(request: CompareRequest):
    return compare_pdfs(*request.filenames)


@app.post("/summarize", response_model=SummarizeResponse)
def summarize(request: SummarizeRequest):
    return {"summaries": summarize_pdfs(request.filenames)}
