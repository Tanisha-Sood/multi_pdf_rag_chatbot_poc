from fastapi import APIRouter, File, UploadFile
from fastapi.concurrency import run_in_threadpool

from pdf_rag.api.deps import CurrentUser
from pdf_rag.api.schemas import (
    CompareRequest,
    CompareResponse,
    DeleteResponse,
    DocumentInfo,
    SummarizeRequest,
    SummarizeResponse,
    UploadResponse,
)
from pdf_rag.services import documents
from pdf_rag.services.comparator import compare_pdfs
from pdf_rag.services.summarizer import summarize_pdfs

router = APIRouter(tags=["documents"])


@router.get("/documents", response_model=list[DocumentInfo])
def list_documents(user: CurrentUser):
    return documents.list_documents(user.id)


@router.post("/documents", response_model=UploadResponse, status_code=201)
async def upload_document(user: CurrentUser, file: UploadFile = File(...)):
    data = await file.read()
    result = await run_in_threadpool(documents.ingest_pdf, user.id, file.filename or "", data)
    return result.to_dict()


@router.post("/documents/reindex", response_model=list[UploadResponse])
def index_missing(user: CurrentUser):
    return [r.to_dict() for r in documents.index_missing_documents(user.id)]


@router.delete("/documents/{filename}", response_model=DeleteResponse)
def delete_document(user: CurrentUser, filename: str):
    return documents.delete_document(user.id, filename)


@router.post("/compare", response_model=CompareResponse)
def compare(user: CurrentUser, request: CompareRequest):
    return compare_pdfs(user.id, *request.filenames)


@router.post("/summarize", response_model=SummarizeResponse)
def summarize(user: CurrentUser, request: SummarizeRequest):
    return {"summaries": summarize_pdfs(user.id, request.filenames)}
