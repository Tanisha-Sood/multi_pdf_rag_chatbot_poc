import uuid

from pydantic import BaseModel, EmailStr, Field


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, description="Question about the uploaded PDFs")
    filename: str | None = Field(None, description="Restrict the search to one PDF")


class Source(BaseModel):
    filename: str
    page: int | None


class ChatResponse(BaseModel):
    answer: str
    sources: list[Source]
    retrieved_contexts: list[str]


class DocumentInfo(BaseModel):
    filename: str
    size_kb: float
    indexed: bool
    total_pages: int | None
    total_chunks: int


class UploadResponse(BaseModel):
    message: str
    document_id: str
    filename: str
    total_pages: int
    total_chunks: int


class DeleteResponse(BaseModel):
    message: str
    vectors_removed: int


class CompareRequest(BaseModel):
    filenames: list[str] = Field(..., min_length=2, max_length=2)


class CompareResponse(BaseModel):
    pdf_1: str
    pdf_2: str
    comparison: str


class SummarizeRequest(BaseModel):
    filenames: list[str] = Field(..., min_length=1)


class SummarizeResponse(BaseModel):
    summaries: dict[str, str]


class RegisterRequest(BaseModel):
    email: EmailStr
    password: str = Field(..., min_length=8, max_length=128)


class UserInfo(BaseModel):
    id: uuid.UUID
    email: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
