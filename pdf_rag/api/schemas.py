import uuid
from datetime import datetime

from pydantic import BaseModel, EmailStr, Field


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, description="Question about the uploaded PDFs")
    filename: str | None = Field(None, description="Restrict the search to one PDF")
    session_id: uuid.UUID | None = Field(None, description="Continue this chat; omit to start a new one")


class Source(BaseModel):
    filename: str
    page: int | None


class ChatResponse(BaseModel):
    session_id: uuid.UUID
    answer: str
    sources: list[Source]
    route: str = Field(description="Action the agent chose: search, summarize, compare or general")
    search_query: str
    agent_steps: list[str]
    retrieved_contexts: list[str]


class ChatSessionInfo(BaseModel):
    id: uuid.UUID
    title: str
    updated_at: datetime


class ChatMessageInfo(BaseModel):
    role: str
    content: str
    sources: list[Source]
    created_at: datetime


class DocumentInfo(BaseModel):
    filename: str
    size_kb: float
    indexed: bool
    total_pages: int | None
    total_chunks: int
    ocr_pages: int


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


class OperationUsage(BaseModel):
    operation: str
    cost_usd: float
    input_tokens: int
    output_tokens: int
    calls: int


class DailyUsage(BaseModel):
    date: str
    cost_usd: float
    calls: int


class UsageReport(BaseModel):
    days: int
    total_cost_usd: float
    input_tokens: int
    output_tokens: int
    calls: int
    avg_llm_latency_ms: int | None
    by_operation: list[OperationUsage]
    by_day: list[DailyUsage]
    budget_usd: float | None
    spent_this_month_usd: float
