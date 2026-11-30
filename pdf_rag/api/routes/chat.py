from fastapi import APIRouter

from pdf_rag.api.deps import CurrentUser
from pdf_rag.api.schemas import ChatRequest, ChatResponse
from pdf_rag.services.chat import answer_question

router = APIRouter(tags=["chat"])


@router.post("/chat", response_model=ChatResponse)
def chat(user: CurrentUser, request: ChatRequest):
    return answer_question(user.id, request.question, request.filename)
