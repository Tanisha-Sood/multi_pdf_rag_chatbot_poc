import uuid

from fastapi import APIRouter, status

from pdf_rag.api.deps import CurrentUser
from pdf_rag.api.schemas import ChatMessageInfo, ChatRequest, ChatResponse, ChatSessionInfo
from pdf_rag.services import chat_history
from pdf_rag.services.chat import answer_question

router = APIRouter(tags=["chat"])


@router.post("/chat", response_model=ChatResponse)
def chat(user: CurrentUser, request: ChatRequest):
    return answer_question(user.id, request.question, request.filename, request.session_id)


@router.get("/chat/sessions", response_model=list[ChatSessionInfo])
def list_sessions(user: CurrentUser):
    return chat_history.list_sessions(user.id)


@router.get("/chat/sessions/{session_id}/messages", response_model=list[ChatMessageInfo])
def get_messages(user: CurrentUser, session_id: uuid.UUID):
    return chat_history.get_messages(user.id, session_id)


@router.delete("/chat/sessions/{session_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_session(user: CurrentUser, session_id: uuid.UUID):
    chat_history.delete_session(user.id, session_id)
