import json
import uuid
from collections.abc import Iterator

from fastapi import APIRouter, status
from fastapi.responses import StreamingResponse
from openai import APIError

from pdf_rag.api.deps import CurrentUser
from pdf_rag.api.schemas import ChatMessageInfo, ChatRequest, ChatResponse, ChatSessionInfo
from pdf_rag.core.logging import get_logger
from pdf_rag.core.usage import BudgetExceededError
from pdf_rag.services import chat_history
from pdf_rag.services.chat import answer_question, stream_answer

router = APIRouter(tags=["chat"])
logger = get_logger(__name__)


@router.post("/chat", response_model=ChatResponse)
def chat(user: CurrentUser, request: ChatRequest):
    return answer_question(user.id, request.question, request.filename, request.session_id)


def _sse(events: Iterator[dict]) -> Iterator[str]:
    try:
        for event in events:
            yield f"data: {json.dumps(event, default=str)}\n\n"
    except (ValueError, FileNotFoundError, APIError, BudgetExceededError) as error:
        message = error.message if isinstance(error, APIError) else str(error)
        yield f"data: {json.dumps({'type': 'error', 'detail': message})}\n\n"
    except Exception:
        logger.exception("Streaming chat failed")
        yield f"data: {json.dumps({'type': 'error', 'detail': 'Internal error while answering.'})}\n\n"


@router.post(
    "/chat/stream",
    response_class=StreamingResponse,
    responses={200: {"content": {"text/event-stream": {}}}},
)
def chat_stream(user: CurrentUser, request: ChatRequest):
    """Server-Sent Events: `session`, then `step` / `token` events, then `done` (or `error`)."""
    events = stream_answer(user.id, request.question, request.filename, request.session_id)
    return StreamingResponse(
        _sse(events),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.get("/chat/sessions", response_model=list[ChatSessionInfo])
def list_sessions(user: CurrentUser):
    return chat_history.list_sessions(user.id)


@router.get("/chat/sessions/{session_id}/messages", response_model=list[ChatMessageInfo])
def get_messages(user: CurrentUser, session_id: uuid.UUID):
    return chat_history.get_messages(user.id, session_id)


@router.delete("/chat/sessions/{session_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_session(user: CurrentUser, session_id: uuid.UUID):
    chat_history.delete_session(user.id, session_id)
