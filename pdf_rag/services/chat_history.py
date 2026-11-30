import uuid

from sqlalchemy import func, select

from pdf_rag.db.models import ChatMessage, ChatSession
from pdf_rag.db.session import session_scope

TITLE_LENGTH = 60


class SessionNotFoundError(FileNotFoundError):
    pass


def _owned(session, user_id: uuid.UUID, session_id: uuid.UUID) -> ChatSession:
    chat = session.get(ChatSession, session_id)
    if chat is None or chat.user_id != user_id:
        raise SessionNotFoundError("Chat session not found.")
    return chat


def create_session(user_id: uuid.UUID, title: str = "New chat") -> dict:
    with session_scope() as session:
        chat = ChatSession(user_id=user_id, title=title[:TITLE_LENGTH])
        session.add(chat)
        session.flush()
        return _session_dict(chat)


def list_sessions(user_id: uuid.UUID) -> list[dict]:
    with session_scope() as session:
        chats = session.scalars(
            select(ChatSession)
            .where(ChatSession.user_id == user_id)
            .order_by(ChatSession.updated_at.desc())
        )
        return [_session_dict(c) for c in chats]


def get_messages(user_id: uuid.UUID, session_id: uuid.UUID) -> list[dict]:
    with session_scope() as session:
        chat = _owned(session, user_id, session_id)
        return [_message_dict(m) for m in chat.messages]


def recent_history(user_id: uuid.UUID, session_id: uuid.UUID, limit: int) -> list[tuple[str, str]]:
    """Last `limit` messages as (role, content), oldest first."""
    messages = get_messages(user_id, session_id)
    return [(m["role"], m["content"]) for m in messages[-limit:]]


def add_exchange(
    user_id: uuid.UUID, session_id: uuid.UUID, question: str, answer: str, sources: list[dict]
) -> None:
    with session_scope() as session:
        chat = _owned(session, user_id, session_id)
        if not chat.messages:
            chat.title = question.strip()[:TITLE_LENGTH]
        chat.updated_at = func.now()
        chat.messages.append(ChatMessage(role="user", content=question))
        chat.messages.append(ChatMessage(role="assistant", content=answer, sources=sources))


def delete_session(user_id: uuid.UUID, session_id: uuid.UUID) -> None:
    with session_scope() as session:
        session.delete(_owned(session, user_id, session_id))


def _session_dict(chat: ChatSession) -> dict:
    return {"id": chat.id, "title": chat.title, "updated_at": chat.updated_at}


def _message_dict(message: ChatMessage) -> dict:
    return {
        "role": message.role,
        "content": message.content,
        "sources": message.sources or [],
        "created_at": message.created_at,
    }
