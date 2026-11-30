import uuid
from datetime import UTC, datetime, timedelta

import jwt
from pwdlib import PasswordHash
from sqlalchemy import func, select

from pdf_rag.core.config import get_settings
from pdf_rag.core.logging import get_logger
from pdf_rag.db.models import User
from pdf_rag.db.session import session_scope

logger = get_logger(__name__)
_password_hash = PasswordHash.recommended()  # argon2id

MIN_PASSWORD_LENGTH = 8
JWT_ALGORITHM = "HS256"


class AuthError(Exception):
    pass


class EmailTakenError(ValueError):
    pass


def _normalize(email: str) -> str:
    return email.strip().lower()


def register_user(email: str, password: str) -> User:
    if len(password) < MIN_PASSWORD_LENGTH:
        raise ValueError(f"Password must be at least {MIN_PASSWORD_LENGTH} characters.")
    email = _normalize(email)
    with session_scope() as session:
        if session.scalar(select(User.id).where(func.lower(User.email) == email)):
            raise EmailTakenError("An account with this email already exists.")
        user = User(email=email, password_hash=_password_hash.hash(password))
        session.add(user)
        session.flush()
    logger.info("Registered user %s", user.id)
    return user


def authenticate(email: str, password: str) -> User:
    with session_scope() as session:
        user = session.scalar(select(User).where(User.email == _normalize(email)))
    if user is None or not _password_hash.verify(password, user.password_hash):
        raise AuthError("Incorrect email or password.")
    return user


def get_user(user_id: uuid.UUID) -> User | None:
    with session_scope() as session:
        return session.get(User, user_id)


def get_user_by_email(email: str) -> User | None:
    with session_scope() as session:
        return session.scalar(select(User).where(User.email == _normalize(email)))


def create_access_token(user: User) -> str:
    settings = get_settings()
    now = datetime.now(UTC)
    payload = {
        "sub": str(user.id),
        "iat": now,
        "exp": now + timedelta(minutes=settings.jwt_expire_minutes),
    }
    return jwt.encode(payload, settings.jwt_secret, algorithm=JWT_ALGORITHM)


def user_from_token(token: str) -> User:
    try:
        payload = jwt.decode(token, get_settings().jwt_secret, algorithms=[JWT_ALGORITHM])
        user = get_user(uuid.UUID(payload["sub"]))
    except (jwt.PyJWTError, KeyError, ValueError) as error:
        raise AuthError("Invalid or expired token.") from error
    if user is None:
        raise AuthError("User no longer exists.")
    return user
