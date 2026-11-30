import uuid
from pathlib import Path

from pdf_rag.core.config import get_settings


class InvalidFilenameError(ValueError):
    pass


def safe_pdf_name(filename: str) -> str:
    """Reject anything that is not a bare `*.pdf` name (blocks `../` path traversal)."""
    if not filename or Path(filename).name != filename or filename.startswith("."):
        raise InvalidFilenameError(f"Invalid PDF filename: {filename!r}")
    if not filename.lower().endswith(".pdf"):
        raise InvalidFilenameError("Only PDF files are allowed.")
    return filename


def user_upload_dir(user_id: uuid.UUID) -> Path:
    path = get_settings().upload_dir / str(user_id)
    path.mkdir(parents=True, exist_ok=True)
    return path


def upload_path(user_id: uuid.UUID, filename: str) -> Path:
    return user_upload_dir(user_id) / safe_pdf_name(filename)


def existing_upload_path(user_id: uuid.UUID, filename: str) -> Path:
    path = upload_path(user_id, filename)
    if not path.is_file():
        raise FileNotFoundError(f"PDF not found: {filename}")
    return path
