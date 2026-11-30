import os
import tempfile
from pathlib import Path

import pytest

# Must run before any pdf_rag module is imported, so nothing touches real data, logs or DB.
_SESSION_DIR = Path(tempfile.mkdtemp(prefix="pdf_rag_tests_"))
os.environ["OPENAI_API_KEY"] = "test-key"
os.environ["LOG_DIR"] = str(_SESSION_DIR / "logs")
os.environ["DATA_DIR"] = str(_SESSION_DIR / "data")
os.environ["RERANKER"] = "none"  # tests that need it opt in
os.environ["DATABASE_URL"] = os.environ.get(
    "TEST_DATABASE_URL", "postgresql+psycopg://rag:rag@localhost:5432/rag_test"
)

from langchain_core.embeddings import DeterministicFakeEmbedding  # noqa: E402
from sqlalchemy import text  # noqa: E402

from pdf_rag.core import llm  # noqa: E402
from pdf_rag.core.config import get_settings  # noqa: E402
from pdf_rag.db.session import get_engine  # noqa: E402


def _database_available() -> bool:
    try:
        with get_engine().connect():
            return True
    except Exception:
        return False


@pytest.fixture(scope="session")
def database():
    """Fresh schema in the test database, built by running the real migrations."""
    if not _database_available():
        pytest.skip("Postgres not reachable; start it with `docker compose up -d db`")

    from pdf_rag.db.migrate import upgrade

    with get_engine().begin() as conn:
        conn.execute(text("DROP SCHEMA public CASCADE; CREATE SCHEMA public"))
    upgrade(os.environ["DATABASE_URL"])
    yield get_engine()


@pytest.fixture
def db(database):
    yield database
    with database.begin() as conn:
        tables = conn.execute(
            text("SELECT tablename FROM pg_tables WHERE schemaname = 'public' AND tablename <> 'alembic_version'")
        ).scalars().all()
        if tables:
            conn.execute(text(f"TRUNCATE {', '.join(tables)} CASCADE"))


@pytest.fixture(autouse=True)
def isolated_settings(tmp_path, monkeypatch):
    """Give every test its own empty upload directory and offline fake embeddings."""
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    get_settings.cache_clear()
    monkeypatch.setattr(llm, "get_embeddings", lambda: DeterministicFakeEmbedding(size=1536))
    yield get_settings()
    get_settings.cache_clear()


@pytest.fixture
def sample_pdf_bytes() -> bytes:
    from pdf_factory import make_text_pdf

    return make_text_pdf()


@pytest.fixture
def user(db):
    from pdf_rag.services.auth import register_user

    return register_user("alice@example.com", "correct-horse-battery")


@pytest.fixture
def other_user(db):
    from pdf_rag.services.auth import register_user

    return register_user("bob@example.com", "another-strong-pass")
