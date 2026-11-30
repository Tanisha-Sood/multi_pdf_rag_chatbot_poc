import os
import tempfile
from pathlib import Path

import pytest

# Must run before any pdf_rag module is imported, so nothing touches the real data/ or logs/.
_SESSION_DIR = Path(tempfile.mkdtemp(prefix="pdf_rag_tests_"))
os.environ["OPENAI_API_KEY"] = "test-key"
os.environ["LOG_DIR"] = str(_SESSION_DIR / "logs")
os.environ["DATA_DIR"] = str(_SESSION_DIR / "data")

from pdf_rag.core.config import get_settings  # noqa: E402


@pytest.fixture(autouse=True)
def isolated_settings(tmp_path, monkeypatch):
    """Give every test its own empty data directory."""
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    get_settings.cache_clear()
    yield get_settings()
    get_settings.cache_clear()
