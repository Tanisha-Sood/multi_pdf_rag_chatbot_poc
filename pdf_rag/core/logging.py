"""Logging: one folder per day, e.g. logs/2026-11-30/application.log and error.log."""

import logging
import threading
from datetime import date
from pathlib import Path

from pdf_rag.core.config import get_settings

LOG_FORMAT = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


class DailyFolderFileHandler(logging.Handler):
    """Write to <log_dir>/<YYYY-MM-DD>/<filename>, switching folders at midnight."""

    def __init__(self, log_dir: Path, filename: str, level=logging.NOTSET):
        super().__init__(level)
        self.log_dir = Path(log_dir)
        self.filename = filename
        self._day: date | None = None
        self._stream = None
        self._switch_lock = threading.Lock()

    def _current_stream(self):
        today = date.today()
        if today != self._day:
            with self._switch_lock:
                if today != self._day:
                    if self._stream:
                        self._stream.close()
                    folder = self.log_dir / today.isoformat()
                    folder.mkdir(parents=True, exist_ok=True)
                    self._stream = open(folder / self.filename, "a", encoding="utf-8")  # noqa: SIM115 (kept open until close())
                    self._day = today
        return self._stream

    def emit(self, record: logging.LogRecord) -> None:
        try:
            stream = self._current_stream()
            stream.write(self.format(record) + "\n")
            stream.flush()
        except Exception:
            self.handleError(record)

    def close(self) -> None:
        with self._switch_lock:
            if self._stream:
                self._stream.close()
                self._stream = None
        super().close()


def _configure_root() -> logging.Logger:
    root = logging.getLogger("pdf_rag")
    if root.handlers:
        return root

    formatter = logging.Formatter(LOG_FORMAT, datefmt=DATE_FORMAT)
    log_dir = get_settings().log_dir
    root.setLevel(logging.INFO)
    root.propagate = False

    for filename, level in (("application.log", logging.INFO), ("error.log", logging.ERROR)):
        handler = DailyFolderFileHandler(log_dir, filename, level)
        handler.setFormatter(formatter)
        root.addHandler(handler)

    console = logging.StreamHandler()
    console.setLevel(logging.WARNING)
    console.setFormatter(formatter)
    root.addHandler(console)
    return root


def get_logger(name: str) -> logging.Logger:
    """Return a child of the `pdf_rag` logger, e.g. get_logger(__name__)."""
    _configure_root()
    return logging.getLogger(name if name.startswith("pdf_rag") else f"pdf_rag.{name}")
