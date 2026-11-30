import logging
from logging.handlers import RotatingFileHandler

from pdf_rag.core.config import get_settings

LOG_FORMAT = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def _file_handler(path, level):
    handler = RotatingFileHandler(
        path, maxBytes=2 * 1024 * 1024, backupCount=3, encoding="utf-8"
    )
    handler.setLevel(level)
    handler.setFormatter(logging.Formatter(LOG_FORMAT, datefmt=DATE_FORMAT))
    return handler


def _configure_root() -> logging.Logger:
    root = logging.getLogger("pdf_rag")
    if root.handlers:
        return root

    log_dir = get_settings().log_dir
    root.setLevel(logging.INFO)
    root.propagate = False
    root.addHandler(_file_handler(log_dir / "application.log", logging.INFO))
    root.addHandler(_file_handler(log_dir / "error.log", logging.ERROR))

    console = logging.StreamHandler()
    console.setLevel(logging.WARNING)
    console.setFormatter(logging.Formatter(LOG_FORMAT, datefmt=DATE_FORMAT))
    root.addHandler(console)
    return root


def get_logger(name: str) -> logging.Logger:
    """Return a child of the `pdf_rag` logger, e.g. get_logger(__name__)."""
    _configure_root()
    return logging.getLogger(name if name.startswith("pdf_rag") else f"pdf_rag.{name}")
