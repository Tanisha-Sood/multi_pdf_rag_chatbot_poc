import logging
from datetime import date

from pdf_rag.core import logging as log_module
from pdf_rag.core.logging import DailyFolderFileHandler


def test_daily_handler_writes_into_date_folder(tmp_path):
    handler = DailyFolderFileHandler(tmp_path, "application.log")
    handler.setFormatter(logging.Formatter("%(levelname)s | %(message)s"))
    logger = logging.getLogger("test_daily_handler")
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)

    logger.info("hello")
    handler.close()
    logger.removeHandler(handler)

    log_file = tmp_path / date.today().isoformat() / "application.log"
    assert log_file.read_text() == "INFO | hello\n"


def test_daily_handler_switches_folder_on_new_day(tmp_path, monkeypatch):
    days = iter([date(2026, 1, 1), date(2026, 1, 2)])

    class FakeDate(date):
        @classmethod
        def today(cls):
            return next(days)

    monkeypatch.setattr(log_module, "date", FakeDate)
    handler = DailyFolderFileHandler(tmp_path, "error.log")
    for message in ("first", "second"):
        handler.emit(logging.makeLogRecord({"msg": message, "levelno": logging.ERROR}))
    handler.close()

    assert (tmp_path / "2026-01-01" / "error.log").read_text().strip() == "first"
    assert (tmp_path / "2026-01-02" / "error.log").read_text().strip() == "second"
