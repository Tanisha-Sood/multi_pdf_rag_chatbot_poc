import pytest
from pdf_factory import make_scanned_pdf

from pdf_rag.ingestion import ocr
from pdf_rag.ingestion.loader import EmptyPDFError, load_pdf

needs_tesseract = pytest.mark.skipif(
    not ocr.tesseract_available(), reason="Tesseract not installed (it is in CI and Docker)"
)


def test_load_pdf_extracts_pages(tmp_path, sample_pdf_bytes):
    path = tmp_path / "sample.pdf"
    path.write_bytes(sample_pdf_bytes)

    pages = load_pdf(path)

    assert [p.metadata for p in pages] == [
        {"source": "sample.pdf", "page": 0, "ocr": False},
        {"source": "sample.pdf", "page": 1, "ocr": False},
    ]
    assert "Retrieval-Augmented Generation" in pages[0].page_content


def test_load_pdf_rejects_garbage(tmp_path):
    bad = tmp_path / "bad.pdf"
    bad.write_bytes(b"%PDF-1.4 garbage")
    with pytest.raises(ValueError):
        load_pdf(bad)


def test_needs_ocr_threshold():
    assert ocr.needs_ocr("  \n ")
    assert ocr.needs_ocr("Page 3")
    assert not ocr.needs_ocr("This page has plenty of real extractable text on it.")


def test_scanned_pdf_without_tesseract_gives_clear_error(tmp_path, monkeypatch):
    monkeypatch.setattr(ocr, "tesseract_available", lambda: False)
    path = tmp_path / "scan.pdf"
    path.write_bytes(make_scanned_pdf())

    with pytest.raises(EmptyPDFError, match="Tesseract is not installed"):
        load_pdf(path)


@needs_tesseract
def test_scanned_pdf_is_read_with_ocr(tmp_path):
    path = tmp_path / "scan.pdf"
    path.write_bytes(make_scanned_pdf())

    [page] = load_pdf(path)

    assert page.metadata["ocr"] is True
    assert "invoice" in page.page_content.lower()
    assert "4521" in page.page_content
