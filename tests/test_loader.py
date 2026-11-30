from pathlib import Path

import pytest

from pdf_rag.ingestion.loader import load_pdf

SAMPLE_PDF = Path(__file__).resolve().parents[1] / "data" / "uploads" / "RAG pdf.pdf"


@pytest.mark.skipif(not SAMPLE_PDF.exists(), reason="sample PDF not available")
def test_load_pdf_extracts_pages():
    pages = load_pdf(SAMPLE_PDF)
    assert pages
    assert pages[0].metadata == {"source": "RAG pdf.pdf", "page": pages[0].metadata["page"]}
    assert all(p.page_content.strip() for p in pages)


def test_load_pdf_rejects_garbage(tmp_path):
    bad = tmp_path / "bad.pdf"
    bad.write_bytes(b"%PDF-1.4 garbage")
    with pytest.raises(ValueError):
        load_pdf(bad)
