import pytest

from pdf_rag.ingestion.loader import load_pdf


def test_load_pdf_extracts_pages(tmp_path, sample_pdf_bytes):
    path = tmp_path / "sample.pdf"
    path.write_bytes(sample_pdf_bytes)

    pages = load_pdf(path)

    assert [p.metadata for p in pages] == [
        {"source": "sample.pdf", "page": 0},
        {"source": "sample.pdf", "page": 1},
    ]
    assert "Retrieval-Augmented Generation" in pages[0].page_content


def test_load_pdf_rejects_garbage(tmp_path):
    bad = tmp_path / "bad.pdf"
    bad.write_bytes(b"%PDF-1.4 garbage")
    with pytest.raises(ValueError):
        load_pdf(bad)
