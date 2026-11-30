"""Build small PDFs on the fly so the repo needs no binary fixtures."""

from fpdf import FPDF

SAMPLE_PAGES = [
    "Retrieval-Augmented Generation (RAG) combines a retriever with a large language "
    "model. The retriever finds relevant passages and the model writes an answer "
    "grounded in them.",
    "pgvector stores embeddings inside PostgreSQL. An HNSW index makes approximate "
    "nearest neighbour search fast. Keyword search uses a tsvector column.",
]


def make_text_pdf(pages: list[str] = SAMPLE_PAGES) -> bytes:
    pdf = FPDF()
    pdf.set_font("Helvetica", size=12)
    for text in pages:
        pdf.add_page()
        pdf.multi_cell(0, 8, text)
    return bytes(pdf.output())
