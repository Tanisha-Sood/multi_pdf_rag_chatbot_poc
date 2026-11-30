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


def make_scanned_pdf(text: str = "Scanned invoice number 4521 total amount 980 rupees") -> bytes:
    """A PDF whose only page is an image of text, like a scanner produces."""
    import io

    from PIL import Image, ImageDraw, ImageFont

    image = Image.new("RGB", (1700, 400), "white")
    try:
        font = ImageFont.load_default(size=48)
    except TypeError:  # Pillow < 10.1
        font = ImageFont.load_default()
    ImageDraw.Draw(image).text((60, 160), text, fill="black", font=font)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    buffer.seek(0)

    pdf = FPDF()
    pdf.add_page()
    pdf.image(buffer, x=10, y=20, w=190)
    return bytes(pdf.output())
