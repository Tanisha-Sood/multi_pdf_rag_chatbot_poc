import uuid

from langchain_core.output_parsers import StrOutputParser

from pdf_rag.core.config import get_settings
from pdf_rag.core import llm
from pdf_rag.core.logging import get_logger
from pdf_rag.core.usage import check_budget, usage_context
from pdf_rag.ingestion.loader import load_pdf, pages_to_text
from pdf_rag.prompts import COMPARISON_PROMPT
from pdf_rag.utils import existing_upload_path

logger = get_logger(__name__)

TRUNCATION_NOTE = "\n\n[... document truncated to fit the model's context window ...]"


def _read_for_comparison(user_id: uuid.UUID, filename: str) -> str:
    text = pages_to_text(load_pdf(existing_upload_path(user_id, filename)))
    limit = get_settings().max_compare_chars_per_pdf
    if len(text) > limit:
        logger.warning("Truncating %s from %d to %d chars", filename, len(text), limit)
        return text[:limit] + TRUNCATION_NOTE
    return text


def compare_pdfs(user_id: uuid.UUID, filename_1: str, filename_2: str) -> dict:
    if filename_1 == filename_2:
        raise ValueError("Please select two different PDFs for comparison.")

    check_budget()
    logger.info("Comparing %s vs %s", filename_1, filename_2)
    chain = COMPARISON_PROMPT | llm.get_llm() | StrOutputParser()
    with usage_context(user_id, "compare"):
        comparison = chain.invoke({
            "filename_1": filename_1,
            "content_1": _read_for_comparison(user_id, filename_1),
            "filename_2": filename_2,
            "content_2": _read_for_comparison(user_id, filename_2),
        })
    return {"pdf_1": filename_1, "pdf_2": filename_2, "comparison": comparison}
