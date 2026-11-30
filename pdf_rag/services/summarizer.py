import uuid

from langchain_core.output_parsers import StrOutputParser

from pdf_rag.core import llm
from pdf_rag.core.config import get_settings
from pdf_rag.core.logging import get_logger
from pdf_rag.core.usage import check_budget, usage_context
from pdf_rag.ingestion.chunking import split_text
from pdf_rag.ingestion.loader import load_pdf, pages_to_text
from pdf_rag.prompts import BATCH_SUMMARY_PROMPT, FINAL_SUMMARY_PROMPT
from pdf_rag.utils import existing_upload_path

logger = get_logger(__name__)

MAX_PARALLEL_CALLS = 4


def summarize_pdf(user_id: uuid.UUID, filename: str) -> str:
    """Map-reduce summary: summarize batches in parallel, then merge them."""
    check_budget()
    with usage_context(user_id, "summarize"):
        return _summarize(user_id, filename)


def _summarize(user_id: uuid.UUID, filename: str) -> str:
    text = pages_to_text(load_pdf(existing_upload_path(user_id, filename)))
    batches = split_text(text, get_settings().summary_batch_chars)
    logger.info("Summarizing %s in %d batch(es)", filename, len(batches))

    batch_chain = BATCH_SUMMARY_PROMPT | llm.get_llm() | StrOutputParser()
    partials = batch_chain.batch(
        [{"context": batch} for batch in batches],
        config={"max_concurrency": MAX_PARALLEL_CALLS},
    )
    if len(partials) == 1:
        return partials[0]

    final_chain = FINAL_SUMMARY_PROMPT | llm.get_llm() | StrOutputParser()
    return final_chain.invoke({"summaries": "\n\n---\n\n".join(partials)})


def summarize_pdfs(user_id: uuid.UUID, filenames: list[str]) -> dict[str, str]:
    return {filename: summarize_pdf(user_id, filename) for filename in filenames}
