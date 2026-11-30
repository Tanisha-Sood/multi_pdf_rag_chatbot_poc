from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEV_JWT_SECRET = "dev-only-secret-change-me-in-production-0000"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    openai_api_key: str = Field(..., min_length=1)
    # Only needed for OpenAI-compatible proxies; leave unset for api.openai.com.
    openai_base_url: str | None = None
    openai_chat_model: str = "gpt-5-mini"
    openai_embedding_model: str = "text-embedding-3-small"
    # GPT-5 / o-series models reject any temperature other than the default,
    # so it is only sent when explicitly configured.
    openai_temperature: float | None = None
    # Reasoning effort (GPT-5 / o-series only): "minimal" | "low" | "medium" | "high".
    answer_reasoning_effort: str | None = "low"
    fast_reasoning_effort: str | None = "minimal"
    max_agent_retries: int = 1
    # Stop calling OpenAI once this month's estimated spend (all users) reaches this many USD.
    budget_usd: float | None = None

    database_url: str = "postgresql+psycopg://rag:rag@localhost:5432/rag"

    jwt_secret: str = Field(DEV_JWT_SECRET, min_length=32)
    jwt_expire_minutes: int = 60 * 24

    data_dir: Path = PROJECT_ROOT / "data"
    log_dir: Path = PROJECT_ROOT / "logs"

    chunk_size: int = 1000
    chunk_overlap: int = 200
    top_k: int = 4
    # Retrieval: "hybrid" = vector + keyword fused with RRF, "vector" = embeddings only.
    retrieval_mode: Literal["hybrid", "vector"] = "hybrid"
    candidate_k: int = 20
    # Local cross-encoder reranker (free, runs on CPU). "none" disables it.
    reranker: Literal["flashrank", "none"] = "flashrank"
    reranker_model: str = "ms-marco-MiniLM-L-12-v2"

    # OCR for scanned pages (Tesseract, free). Pages with fewer extracted characters get OCR'd.
    ocr_enabled: bool = True
    ocr_min_chars: int = 25
    ocr_languages: str = "eng"  # e.g. "eng+hin" if the language pack is installed
    tesseract_cmd: str = "tesseract"

    summary_batch_chars: int = 8000
    # Roughly 30k tokens per document; keeps a comparison inside the context window.
    max_compare_chars_per_pdf: int = 120_000
    max_upload_mb: int = 25

    @property
    def upload_dir(self) -> Path:
        return self.data_dir / "uploads"



@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    settings.log_dir.mkdir(parents=True, exist_ok=True)
    return settings
