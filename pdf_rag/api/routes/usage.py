from fastapi import APIRouter, Query

from pdf_rag.api.deps import CurrentUser
from pdf_rag.api.schemas import UsageReport
from pdf_rag.services.usage_report import user_usage

router = APIRouter(tags=["usage"])


@router.get("/usage/me", response_model=UsageReport)
def my_usage(user: CurrentUser, days: int = Query(30, ge=1, le=365)):
    """Your OpenAI token usage and estimated cost, plus the shared monthly budget."""
    return user_usage(user.id, days)
