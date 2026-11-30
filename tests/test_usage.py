import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from pdf_rag.core import usage
from pdf_rag.core.config import get_settings
from pdf_rag.services.usage_report import user_usage


def _model_with_usage(input_tokens: int, output_tokens: int) -> GenericFakeChatModel:
    message = AIMessage(
        content="ok",
        usage_metadata={
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
        },
        response_metadata={"model_name": "gpt-5-mini-2025-08-07"},
    )
    return GenericFakeChatModel(messages=iter([message]), callbacks=[usage.UsageCallback()])


def test_cost_uses_longest_matching_price():
    assert usage.price_for("gpt-5-mini-2025-08-07") == usage.MODEL_PRICES["gpt-5-mini"]
    assert usage.price_for("gpt-5-2025-08-07") == usage.MODEL_PRICES["gpt-5"]
    assert usage.cost_usd("gpt-5-mini", 1_000_000, 1_000_000) == pytest.approx(2.25)
    assert usage.cost_usd("unknown-model", 1000, 1000) == 0


def test_callback_records_usage_under_current_context(user):
    with usage.usage_context(user.id, "chat"):
        _model_with_usage(1000, 500).invoke("hi")

    report = user_usage(user.id)
    assert report["calls"] == 1
    assert report["input_tokens"] == 1000
    assert report["output_tokens"] == 500
    assert report["total_cost_usd"] == pytest.approx((1000 * 0.25 + 500 * 2.0) / 1_000_000)
    assert report["by_operation"][0]["operation"] == "chat"
    assert len(report["by_day"]) == 1


def test_usage_is_reported_per_user(user, other_user):
    with usage.usage_context(user.id, "summarize"):
        _model_with_usage(10, 10).invoke("hi")
    assert user_usage(other_user.id)["calls"] == 0


def test_budget_guard(user, monkeypatch):
    with usage.usage_context(user.id, "chat"):
        _model_with_usage(1_000_000, 0).invoke("hi")  # $0.25

    monkeypatch.setenv("BUDGET_USD", "1.00")
    get_settings.cache_clear()
    usage.check_budget()

    monkeypatch.setenv("BUDGET_USD", "0.10")
    get_settings.cache_clear()
    with pytest.raises(usage.BudgetExceededError):
        usage.check_budget()


def test_recording_failure_never_raises(monkeypatch):
    def broken_session():
        raise RuntimeError("db down")

    monkeypatch.setattr("pdf_rag.db.session.session_scope", broken_session)
    usage.record("chat", "gpt-5-mini", 1, 1, None)
