import uuid
from datetime import UTC, datetime, timedelta

from sqlalchemy import Date, cast, func, select

from pdf_rag.core.config import get_settings
from pdf_rag.core.usage import spent_this_month
from pdf_rag.db.models import UsageEvent
from pdf_rag.db.session import session_scope


def user_usage(user_id: uuid.UUID, days: int = 30) -> dict:
    since = datetime.now(UTC) - timedelta(days=days)
    mine = (UsageEvent.user_id == user_id) & (UsageEvent.created_at >= since)
    cost = func.coalesce(func.sum(UsageEvent.cost_usd), 0)
    tokens_in = func.coalesce(func.sum(UsageEvent.input_tokens), 0)
    tokens_out = func.coalesce(func.sum(UsageEvent.output_tokens), 0)

    with session_scope() as session:
        total_cost, total_in, total_out, calls = session.execute(
            select(cost, tokens_in, tokens_out, func.count(UsageEvent.id)).where(mine)
        ).one()
        by_operation = session.execute(
            select(UsageEvent.operation, cost, tokens_in, tokens_out, func.count(UsageEvent.id))
            .where(mine)
            .group_by(UsageEvent.operation)
            .order_by(cost.desc())
        ).all()
        day = cast(UsageEvent.created_at, Date)
        by_day = session.execute(
            select(day, cost, func.count(UsageEvent.id)).where(mine).group_by(day).order_by(day)
        ).all()
        avg_latency = session.scalar(
            select(func.avg(UsageEvent.latency_ms)).where(mine, UsageEvent.kind == "chat")
        )

    return {
        "days": days,
        "total_cost_usd": float(total_cost),
        "input_tokens": int(total_in),
        "output_tokens": int(total_out),
        "calls": int(calls),
        "avg_llm_latency_ms": round(float(avg_latency)) if avg_latency is not None else None,
        "by_operation": [
            {"operation": op, "cost_usd": float(c), "input_tokens": int(i), "output_tokens": int(o), "calls": n}
            for op, c, i, o, n in by_operation
        ],
        "by_day": [{"date": d.isoformat(), "cost_usd": float(c), "calls": n} for d, c, n in by_day],
        "budget_usd": get_settings().budget_usd,
        "spent_this_month_usd": spent_this_month(),
    }
