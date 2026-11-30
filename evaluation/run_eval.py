"""Evaluate the RAG agent with RAGAS.

    uv sync --extra eval
    uv run python evaluation/run_eval.py --email demo@example.com

Runs every question in dataset.json through the real agent for that account
(the account must contain the sample PDFs), then scores the answers with
RAGAS using gpt-5-mini as the judge:

- faithfulness       answer claims supported by the retrieved context
- answer_relevancy   answer addresses the question
- context_precision  retrieved excerpts are relevant (ranked well)
- context_recall     retrieved excerpts cover the reference answer

Writes evaluation/results/<timestamp>.json and .md. Costs roughly $0.01 for 8 questions.
"""

import argparse
import asyncio
import json
import statistics
import time
from datetime import datetime
from pathlib import Path

from openai import AsyncOpenAI
from ragas.embeddings import OpenAIEmbeddings
from ragas.llms import llm_factory
from ragas.metrics.collections import AnswerRelevancy, ContextPrecision, ContextRecall, Faithfulness

from pdf_rag.core.config import get_settings
from pdf_rag.services import auth, chat_history
from pdf_rag.services.chat import answer_question

HERE = Path(__file__).resolve().parent
METRICS = ("faithfulness", "answer_relevancy", "context_precision", "context_recall")


def run_agent(user_id, dataset: list[dict]) -> list[dict]:
    rows = []
    for item in dataset:
        started = time.perf_counter()
        result = answer_question(user_id, item["question"])
        rows.append({
            "question": item["question"],
            "reference": item["reference"],
            "answer": result["answer"],
            "route": result["route"],
            "contexts": result["retrieved_contexts"],
            "sources": result["sources"],
            "latency_s": round(time.perf_counter() - started, 2),
        })
        chat_history.delete_session(user_id, result["session_id"])  # keep the account tidy
        print(f"  answered ({rows[-1]['latency_s']}s, {result['route']}): {item['question']}")
    return rows


async def score(rows: list[dict]) -> None:
    settings = get_settings()
    client = AsyncOpenAI(api_key=settings.openai_api_key, base_url=settings.openai_base_url)
    # Reasoning tokens count against the output limit, so give the judge room and keep
    # reasoning minimal (also keeps the run cheap).
    judge_args = {"max_tokens": 16000}
    if settings.openai_chat_model.startswith(("gpt-5", "o1", "o3", "o4")):
        judge_args["reasoning_effort"] = "minimal"
    judge = llm_factory(settings.openai_chat_model, client=client, **judge_args)
    embeddings = OpenAIEmbeddings(client=client, model=settings.openai_embedding_model)
    metrics = {
        "faithfulness": (Faithfulness(llm=judge), ("user_input", "response", "retrieved_contexts")),
        "answer_relevancy": (
            AnswerRelevancy(llm=judge, embeddings=embeddings, strictness=2),
            ("user_input", "response"),
        ),
        "context_precision": (ContextPrecision(llm=judge), ("user_input", "reference", "retrieved_contexts")),
        "context_recall": (ContextRecall(llm=judge), ("user_input", "retrieved_contexts", "reference")),
    }

    async def score_one(row: dict, name: str) -> None:
        metric, fields = metrics[name]
        values = {
            "user_input": row["question"],
            "response": row["answer"],
            "retrieved_contexts": row["contexts"],
            "reference": row["reference"],
        }
        if "retrieved_contexts" in fields and not row["contexts"]:
            row[name] = 0.0  # nothing retrieved: no support, no recall
            return
        try:
            result = await metric.ascore(**{field: values[field] for field in fields})
            row[name] = round(float(result.value), 3)
        except Exception as error:  # one failed judgement should not sink the run
            print(f"  {name} failed for {row['question']!r}: {error}")
            row[name] = None

    semaphore = asyncio.Semaphore(4)

    async def limited(row, name):
        async with semaphore:
            await score_one(row, name)

    await asyncio.gather(*(limited(row, name) for row in rows for name in METRICS))


def summarize(rows: list[dict]) -> dict:
    summary = {}
    for name in METRICS:
        values = [r[name] for r in rows if r.get(name) is not None]
        summary[name] = round(statistics.mean(values), 3) if values else None
    summary["avg_latency_s"] = round(statistics.mean(r["latency_s"] for r in rows), 2)
    return summary


def write_report(rows: list[dict], summary: dict, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    settings = get_settings()
    config = {
        "chat_model": settings.openai_chat_model,
        "embedding_model": settings.openai_embedding_model,
        "retrieval_mode": settings.retrieval_mode,
        "reranker": settings.reranker,
        "top_k": settings.top_k,
        "chunk_size": settings.chunk_size,
    }
    (out_dir / f"{stamp}.json").write_text(
        json.dumps({"config": config, "summary": summary, "rows": rows}, indent=2)
    )

    lines = [
        f"# RAG evaluation — {stamp}",
        "",
        "Config: " + ", ".join(f"`{k}={v}`" for k, v in config.items()),
        "",
        "| Metric | Score |",
        "|---|---|",
        *[f"| {name} | {summary[name]} |" for name in METRICS],
        f"| avg latency (s) | {summary['avg_latency_s']} |",
        "",
        "| Question | Route | Faith. | Relev. | Ctx prec. | Ctx recall |",
        "|---|---|---|---|---|---|",
        *[
            f"| {r['question']} | {r['route']} | {r['faithfulness']} | {r['answer_relevancy']} "
            f"| {r['context_precision']} | {r['context_recall']} |"
            for r in rows
        ],
    ]
    report = out_dir / f"{stamp}.md"
    report.write_text("\n".join(lines) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description="Evaluate the RAG agent with RAGAS")
    parser.add_argument("--email", required=True, help="account that holds the sample PDFs")
    parser.add_argument("--dataset", type=Path, default=HERE / "dataset.json")
    parser.add_argument("--limit", type=int, help="only the first N questions")
    parser.add_argument("--out", type=Path, default=HERE / "results")
    args = parser.parse_args()

    user = auth.get_user_by_email(args.email)
    if user is None:
        raise SystemExit(f"No account for {args.email}")
    dataset = json.loads(args.dataset.read_text())[: args.limit]

    print(f"Running the agent on {len(dataset)} question(s)...")
    rows = run_agent(user.id, dataset)
    print("Scoring with RAGAS...")
    asyncio.run(score(rows))
    summary = summarize(rows)
    report = write_report(rows, summary, args.out)

    print("\n" + "\n".join(f"{k:>18}: {v}" for k, v in summary.items()))
    print(f"\nReport: {report}")


if __name__ == "__main__":
    main()
