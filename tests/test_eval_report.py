import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("ragas", reason="install the eval extra to test the evaluation script")

spec = importlib.util.spec_from_file_location(
    "run_eval", Path(__file__).resolve().parents[1] / "evaluation" / "run_eval.py"
)
run_eval = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run_eval)


def _row(question, **scores):
    return {"question": question, "route": "search", "latency_s": 2.0, **scores}


def test_summary_ignores_failed_scores_and_report_is_written(tmp_path):
    rows = [
        _row("a", faithfulness=1.0, answer_relevancy=0.5, context_precision=1.0, context_recall=1.0),
        _row("b", faithfulness=None, answer_relevancy=0.7, context_precision=0.0, context_recall=1.0),
    ]
    summary = run_eval.summarize(rows)
    assert summary["faithfulness"] == 1.0
    assert summary["answer_relevancy"] == 0.6

    report = run_eval.write_report(rows, summary, tmp_path)
    assert "| faithfulness | 1.0 |" in report.read_text()
    assert report.with_suffix(".json").exists()
