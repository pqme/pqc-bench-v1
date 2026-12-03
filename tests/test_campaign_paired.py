"""`campaign_paired`: per-task outcomes side by side, and agreement counts per model pair."""

from __future__ import annotations

from pqcbench.campaign_paired import paired_rows, paired_summary
from pqcbench.report import MergedResult


def _row(instance_id: str, model: str, score: str, reason: str | None = None) -> MergedResult:
    return MergedResult.model_validate(
        {
            "instance_id": instance_id,
            "agent": "react",
            "model": f"openrouter/{model}",
            "score": score,
            "fail_to_pass": "1/1",
            "none_to_pass": "0/0",
            "pass_to_pass": "1/1",
            "stop_reason": None,
            "termination_reason": "completed",
            "rejection_reason": reason,
            "note": "",
            "total_tokens": 1,
            "total_cost_usd": 0.1,
            "source_run": "run-x",
        }
    )


ROWS = [
    _row("t1", "a", "C"),
    _row("t1", "b", "C"),
    _row("t2", "a", "C"),
    _row("t2", "b", "I", "tests_missing"),
    _row("t3", "a", "I", "build_failed"),
    _row("t3", "b", "I", "tests_failed"),
]


def test_each_task_has_every_model_side_by_side() -> None:
    fields, rows = paired_rows(ROWS, ["a", "b"], {})
    assert fields[-4:] == ["a:resolved", "a:outcome", "b:resolved", "b:outcome"]
    t2 = next(r for r in rows if r["instance_id"] == "t2")
    assert (t2["a:resolved"], t2["b:outcome"]) == (1.0, "tests_missing")


def test_the_summary_counts_agreement_per_pair() -> None:
    (summary,) = paired_summary(ROWS, ["a", "b"], {})
    assert summary["tasks"] == 3
    assert (summary["both_resolved"], summary["only_a_resolved"]) == (1, 1)
    assert (summary["only_b_resolved"], summary["neither_resolved"]) == (0, 1)
