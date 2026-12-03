"""`campaign_trajectories`: classifying each tool call and summarizing a trajectory."""

from __future__ import annotations

from types import SimpleNamespace

from pqcbench.campaign_trajectories import (
    ATTEMPT_FIELDS,
    attempt_views,
    step_kind,
    trajectory_row,
    trajectory_summary,
)
from pqcbench.eval.agent_runs import AGENT_RUNS_STORE_KEY


def test_steps_are_classified_build_and_test_first() -> None:
    assert step_kind("bash", "cd /workspace/repo && cargo test --test kem") == "test"
    assert step_kind("bash", "go build ./...") == "build"
    assert step_kind("bash", "cat > src/kem.rs <<'EOF'\nfn x() {}\nEOF") == "edit"
    assert step_kind("bash", "sed -i 's/a/b/' src/kem.rs") == "edit"
    assert step_kind("bash", "grep -rn MlKem src | head") == "explore"
    assert step_kind("bash", "ls src 2>/dev/null") == "explore"
    assert step_kind("bash", "git diff --stat") == "git"
    assert step_kind("edit", "") == "edit"
    assert step_kind("submit", "") == "other"


def _step(n: int, kind: str, error: str = "") -> dict[str, object]:
    return {"step": n, "tool": "bash", "kind": kind, "error": error, "command": ""}


def test_a_trajectory_records_its_milestones() -> None:
    steps = [
        _step(1, "explore"),
        _step(2, "edit"),
        _step(3, "build"),
        _step(4, "test", "timeout"),
        _step(5, "edit"),
    ]
    row = trajectory_row(steps)
    assert (row["first_edit_step"], row["first_build_step"], row["first_test_step"]) == (2, 3, 4)
    assert row["edits_after_last_test"] == 1 and row["ran_tests"]
    assert (row["tool_errors"], row["tool_timeouts"], row["last_step_kind"]) == (1, 1, "edit")


def test_a_trajectory_that_never_tested_has_no_test_milestones() -> None:
    row = trajectory_row([_step(1, "edit")])
    assert not row["ran_tests"] and row["edits_after_last_test"] is None


def test_the_summary_groups_by_model_and_outcome() -> None:
    base = {"agent": "react", "total_cost_usd": 1.0, "tool_timeouts": 0}
    t = [
        {
            **base,
            "model": "m",
            "resolved": True,
            **trajectory_row([_step(1, "edit"), _step(2, "test")]),
        },
        {**base, "model": "m", "resolved": False, **trajectory_row([_step(1, "explore")])},
    ]
    summary = {row["resolved"]: row for row in trajectory_summary(t)}
    assert summary[True]["share_edit"] == 0.5 and summary[True]["share_ran_tests"] == 1.0
    assert summary[False]["share_explore"] == 1.0 and summary[False]["share_ran_tests"] == 0.0


def test_attempts_come_from_the_store_in_order_and_skip_missing_transcripts() -> None:
    run = {"index": 0, "command": "cargo test", "runner": "cargo", "exit_code": 101}
    store = {
        AGENT_RUNS_STORE_KEY: [
            {**run, "kind": "build", "outcome": "compile_error"},
            {
                **run,
                "kind": "test",
                "outcome": "tests_failed",
                "tests_passed": 3,
                "tests_failed": 1,
            },
            {"not": "a run"},
        ]
    }
    rows = [
        SimpleNamespace(instance_id="a", agent="react", model="openrouter/m", source_run="r1"),
        SimpleNamespace(instance_id="b", agent="react", model="openrouter/m", source_run="r1"),
    ]
    samples = {("r1", "a"): SimpleNamespace(store=store)}
    attempts = attempt_views(rows, samples)  # type: ignore[arg-type]
    assert [(a["attempt"], a["kind"], a["outcome"]) for a in attempts] == [
        (1, "build", "compile_error"),
        (2, "test", "tests_failed"),
    ]
    assert attempts[1]["tests_passed"] == 3 and attempts[1]["tests_failed"] == 1
    assert attempts[0]["model"] == "m" and attempts[0]["tests_passed"] is None
    assert set(attempts[0]) == set(ATTEMPT_FIELDS)
