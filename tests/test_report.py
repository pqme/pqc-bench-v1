"""Unit tests for summarizing/writing pqcbench run results, against real (minimally
constructed) Inspect AI EvalLog objects."""

from __future__ import annotations

import csv
import json
import re
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from typing import Literal

import pytest
from inspect_ai.event import Event, ModelEvent
from inspect_ai.log import (
    EvalConfig,
    EvalDataset,
    EvalError,
    EvalLog,
    EvalMetric,
    EvalResults,
    EvalSample,
    EvalSampleLimit,
    EvalScore,
    EvalSpec,
)
from inspect_ai.model import GenerateConfig, ModelOutput, ModelUsage, StopReason
from inspect_ai.scorer import Score

from pqcbench.config import EvalSettings
from pqcbench.report import (
    build_run_metadata,
    _log_agent,
    _log_total_cost_usd,
    merge_results,
    result_note,
    run_id,
    run_timestamp,
    summarize,
    write_merged_results,
    write_results,
)


def _log(
    model: str,
    accuracy: float,
    *,
    status: Literal["success", "error"] = "success",
    total_cost_usd: float | None = None,
) -> EvalLog:
    spec = EvalSpec(
        created=datetime.now(timezone.utc).isoformat(),
        task="pqcbench",
        dataset=EvalDataset(),
        model=model,
        config=EvalConfig(),
    )
    results = (
        EvalResults(
            total_samples=4,
            completed_samples=4,
            scores=[
                EvalScore(
                    name="patch_scorer",
                    scorer="patch_scorer",
                    metrics={"accuracy": EvalMetric(name="accuracy", value=accuracy)},
                )
            ],
        )
        if status == "success"
        else None
    )
    log = EvalLog(eval=spec, status=status, results=results)
    if total_cost_usd is not None:
        log.stats.model_usage[model] = ModelUsage(total_cost=total_cost_usd)
    return log


def test_summarize_extracts_accuracy_per_model() -> None:
    logs = [_log("openrouter/model-a", 0.75), _log("openrouter/model-b", 0.25)]

    summaries = summarize(logs)

    assert len(summaries) == 2
    assert summaries[0].model == "openrouter/model-a"
    assert summaries[0].accuracy == 0.75
    assert summaries[0].total_samples == 4


def test_summarize_skips_errored_runs() -> None:
    logs = [_log("openrouter/model-a", 0.5), _log("openrouter/model-b", 0.0, status="error")]

    summaries = summarize(logs)

    assert len(summaries) == 1
    assert summaries[0].model == "openrouter/model-a"


def test_log_total_cost_usd_sums_across_models() -> None:
    log = _log("openrouter/model-a", 0.5)
    log.stats.model_usage["openrouter/model-a"] = ModelUsage(total_cost=0.01)
    log.stats.model_usage["openrouter/model-b-role"] = ModelUsage(total_cost=0.02)

    assert _log_total_cost_usd(log) == 0.03


def test_log_total_cost_usd_is_none_when_no_model_recorded_cost() -> None:
    assert _log_total_cost_usd(_log("openrouter/model-a", 0.5)) is None


def test_summarize_includes_total_cost_usd() -> None:
    logs = [_log("openrouter/model-a", 0.75, total_cost_usd=0.5)]

    summaries = summarize(logs)

    assert summaries[0].total_cost_usd == 0.5


def test_write_results_records_total_cost_per_model(tmp_path: Path) -> None:
    logs = [
        _log("openrouter/model-a", 0.5, total_cost_usd=0.5),
        _log("openrouter/model-b", 0.5, total_cost_usd=0.25),
    ]

    raw_path = write_results(logs, tmp_path)

    raw = json.loads(raw_path.read_text())["models"]
    assert raw[0]["total_cost_usd"] == 0.5
    assert raw[1]["total_cost_usd"] == 0.25


def test_write_results_creates_only_the_raw_json(tmp_path: Path) -> None:
    logs = [_log("openrouter/model-a", 0.5)]

    raw_path = write_results(logs, tmp_path)

    assert raw_path.is_file()
    assert "openrouter/model-a" in raw_path.read_text()
    assert not list(tmp_path.glob("*.md"))


def test_write_results_uses_given_timestamp(tmp_path: Path) -> None:
    logs = [_log("openrouter/model-a", 0.5)]

    raw_path = write_results(logs, tmp_path, "20260101T000000Z")

    assert raw_path.name == "run-20260101T000000Z.json"


def test_run_timestamp_matches_write_results_format(tmp_path: Path) -> None:
    stamp = run_timestamp()

    raw_path = write_results([], tmp_path, stamp)

    assert raw_path.name == f"run-{stamp}.json"


def _model_event(*, stop_reason: StopReason, total_tokens: int, cost: float) -> ModelEvent:
    output = ModelOutput.from_content(
        model="openrouter/model-a", content="ok", stop_reason=stop_reason
    )
    output.usage = ModelUsage(
        input_tokens=total_tokens - 1, output_tokens=1, total_tokens=total_tokens, total_cost=cost
    )
    return ModelEvent(
        model="openrouter/model-a",
        input=[],
        tools=[],
        tool_choice="auto",
        config=GenerateConfig(),
        output=output,
    )


def _sample_with_turns() -> EvalSample:
    events: list[Event] = [
        _model_event(stop_reason="tool_calls", total_tokens=100, cost=0.01),
        _model_event(stop_reason="stop", total_tokens=50, cost=0.005),
    ]
    score = Score(
        value={"correct": "C", "stop_reason": "stop", "total_tokens": 150, "total_cost_usd": 0.015}
    )
    return EvalSample(
        id="instance-a", epoch=1, input=[], target="", events=events, scores={"patch_scorer": score}
    )


def test_write_results_includes_per_sample_turn_breakdown(tmp_path: Path) -> None:
    log = _log("openrouter/model-a", 1.0)
    log.samples = [_sample_with_turns()]

    raw_path = write_results([log], tmp_path)

    raw = json.loads(raw_path.read_text())["models"]
    (sample,) = raw[0]["samples"]
    assert sample["instance_id"] == "instance-a"
    assert sample["score"] == "C"
    assert sample["stop_reason"] == "stop"
    assert sample["total_tokens"] == 150
    assert sample["total_cost_usd"] == 0.015
    assert sample["turn_count"] == 2
    assert [t["stop_reason"] for t in sample["turns"]] == ["tool_calls", "stop"]
    assert sample["turns"][0]["total_tokens"] == 100
    assert sample["turns"][0]["cost_usd"] == 0.01


def _sample(
    instance_id: str,
    *,
    score: str = "C",
    agent: str | None = None,
    fail_to_pass: str | None = None,
    limit: EvalSampleLimit | None = None,
    error: EvalError | None = None,
) -> EvalSample:
    value: dict[str, str] = {"correct": score, "stop_reason": "stop"}
    if agent is not None:
        value["agent"] = agent
    if fail_to_pass is not None:
        value["fail_to_pass"] = fail_to_pass
        value["none_to_pass"] = "0/0"
        value["pass_to_pass"] = "3/3"
    return EvalSample(
        id=instance_id,
        epoch=1,
        input=[],
        target="",
        scores={"patch_scorer": Score(value=value)},
        limit=limit,
        error=error,
    )


def test_log_agent_reads_from_first_sample_score_value() -> None:
    log = _log("openrouter/model-a", 1.0)
    log.samples = [_sample("instance-1", agent="react")]

    assert _log_agent(log) == "react"


def test_log_agent_none_when_no_samples() -> None:
    assert _log_agent(_log("openrouter/model-a", 1.0)) is None


def test_log_agent_falls_back_to_task_args_when_nothing_was_scored() -> None:
    log = _log("openrouter/model-a", 0.0, status="error")
    log.eval.task_args = {"agent": {"id": "react"}}
    log.samples = [_sample("instance-1", agent=None)]
    log.samples[0].scores = None

    assert _log_agent(log) == "react"


def test_write_results_includes_agent_at_log_level(tmp_path: Path) -> None:
    log = _log("openrouter/model-a", 1.0)
    log.samples = [_sample("instance-1", agent="react")]

    raw_path = write_results([log], tmp_path)

    raw = json.loads(raw_path.read_text())["models"]
    assert raw[0]["agent"] == "react"


def test_write_results_includes_fail_to_pass_breakdown(tmp_path: Path) -> None:
    log = _log("openrouter/model-a", 0.0)
    log.samples = [_sample("instance-1", score="I", fail_to_pass="4/5")]

    raw_path = write_results([log], tmp_path)

    (sample,) = json.loads(raw_path.read_text())["models"][0]["samples"]
    assert sample["fail_to_pass"] == "4/5"
    assert sample["none_to_pass"] == "0/0"
    assert sample["pass_to_pass"] == "3/3"


def test_merge_results_carries_fail_to_pass_through(tmp_path: Path) -> None:
    log = _log("openrouter/model-a", 0.0)
    log.samples = [_sample("instance-1", score="I", agent="react", fail_to_pass="4/5")]
    write_results([log], tmp_path, "20260101T000000Z")

    (merged,) = merge_results([tmp_path])

    assert merged.fail_to_pass == "4/5"
    assert merged.pass_to_pass == "3/3"


def test_merge_results_combines_disjoint_directories(tmp_path: Path) -> None:
    machine_a, machine_b = tmp_path / "a", tmp_path / "b"
    log_a = _log("openrouter/model-a", 1.0)
    log_a.samples = [_sample("instance-1")]
    write_results([log_a], machine_a, "20260101T000000Z")

    log_b = _log("openrouter/model-b", 1.0)
    log_b.samples = [_sample("instance-2")]
    write_results([log_b], machine_b, "20260101T000000Z")

    merged = merge_results([machine_a, machine_b])

    assert {(r.instance_id, r.model) for r in merged} == {
        ("instance-1", "openrouter/model-a"),
        ("instance-2", "openrouter/model-b"),
    }


def _two_trials(results_dir: Path) -> None:
    old_log = _log("openrouter/model-a", 0.0)
    old_log.samples = [_sample("instance-1", score="I")]
    write_results([old_log], results_dir, "20260101T000000Z")

    new_log = _log("openrouter/model-a", 1.0)
    new_log.samples = [_sample("instance-1", score="C")]
    write_results([new_log], results_dir, "20260102T000000Z")


def test_merge_results_keeps_every_trial_when_pair_repeats(tmp_path: Path) -> None:
    _two_trials(tmp_path)

    merged = merge_results([tmp_path])

    assert [(r.source_run, r.score) for r in merged] == [
        ("run-20260101T000000Z", "I"),
        ("run-20260102T000000Z", "C"),
    ]


def test_merge_results_reads_same_run_file_once_across_directories(tmp_path: Path) -> None:
    log = _log("openrouter/model-a", 1.0)
    log.samples = [_sample("instance-1")]
    write_results([log], tmp_path / "a", "20260101T000000Z")
    write_results([log], tmp_path / "b", "20260101T000000Z")

    assert len(merge_results([tmp_path / "a", tmp_path / "b"])) == 1


def test_write_merged_results_writes_every_trial_to_json_and_csv(tmp_path: Path) -> None:
    _two_trials(tmp_path)

    raw_path, csv_path = write_merged_results([tmp_path], tmp_path, "ts")

    assert len(json.loads(raw_path.read_text())) == 2
    with csv_path.open() as handle:
        rows = list(csv.DictReader(handle))
    assert [(r["source_run"], r["score"]) for r in rows] == [
        ("run-20260101T000000Z", "I"),
        ("run-20260102T000000Z", "C"),
    ]
    assert not list(tmp_path.glob("*.md"))


def test_write_results_records_run_metadata(tmp_path: Path) -> None:
    metadata = build_run_metadata(
        EvalSettings(max_agent_messages=10), ["react"], ["model-a"], limit=3
    )

    raw_path = write_results([], tmp_path, "20260101T000000Z", metadata)

    recorded = json.loads(raw_path.read_text())["metadata"]
    assert "hostname" not in recorded and "pqcbench_version" not in recorded
    assert "bench_root" not in recorded["settings"]
    assert "results_dir" not in recorded["settings"]
    assert recorded["agents"] == ["react"]
    assert recorded["models"] == ["model-a"]
    assert recorded["limit"] == 3
    assert recorded["settings"]["max_agent_messages"] == 10
    assert recorded["inspect_ai_version"] == version("inspect-ai")


def test_merge_results_carries_sample_details(tmp_path: Path) -> None:
    log = _log("openrouter/model-a", 1.0)
    log.samples = [_sample_with_turns()]
    write_results([log], tmp_path, "20260101T000000Z")

    (merged,) = merge_results([tmp_path])

    assert merged.turn_count == 2
    assert merged.input_tokens == 148
    assert merged.output_tokens == 2


def test_merge_results_reads_legacy_list_format(tmp_path: Path) -> None:
    legacy = [
        {
            "model": "openrouter/model-a",
            "agent": "react",
            "samples": [
                {
                    "instance_id": "instance-1",
                    "score": "C",
                    "total_tokens": 5,
                    "total_cost_usd": 0.1,
                }
            ],
        }
    ]
    (tmp_path / "run-20250101T000000Z.json").write_text(json.dumps(legacy))

    (merged,) = merge_results([tmp_path])

    assert merged.score == "C"
    assert merged.inspect_ai_version is None


def test_merge_results_carries_inspect_ai_version_from_run_metadata(tmp_path: Path) -> None:
    log = _log("openrouter/model-a", 1.0)
    log.samples = [_sample("instance-1", score="C")]
    metadata = build_run_metadata(EvalSettings(), ["react"], ["model-a"], limit=None)
    write_results([log], tmp_path, "20260101T000000Z", metadata)

    (merged,) = merge_results([tmp_path])

    assert merged.inspect_ai_version == version("inspect-ai")


def test_write_merged_results_writes_one_row_per_sample(tmp_path: Path) -> None:
    log = _log("openrouter/model-a", 1.0)
    log.samples = [_sample("instance-1", score="C"), _sample("instance-2", score="I")]
    write_results([log], tmp_path, "20260101T000000Z")

    raw_path, _ = write_merged_results([tmp_path], tmp_path, "combined-ts")

    raw = json.loads(raw_path.read_text())
    assert {(r["instance_id"], r["score"]) for r in raw} == {
        ("instance-1", "C"),
        ("instance-2", "I"),
    }


def test_merge_results_keeps_both_agents_for_the_same_instance_and_model(tmp_path: Path) -> None:
    react_log = _log("openrouter/model-a", 1.0)
    react_log.samples = [_sample("instance-1", score="C", agent="react")]
    write_results([react_log], tmp_path, "20260101T000000Z")

    other_log = _log("openrouter/model-a", 0.0)
    other_log.samples = [_sample("instance-1", score="I", agent="other-agent")]
    write_results([other_log], tmp_path, "20260101T000001Z")

    merged = merge_results([tmp_path])

    assert {(r.agent, r.score) for r in merged} == {("react", "C"), ("other-agent", "I")}


def test_write_results_reports_completed_termination_by_default(tmp_path: Path) -> None:
    log = _log("openrouter/model-a", 1.0)
    log.samples = [_sample("instance-1")]

    raw_path = write_results([log], tmp_path)

    (sample,) = json.loads(raw_path.read_text())["models"][0]["samples"]
    assert sample["termination_reason"] == "completed"


def test_write_results_reports_limit_exceeded_termination_reason(tmp_path: Path) -> None:
    log = _log("openrouter/model-a", 0.0)
    log.samples = [_sample("instance-1", score="I", limit=EvalSampleLimit(type="cost", limit=5.0))]

    raw_path = write_results([log], tmp_path)

    (sample,) = json.loads(raw_path.read_text())["models"][0]["samples"]
    assert sample["termination_reason"] == "limit_exceeded:cost (limit=5.0)"


def test_write_results_reports_error_termination_reason(tmp_path: Path) -> None:
    log = _log("openrouter/model-a", 0.0)
    error = EvalError(message="boom", traceback="", traceback_ansi="")
    log.samples = [_sample("instance-1", score="I", error=error)]

    raw_path = write_results([log], tmp_path)

    (sample,) = json.loads(raw_path.read_text())["models"][0]["samples"]
    assert sample["termination_reason"] == "error: boom"


def test_merge_results_carries_termination_reason_through(tmp_path: Path) -> None:
    log = _log("openrouter/model-a", 0.0)
    log.samples = [
        _sample("instance-1", score="I", limit=EvalSampleLimit(type="token", limit=1000.0))
    ]
    write_results([log], tmp_path, "20260101T000000Z")

    (merged,) = merge_results([tmp_path])

    assert merged.termination_reason == "limit_exceeded:token (limit=1000.0)"


def test_merge_results_carries_rejection_reason_and_note(tmp_path: Path) -> None:
    (tmp_path / "run-20260101T000000Z.json").write_text(
        json.dumps(
            {
                "metadata": {},
                "models": [
                    {
                        "agent": "react",
                        "model": "openrouter/model-a",
                        "samples": [
                            {
                                "instance_id": "instance-1",
                                "score": "I",
                                "fail_to_pass": "0/2",
                                "pass_to_pass": "0/5",
                                "termination_reason": "limit_exceeded:cost (limit=2.0)",
                                "rejection_reason": "build_failed",
                            }
                        ],
                    }
                ],
            }
        )
    )

    (merged,) = merge_results([tmp_path])

    assert merged.rejection_reason == "build_failed"
    assert merged.note == "stopped by cost budget limit; build failed"


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({"score": "C"}, "passed"),
        (
            {"score": "I", "rejection_reason": "test_file_modified"},
            "rejected: modified a test file",
        ),
        (
            {"score": "I", "rejection_reason": "dependency_file_modified"},
            "rejected: modified a dependency manifest",
        ),
        (
            {"score": "I", "rejection_reason": "test_report_modified"},
            "rejected: included a test report",
        ),
        (
            {"score": "I", "rejection_reason": "out_of_scope_modified"},
            "rejected: modified files outside the stubbed component",
        ),
        (
            {"score": "I", "rejection_reason": "empty_patch"},
            "rejected: submitted no changes",
        ),
        (
            {"score": "I", "rejection_reason": "tests_failed", "fail_to_pass": "28/29"},
            "1 of 29 fail-to-pass tests failing",
        ),
        (
            {
                "score": "I",
                "rejection_reason": "tests_failed",
                "fail_to_pass": "1/1",
                "pass_to_pass": "594/597",
            },
            "broke 3 of 597 pass-to-pass tests",
        ),
        (
            {"score": "I", "termination_reason": "limit_exceeded:message (limit=300)"},
            "stopped by message budget limit",
        ),
        ({"score": "I", "termination_reason": "error: boom"}, "errored: boom"),
        # Runs recorded before rejection_reason was tracked still get a test-based note.
        (
            {"score": "I", "fail_to_pass": "0/1", "pass_to_pass": "5/5"},
            "1 of 1 fail-to-pass tests failing",
        ),
        ({"score": "I"}, "failed"),
    ],
)
def test_result_note(kwargs: dict, expected: str) -> None:
    defaults = {
        "termination_reason": "completed",
        "rejection_reason": None,
        "fail_to_pass": None,
        "pass_to_pass": None,
    }
    assert result_note(**{**defaults, **kwargs}) == expected


def test_write_results_carries_rejection_reason(tmp_path: Path) -> None:
    log = _log("openrouter/model-a", 0.0)
    sample = _sample("instance-1", score="I")
    assert sample.scores is not None
    score = next(iter(sample.scores.values()))
    assert isinstance(score.value, dict)
    sample.scores = {
        "patch_scorer": Score(value={**score.value, "rejection_reason": "tests_failed"})
    }
    log.samples = [sample]

    raw_path = write_results([log], tmp_path)

    (row,) = json.loads(raw_path.read_text())["models"][0]["samples"]
    assert row["rejection_reason"] == "tests_failed"


def test_run_id_is_timestamp_plus_random_suffix() -> None:
    first, second = run_id(), run_id()

    assert re.fullmatch(r"\d{8}T\d{6}Z-[0-9a-f]{6}", first)
    assert first != second


def test_result_files_carry_the_agents_build_and_test_attempts(tmp_path: Path) -> None:
    """The trajectory of the agent's own build/test runs lands in the final result file
    (`run-*.json`: summary counts plus the full per-attempt list) and in the merged
    results, not only in the Inspect log."""
    attempt = {
        "index": 0,
        "command": "mvn -q test",
        "runner": "maven",
        "kind": "test",
        "exit_code": 1,
        "outcome": "tests_failed",
        "tests_passed": 9,
        "tests_failed": 1,
        "failing_tests": ["a.BTest#c"],
        "source": "junit-xml",
    }
    log = _log("openrouter/model-a", 0.0)
    sample = _sample("instance-1", score="I", agent="react", fail_to_pass="0/1")
    assert sample.scores is not None
    score = sample.scores["patch_scorer"]
    assert isinstance(score.value, dict)
    score.value.update({"agent_test_runs": 1, "agent_last_tests": "9/10"})
    score.metadata = {"agent_runs": [attempt]}
    log.samples = [sample]

    raw_path = write_results([log], tmp_path, "20260101T000000Z")

    (written,) = json.loads(raw_path.read_text())["models"][0]["samples"]
    assert written["agent_runs"] == [attempt]
    assert written["agent_test_runs"] == 1
    assert written["agent_last_tests"] == "9/10"
    (merged,) = merge_results([tmp_path])
    assert merged.agent_test_runs == 1
    assert merged.agent_last_tests == "9/10"


_DIAGNOSIS_METADATA = {
    "verdict": ["keygen", "encaps+keygen"],
    "failing_components": ["keygen"],
    "components": {
        "keygen": {"isolating_failed": ["t_kg"], "isolating_total": 2, "shared_failed": ["t_rt"]},
        "encaps": {"isolating_failed": [], "isolating_total": 1, "shared_failed": ["t_rt"]},
    },
    "uncovered_failed": ["t_glue"],
    "regressed_failed": ["t_old"],
}


def test_component_diagnosis_is_kept_as_lists() -> None:
    from pqcbench.report import ComponentDiagnosisResult

    diagnosis = ComponentDiagnosisResult.from_metadata(_DIAGNOSIS_METADATA)
    assert diagnosis is not None
    assert diagnosis.failing_components == ["keygen"]
    assert diagnosis.shared_failed_groups == [["encaps", "keygen"]]
    assert diagnosis.components["keygen"].isolating_failed == ["t_kg"]
    assert diagnosis.uncovered_failed == ["t_glue"]
    assert diagnosis.regressed_failed == ["t_old"]
    assert ComponentDiagnosisResult.from_metadata(None) is None


def test_component_diagnosis_reads_runs_from_before_regressed_failed() -> None:
    from pqcbench.report import ComponentDiagnosisResult

    old = {k: v for k, v in _DIAGNOSIS_METADATA.items() if k not in ("verdict", "regressed_failed")}
    diagnosis = ComponentDiagnosisResult.from_metadata(old)
    assert diagnosis is not None and diagnosis.regressed_failed == []
    assert diagnosis.shared_failed_groups == [["encaps", "keygen"]]


def test_merged_results_carry_the_diagnosis_to_json_csv_and_failure_rows(tmp_path: Path) -> None:
    from pqcbench.report import component_failure_rows, merge_results, write_merged_results

    run = {
        "metadata": {},
        "models": [
            {
                "model": "m",
                "agent": "react",
                "samples": [
                    {
                        "instance_id": "lib",
                        "score": "I",
                        "component_diagnosis": _DIAGNOSIS_METADATA,
                        "test_files_added": 1,
                        "test_files_deleted": 0,
                        "stripped_test_changes": [
                            {"path": "tests/t.py", "change": "added", "old_path": None}
                        ],
                    },
                    {"instance_id": "other", "score": "C"},
                ],
            }
        ],
    }
    (tmp_path / "run-1.json").write_text(json.dumps(run))
    rows = merge_results([tmp_path])
    raw_path, csv_path = write_merged_results([tmp_path], tmp_path / "out", "t")
    raw = {row["instance_id"]: row for row in json.loads(raw_path.read_text())}
    assert raw["lib"]["component_diagnosis"]["shared_failed_groups"] == [["encaps", "keygen"]]
    assert raw["other"]["component_diagnosis"] is None
    with csv_path.open() as handle:
        by_id = {row["instance_id"]: row for row in csv.DictReader(handle)}
    assert json.loads(by_id["lib"]["failing_components"]) == ["keygen"]
    assert json.loads(by_id["lib"]["uncovered_failed"]) == ["t_glue"]
    assert by_id["other"]["failing_components"] == ""
    assert by_id["lib"]["test_files_added"] == "1"
    assert json.loads(by_id["lib"]["stripped_test_changes"])[0]["change"] == "added"
    assert raw["lib"]["stripped_test_changes"] == [
        {"path": "tests/t.py", "change": "added", "old_path": None}
    ]
    assert raw["other"]["test_files_added"] is None
    failures = component_failure_rows(rows)
    assert {(r["test_id"], r["kind"], r["component"]) for r in failures} == {
        ("t_kg", "isolating", "keygen"),
        ("t_rt", "shared", "keygen"),
        ("t_rt", "shared", "encaps"),
        ("t_glue", "uncovered", ""),
        ("t_old", "regressed", ""),
    }
    shared = next(r for r in failures if r["test_id"] == "t_rt")
    assert json.loads(shared["components"]) == ["encaps", "keygen"]


def test_run_file_entries_redact_credentials_recorded_as_scorer_params() -> None:
    from pqcbench.report import REDACTED, _redact_credentials

    results = {
        "scores": [
            {
                "params": {
                    "github_token": "gho_" + "x" * 36,
                    "max_per_instance_tokens": 5,
                    "agent_id": "react",
                    "nested": [{"api_key": "k", "empty_token": ""}],
                }
            }
        ]
    }
    params = _redact_credentials(results)["scores"][0]["params"]
    assert params == {
        "github_token": REDACTED,
        "max_per_instance_tokens": 5,
        "agent_id": "react",
        "nested": [{"api_key": REDACTED, "empty_token": ""}],
    }


def test_the_scorer_never_takes_the_github_token_as_an_argument() -> None:
    """Inspect records scorer arguments in the log, and from there they reach run files."""
    import inspect

    from pqcbench.inspect_task.scoring import patch_scorer

    assert "github_token" not in inspect.signature(patch_scorer).parameters
