"""Unit tests for `pqcbench.rescore`: scoring a finished run's samples from their saved agent
patches, against real (minimally constructed) Inspect AI EvalLog objects. `score_patch` and
the instance loaders are monkeypatched — the Docker path itself is covered by
test_patch_scorer.py."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest
from inspect_ai.log import EvalConfig, EvalDataset, EvalError, EvalLog, EvalSample, EvalSpec
from inspect_ai.log._log import EvalMetricDefinition, EvalScorer
from inspect_ai.model import ModelOutput, ModelUsage
from inspect_ai.scorer import CORRECT, Score

from pqcbench import rescore
from pqcbench.inspect_task.scoring import agent_patch_path
from pqcbench.report import results_entry
from pqcbench.scorer.patch_scorer import ScoreResult

_MODEL = "openrouter/vendor/model-a"
_RUN = "run-20260924T003242Z-ff6403"
_INSTANCE = "some-instance"


def _sample(*, errored: bool = True, scored: bool = False) -> EvalSample:
    sample = EvalSample(
        id=_INSTANCE,
        epoch=1,
        input="fix it",
        target="",
        output=ModelOutput.from_content(_MODEL, "done", stop_reason="tool_calls"),
        model_usage={_MODEL: ModelUsage(total_tokens=1000, total_cost=0.25)},
    )
    if errored:
        sample.error = EvalError(
            message="HarnessStepError('start dockerd failed')", traceback="tb", traceback_ansi="tb"
        )
    if scored:
        sample.scores = {"patch_scorer": Score(value={"correct": "I", "agent": "react"})}
    return sample


def _log(sample: EvalSample, *, epochs: int = 1) -> EvalLog:
    spec = EvalSpec(
        created=datetime.now(timezone.utc).isoformat(),
        task="pqcbench-react",
        task_args={"agent": {"id": "react"}, "patches_dir": _RUN},
        dataset=EvalDataset(samples=1),
        model=_MODEL,
        config=EvalConfig(epochs=epochs),
        metadata={
            "max_agent_messages": None,
            "max_per_instance_tokens": None,
            "max_agent_cost_usd": 2.0,
        },
        scorers=[
            EvalScorer(
                name="patch_scorer",
                metrics={"correct": [EvalMetricDefinition(name="inspect_ai/accuracy")]},
            )
        ],
    )
    status = "error" if sample.error else "success"
    return EvalLog(eval=spec, status=status, error=sample.error, samples=[sample])


@pytest.fixture(name="calls")
def _fake_scoring(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Stub out instance loading and `score_patch`; returns the recorded score_patch kwargs."""
    calls: list[dict[str, Any]] = []

    def fake_score_patch(*_args: Any, **kwargs: Any) -> ScoreResult:
        calls.append(kwargs)
        return ScoreResult(
            correct=True, explanation="ok", fail_to_pass_passed=1, fail_to_pass_total=1
        )

    monkeypatch.setattr(rescore, "load_instance", lambda _dir: object())
    monkeypatch.setattr(rescore, "load_environment", lambda _dir: object())
    monkeypatch.setattr(
        rescore,
        "scoring_inputs",
        lambda _root, _instance: {
            "test_patch_text": "TEST",
            "dependency_patch_text": "",
            "provided_patch_texts": (),
            "scope_paths": None,
        },
    )
    monkeypatch.setattr(rescore, "component_diagnosis", lambda _root, _instance, _result: None)
    monkeypatch.setattr(rescore, "score_patch", fake_score_patch)
    return calls


def _save_patch(patches_root: Path, text: str = "AGENT DIFF") -> None:
    path = agent_patch_path(patches_root / _RUN, "react", _MODEL, _INSTANCE)
    path.parent.mkdir(parents=True)
    path.write_text(text)


def _rescore(log: EvalLog, patches_root: Path, **kwargs: Any) -> list[rescore.SampleOutcome]:
    return rescore.rescore_log(
        log,
        bench_root=Path("bench"),
        patches_root=patches_root,
        client=object(),  # type: ignore[arg-type]  # score_patch is stubbed, never uses it
        github_token=None,
        **kwargs,
    )


def test_rescores_errored_sample_from_saved_patch(
    tmp_path: Path, calls: list[dict[str, Any]]
) -> None:
    _save_patch(tmp_path)
    log = _log(_sample())

    outcomes = _rescore(log, tmp_path)

    assert [outcome.status for outcome in outcomes] == ["rescored"]
    assert calls[0]["agent_patch_text"] == "AGENT DIFF"
    assert calls[0]["test_patch_text"] == "TEST"
    assert log.samples is not None
    sample = log.samples[0]
    assert sample.error is None
    assert sample.error_retries is not None
    assert "start dockerd" in sample.error_retries[0].message
    value = sample.scores["patch_scorer"].value if sample.scores else None
    assert isinstance(value, dict)
    assert value["correct"] == CORRECT
    assert value["fail_to_pass"] == "1/1"
    assert value["agent"] == "react"
    assert value["total_tokens"] == 1000
    assert value["total_cost_usd"] == 0.25
    assert value["cost_pct_of_budget"] == 0.125
    assert value["stop_reason"] == "tool_calls"
    assert log.status == "success"
    assert log.error is None
    assert log.results is not None
    assert log.results.scores[0].metrics["accuracy"].value == 1.0


def test_rescore_gives_a_component_variant_its_provided_patches(
    tmp_path: Path, calls: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        rescore,
        "scoring_inputs",
        lambda _root, _instance: {
            "test_patch_text": "TEST",
            "dependency_patch_text": "",
            "provided_patch_texts": ("A", "B"),
            "scope_paths": None,
        },
    )
    _save_patch(tmp_path)

    _rescore(_log(_sample()), tmp_path)

    assert calls[0]["provided_patch_texts"] == ("A", "B")


def test_rescore_gives_a_component_variant_its_scope(
    tmp_path: Path, calls: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        rescore,
        "scoring_inputs",
        lambda _root, _instance: {
            "test_patch_text": "TEST",
            "dependency_patch_text": "",
            "provided_patch_texts": (),
            "scope_paths": ("a.rs",),
        },
    )
    _save_patch(tmp_path)

    _rescore(_log(_sample()), tmp_path)

    assert calls[0]["scope_paths"] == ("a.rs",)


def test_rescore_finalizes_cancelled_log(tmp_path: Path, calls: list[dict[str, Any]]) -> None:
    del calls
    _save_patch(tmp_path)
    log = _log(_sample())
    log.status = "cancelled"

    _rescore(log, tmp_path)

    assert log.status == "success"
    assert log.error is None


def test_skips_sample_without_saved_patch(tmp_path: Path, calls: list[dict[str, Any]]) -> None:
    log = _log(_sample())

    outcomes = _rescore(log, tmp_path)

    assert [outcome.status for outcome in outcomes] == ["skipped"]
    assert "needs a real rerun" in outcomes[0].detail
    assert not calls
    assert log.status == "error"
    assert log.samples is not None and log.samples[0].error is not None


def test_failed_rescore_leaves_sample_untouched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: list[dict[str, Any]]
) -> None:
    del calls  # the fixture's stubs are still wanted; only score_patch is replaced below

    def boom(*_args: Any, **_kwargs: Any) -> ScoreResult:
        raise RuntimeError("start dockerd failed again")

    monkeypatch.setattr(rescore, "score_patch", boom)
    _save_patch(tmp_path)
    log = _log(_sample())

    outcomes = _rescore(log, tmp_path)

    assert [outcome.status for outcome in outcomes] == ["failed"]
    assert "start dockerd failed again" in outcomes[0].detail
    assert log.status == "error"
    assert log.samples is not None
    assert log.samples[0].error is not None
    assert not log.samples[0].scores


def test_already_scored_samples_only_rescored_with_all(
    tmp_path: Path, calls: list[dict[str, Any]]
) -> None:
    _save_patch(tmp_path)
    log = _log(_sample(errored=False, scored=True))

    assert not _rescore(log, tmp_path)
    assert not calls

    outcomes = _rescore(log, tmp_path, rescore_all=True)
    assert [outcome.status for outcome in outcomes] == ["rescored"]
    assert log.samples is not None and log.samples[0].scores is not None
    assert log.samples[0].scores["patch_scorer"].value["correct"] == CORRECT  # type: ignore[index]


def test_multi_epoch_log_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="more than one epoch"):
        _rescore(_log(_sample(), epochs=2), tmp_path)


def test_missing_task_args_is_refused(tmp_path: Path) -> None:
    log = _log(_sample())
    log.eval.task_args = {}
    with pytest.raises(ValueError, match="no agent id"):
        _rescore(log, tmp_path)


def test_update_run_results_replaces_unscored_entry(
    tmp_path: Path, calls: list[dict[str, Any]]
) -> None:
    del calls
    original = _log(_sample())
    other = results_entry(_log(_sample()))
    other["model"] = "openrouter/vendor/model-b"
    # Run files written before results_entry fell back to the task's agent id left an
    # all-unscored entry's agent unset.
    unscored = {**results_entry(original), "agent": None}
    run_path = tmp_path / f"{_RUN}.json"
    run_path.write_text(json.dumps({"metadata": {"k": "v"}, "models": [other, unscored]}))

    _save_patch(tmp_path / "patches")
    _rescore(original, tmp_path / "patches")
    assert rescore.update_run_results(original, tmp_path) == (run_path, False)

    raw = json.loads(run_path.read_text())
    assert raw["metadata"] == {"k": "v"}
    assert raw["models"][0]["model"] == "openrouter/vendor/model-b"
    entry = raw["models"][1]
    assert entry["agent"] == "react"
    assert entry["status"] == "success"
    assert entry["samples"][0]["score"] == CORRECT


def test_update_run_results_creates_missing_run_file(
    tmp_path: Path, calls: list[dict[str, Any]]
) -> None:
    del calls
    log = _log(_sample())
    log.eval.packages = {"inspect_ai": "0.3.268"}
    _save_patch(tmp_path / "patches")
    _rescore(log, tmp_path / "patches")

    run_path, created = rescore.update_run_results(log, tmp_path / "results")

    assert created
    assert run_path == tmp_path / "results" / f"{_RUN}.json"
    raw = json.loads(run_path.read_text())
    assert raw["metadata"]["reconstructed_by"] == "pqcbench rescore"
    assert raw["metadata"]["inspect_ai_version"] == "0.3.268"
    assert raw["metadata"]["agents"] == ["react"]
    assert raw["metadata"]["models"] == [_MODEL]
    assert raw["metadata"]["settings"]["max_agent_cost_usd"] == 2.0
    assert [entry["model"] for entry in raw["models"]] == [_MODEL]
    assert raw["models"][0]["samples"][0]["score"] == CORRECT

    # A second log from the same interrupted run is appended, not rejected.
    other = _log(_sample())
    other.eval.model = "openrouter/vendor/model-b"
    rescore.update_run_results(other, tmp_path / "results")
    raw = json.loads(run_path.read_text())
    assert [entry["model"] for entry in raw["models"]] == [_MODEL, "openrouter/vendor/model-b"]
    assert raw["metadata"]["models"] == sorted([_MODEL, "openrouter/vendor/model-b"])


def test_update_run_results_rejects_unmatched_entry_in_real_run_file(tmp_path: Path) -> None:
    run_path = tmp_path / f"{_RUN}.json"
    run_path.write_text(json.dumps({"metadata": {"k": "v"}, "models": []}))
    with pytest.raises(ValueError, match="found 0"):
        rescore.update_run_results(_log(_sample()), tmp_path)


def test_run_locations_plain_run(tmp_path: Path) -> None:
    log = _log(_sample())

    assert rescore.run_locations(log, tmp_path) == (tmp_path / "patches", tmp_path)


def test_run_locations_campaign_run(tmp_path: Path) -> None:
    log = _log(_sample())
    log.eval.metadata = {**(log.eval.metadata or {}), "campaign": "camp"}

    patches_root, run_files_dir = rescore.run_locations(log, tmp_path, tmp_path / "campaigns")

    assert patches_root == tmp_path / "campaigns" / "camp" / "patches"
    assert run_files_dir == tmp_path / "campaigns" / "camp" / "runs"
