"""Unit tests for pqcbench.campaign: the spec, exclusions, cell coverage, drift checks,
round batching and analysis output, against hand-written run files."""

from __future__ import annotations

import csv
import json
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from pqcbench.campaign import (
    harness_revision,
    Batch,
    Campaign,
    CampaignSettings,
    Cell,
    Exclusion,
    add_exclusion,
    campaign_problems,
    cell_statuses,
    list_campaigns,
    list_runs,
    load_campaign,
    load_exclusions,
    load_results,
    load_run_metadata,
    missing_trials,
    round_batches,
    run_name,
    spec_model_id,
    summarize_campaign,
    write_analysis,
    write_new_campaign,
)

SETTINGS: dict[str, Any] = {
    "temperature": 0.0,
    "max_output_tokens_per_turn": 16384,
    "max_tool_output_bytes": 4096,
    "bash_timeout_seconds": 300,
    "enable_compaction": False,
    "max_agent_messages": None,
    "max_per_instance_tokens": None,
    "max_agent_cost_usd": 2.0,
}


def _campaign(**overrides: Any) -> Campaign:
    fields: dict[str, Any] = {
        "instances": ["inst-a", "inst-b"],
        "agents": ["react"],
        "models": ["vendor/model-x", "vendor/model-y"],
        "trials": 1,
        "settings": SETTINGS,
    }
    return Campaign.model_validate({**fields, **overrides})


def _sample(instance: str, score: str | None = "C", termination: str = "completed") -> dict:
    return {
        "instance_id": instance,
        "score": score,
        "termination_reason": termination,
        "total_cost_usd": 0.5,
    }


def _write_run(  # pylint: disable=too-many-arguments
    root: Path,
    run_id: str,
    samples_by_model: dict[str, list[dict]],
    *,
    name: str = "camp",
    settings: dict[str, Any] | None = None,
    fingerprints: dict[str, str | None] | None = None,
    agent: str | None = "react",
    harness: dict[str, Any] | None = None,
) -> None:
    metadata: dict[str, Any] = {"settings": settings or SETTINGS}
    if fingerprints is not None or harness is not None:
        metadata["campaign"] = {"name": name, "instance_fingerprints": fingerprints or {}}
        if harness is not None:
            metadata["campaign"]["harness"] = harness
    data = {
        "metadata": metadata,
        "models": [
            {"agent": agent, "model": f"openrouter/{model}", "samples": samples}
            for model, samples in samples_by_model.items()
        ],
    }
    runs = root / name / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    (runs / f"run-{run_id}.json").write_text(json.dumps(data))


def _problems(root: Path, campaign: Campaign, fingerprints: dict[str, str | None]) -> list[str]:
    return campaign_problems(
        "camp",
        campaign,
        load_results("camp", root),
        load_exclusions("camp", root),
        load_run_metadata("camp", root),
        fingerprints,
        agent_ids=["react", "basic-agent"],
        model_ids=["vendor/model-x", "vendor/model-y"],
    )


def test_campaign_rejects_duplicates_and_unknown_fields() -> None:
    with pytest.raises(ValidationError, match="listed more than once: inst-a"):
        _campaign(instances=["inst-a", "inst-a"])
    with pytest.raises(ValidationError):
        _campaign(extra_field=1)


def test_campaign_settings_must_pin_every_field() -> None:
    partial = {key: value for key, value in SETTINGS.items() if key != "temperature"}
    with pytest.raises(ValidationError, match="temperature"):
        _campaign(settings=partial)
    with pytest.raises(ValidationError):
        CampaignSettings(**{**SETTINGS, "temperature": 5.0})


def test_eval_settings_overlays_pinned_values() -> None:
    from pqcbench.config import EvalSettings  # pylint: disable=import-outside-toplevel

    base = EvalSettings().model_copy(update={"max_agent_cost_usd": 9.0, "temperature": 1.0})
    merged = _campaign().eval_settings(base)

    assert merged.max_agent_cost_usd == 2.0
    assert merged.temperature == 0.0
    assert merged.max_docker_concurrency == base.max_docker_concurrency


def test_write_and_load_campaign_round_trip(tmp_path: Path) -> None:
    path = write_new_campaign("camp", _campaign(description="test"), tmp_path)

    assert path.read_text().startswith("# yaml-language-server: $schema=")
    assert load_campaign("camp", tmp_path).description == "test"
    assert list_campaigns(tmp_path) == ["camp"]
    with pytest.raises(ValueError, match="already exists"):
        write_new_campaign("camp", _campaign(), tmp_path)


def test_load_campaign_names_known_campaigns(tmp_path: Path) -> None:
    write_new_campaign("other", _campaign(), tmp_path)

    with pytest.raises(ValueError, match="Campaigns: other"):
        load_campaign("missing", tmp_path)


def test_exclusion_needs_a_selector_and_matches_on_every_given_field(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="at least one"):
        Exclusion(reason="no selector")

    _write_run(tmp_path, "1", {"vendor/model-x": [_sample("inst-a"), _sample("inst-b")]})
    rows = load_results("camp", tmp_path)
    exclusion = Exclusion(run="run-1", instance="inst-a", model="vendor/model-x", reason="bug")

    assert [exclusion.matches(row) for row in rows] == [True, False]


def test_add_exclusion_appends(tmp_path: Path) -> None:
    write_new_campaign("camp", _campaign(), tmp_path)
    add_exclusion("camp", Exclusion(run="run-1", reason="first"), tmp_path)
    add_exclusion("camp", Exclusion(instance="inst-a", reason="second"), tmp_path)

    reasons = [exclusion.reason for exclusion in load_exclusions("camp", tmp_path)]
    assert reasons == ["first", "second"]
    raw = yaml.safe_load((tmp_path / "camp" / "exclusions.yaml").read_text())
    assert "agent" not in raw[0]


def test_cell_statuses_count_valid_errored_and_excluded(tmp_path: Path) -> None:
    _write_run(
        tmp_path,
        "1",
        {
            "vendor/model-x": [
                _sample("inst-a"),
                _sample("inst-b", score="I", termination="limit_exceeded:cost (limit=2.0)"),
            ],
            "vendor/model-y": [_sample("inst-a", score=None, termination="error: docker")],
        },
    )
    _write_run(tmp_path, "2", {"vendor/model-y": [_sample("inst-b")]})
    add_exclusion("camp", Exclusion(run="run-2", reason="bug"), tmp_path)
    campaign = _campaign()

    statuses = {
        status.cell: status
        for status in cell_statuses(
            campaign, load_results("camp", tmp_path), load_exclusions("camp", tmp_path)
        )
    }

    assert statuses[Cell("inst-a", "react", "vendor/model-x")].valid == 1
    # A budget-limited sample is a real result.
    assert statuses[Cell("inst-b", "react", "vendor/model-x")].valid == 1
    assert statuses[Cell("inst-a", "react", "vendor/model-y")].errored == 1
    assert statuses[Cell("inst-b", "react", "vendor/model-y")].excluded == 1
    assert missing_trials(campaign, list(statuses.values())) == {
        Cell("inst-a", "react", "vendor/model-y"): 1,
        Cell("inst-b", "react", "vendor/model-y"): 1,
    }


def test_raising_trials_asks_for_the_extra_ones(tmp_path: Path) -> None:
    _write_run(
        tmp_path,
        "1",
        {"vendor/model-x": [_sample("inst-a")], "vendor/model-y": [_sample("inst-a")]},
    )
    campaign = _campaign(instances=["inst-a"], trials=3)
    statuses = cell_statuses(campaign, load_results("camp", tmp_path), [])

    assert set(missing_trials(campaign, statuses).values()) == {2}


def test_results_outside_the_spec_are_ignored(tmp_path: Path) -> None:
    _write_run(tmp_path, "1", {"vendor/model-z": [_sample("inst-a")]})

    statuses = cell_statuses(_campaign(), load_results("camp", tmp_path), [])

    assert all(status.valid == 0 for status in statuses)


def test_no_problems_for_consistent_results(tmp_path: Path) -> None:
    _write_run(
        tmp_path, "1", {"vendor/model-x": [_sample("inst-a")]}, fingerprints={"inst-a": "f1"}
    )

    assert not _problems(tmp_path, _campaign(), {"inst-a": "f1", "inst-b": "f2"})


def test_changed_setting_is_a_problem_until_excluded(tmp_path: Path) -> None:
    _write_run(tmp_path, "1", {"vendor/model-x": [_sample("inst-a")]})
    _write_run(tmp_path, "2", {"vendor/model-y": [_sample("inst-a")]})
    campaign = _campaign(settings={**SETTINGS, "max_agent_cost_usd": 3.0})

    problems = _problems(tmp_path, campaign, {})

    assert len(problems) == 1
    assert "2 run(s)" in problems[0] and "max_agent_cost_usd=2.0 (campaign: 3.0)" in problems[0]
    assert "pqcbench campaign exclude camp" in problems[0]
    add_exclusion("camp", Exclusion(agent="react", reason="old budget"), tmp_path)
    assert not _problems(tmp_path, campaign, {})


def test_settings_a_run_did_not_record_are_not_checked(tmp_path: Path) -> None:
    _write_run(tmp_path, "1", {"vendor/model-x": [_sample("inst-a")]}, settings={"other": 1})

    assert not _problems(tmp_path, _campaign(), {})


def test_changed_fingerprint_is_a_problem(tmp_path: Path) -> None:
    _write_run(
        tmp_path, "1", {"vendor/model-x": [_sample("inst-a")]}, fingerprints={"inst-a": "f1"}
    )

    problems = _problems(tmp_path, _campaign(), {"inst-a": "f2"})

    assert len(problems) == 1 and "inst-a was re-measured" in problems[0]


def test_errored_results_are_not_checked_for_drift(tmp_path: Path) -> None:
    _write_run(
        tmp_path,
        "1",
        {"vendor/model-x": [_sample("inst-a", score=None, termination="error: x")]},
        fingerprints={"inst-a": "f1"},
    )

    assert not _problems(tmp_path, _campaign(), {"inst-a": "f2"})


def test_more_valid_trials_than_wanted_is_a_problem(tmp_path: Path) -> None:
    _write_run(tmp_path, "1", {"vendor/model-x": [_sample("inst-a")]})
    # Not byte-identical to run 1: merge_results reads identical files once.
    _write_run(tmp_path, "2", {"vendor/model-x": [_sample("inst-a", score="I")]})

    problems = _problems(tmp_path, _campaign(), {})

    assert problems == [
        "inst-a/react/vendor/model-x has 2 valid results but trials is 1. Exclude the extra "
        "ones or raise trials."
    ]


def test_unknown_agents_and_models_are_problems(tmp_path: Path) -> None:
    problems = _problems(tmp_path, _campaign(agents=["nope"], models=["vendor/gone"]), {})

    assert problems == [
        "unknown agent(s) in campaign.yaml: nope",
        "model(s) not in models.yaml: vendor/gone",
    ]


def test_round_batches_one_call_when_cells_share_instances() -> None:
    cells_to_run = [
        Cell(instance, "react", model)
        for instance in ("inst-a", "inst-b")
        for model in ("vendor/model-x", "vendor/model-y")
    ]

    assert round_batches(cells_to_run) == [
        Batch(("inst-a", "inst-b"), ("react",), ("vendor/model-x", "vendor/model-y"))
    ]


def test_round_batches_splits_differing_instance_sets() -> None:
    cells_to_run = [
        Cell("inst-a", "react", "vendor/model-x"),
        Cell("inst-b", "react", "vendor/model-x"),
        Cell("inst-a", "react", "vendor/model-y"),
        Cell("inst-a", "basic-agent", "vendor/model-y"),
    ]

    assert round_batches(cells_to_run) == [
        Batch(("inst-a",), ("basic-agent", "react"), ("vendor/model-y",)),
        Batch(("inst-a", "inst-b"), ("react",), ("vendor/model-x",)),
    ]


def test_summary_counts_only_valid_non_excluded_results(tmp_path: Path) -> None:
    _write_run(
        tmp_path,
        "1",
        {
            "vendor/model-x": [_sample("inst-a"), _sample("inst-b", score="I")],
            "vendor/model-y": [_sample("inst-a", score=None, termination="error: x")],
        },
    )
    _write_run(tmp_path, "2", {"vendor/model-y": [_sample("inst-b")]})
    add_exclusion("camp", Exclusion(run="run-2", reason="bug"), tmp_path)
    campaign = _campaign()

    summary = summarize_campaign(
        campaign, load_results("camp", tmp_path), load_exclusions("camp", tmp_path)
    )

    x, y = summary
    assert (x.model, x.results, x.passed, x.pass_rate, x.complete_cells) == (
        "vendor/model-x",
        2,
        1,
        0.5,
        2,
    )
    assert x.total_cost_usd == 1.0
    assert (y.results, y.pass_rate, y.total_cost_usd, y.complete_cells) == (0, None, None, 0)


def test_write_analysis_writes_every_file(tmp_path: Path) -> None:
    _write_run(tmp_path, "1", {"vendor/model-x": [_sample("inst-a"), _sample("inst-b")]})
    add_exclusion("camp", Exclusion(instance="inst-b", reason="bad instance"), tmp_path)
    stats = [{"instance_id": "inst-a", "gold_files": 3}]

    paths = write_analysis(
        "camp",
        _campaign(),
        load_results("camp", tmp_path),
        load_exclusions("camp", tmp_path),
        stats,
        root=tmp_path,
    )

    assert {path.name for path in paths} == {
        "results.json",
        "results.csv",
        "excluded.csv",
        "summary.csv",
        "instances.csv",
        "component_failures.csv",
        # The campaign has two models, so its results are also laid out paired.
        "paired.csv",
        "paired_summary.csv",
    }
    analysis = tmp_path / "camp" / "analysis"
    with (analysis / "results.csv").open() as handle:
        assert [row["instance_id"] for row in csv.DictReader(handle)] == ["inst-a"]
    with (analysis / "excluded.csv").open() as handle:
        assert [row["excluded_reason"] for row in csv.DictReader(handle)] == ["bad instance"]
    assert len(json.loads((analysis / "results.json").read_text())) == 1


def test_helpers() -> None:
    assert spec_model_id("openrouter/vendor/model-x") == "vendor/model-x"
    assert run_name("20261018T160554Z-bde56a") == "run-20261018T160554Z-bde56a"
    assert run_name("run-1") == "run-1"


def test_list_runs_sorted(tmp_path: Path) -> None:
    _write_run(tmp_path, "2", {})
    _write_run(tmp_path, "1", {})

    assert list_runs("camp", tmp_path) == ["run-1", "run-2"]


def test_results_from_two_harness_commits_are_a_problem(tmp_path: Path) -> None:
    clean = {"dirty": False}
    _write_run(
        tmp_path,
        "1",
        {"vendor/model-x": [_sample("inst-a")]},
        harness={"commit": "a" * 40, **clean},
    )
    _write_run(
        tmp_path,
        "2",
        {"vendor/model-y": [_sample("inst-a")]},
        harness={"commit": "b" * 40, **clean},
    )

    problems = _problems(tmp_path, _campaign(), {})

    assert len(problems) == 1 and "2 harness commits" in problems[0]
    assert "aaaaaaaaaaaa: run-1" in problems[0] and "bbbbbbbbbbbb: run-2" in problems[0]


def test_one_harness_commit_is_not_a_problem(tmp_path: Path) -> None:
    harness = {"commit": "a" * 40, "dirty": False}
    _write_run(tmp_path, "1", {"vendor/model-x": [_sample("inst-a")]}, harness=harness)
    _write_run(tmp_path, "2", {"vendor/model-y": [_sample("inst-a")]}, harness=harness)

    assert not _problems(tmp_path, _campaign(), {})


def test_a_run_from_uncommitted_changes_is_a_problem(tmp_path: Path) -> None:
    _write_run(
        tmp_path,
        "1",
        {"vendor/model-x": [_sample("inst-a")]},
        harness={"commit": "a" * 40, "dirty": True},
    )

    problems = _problems(tmp_path, _campaign(), {})

    assert len(problems) == 1 and "uncommitted changes" in problems[0] and "run-1" in problems[0]


def test_harness_revision_reads_the_commit_and_dirty_state(tmp_path: Path) -> None:
    def git(*args: str) -> None:
        subprocess.run(["git", "-C", str(tmp_path), *args], check=True, capture_output=True)

    git("init", "-q")
    git("config", "user.email", "t@example.com")
    git("config", "user.name", "t")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_text("x = 1\n")
    (tmp_path / "notes.txt").write_text("unrelated\n")
    git("add", "src")
    git("commit", "-q", "-m", "c")

    clean = harness_revision(tmp_path)
    assert clean["dirty"] is False and len(clean["commit"]) == 40  # notes.txt isn't harness

    (tmp_path / "src" / "a.py").write_text("x = 2\n")
    assert harness_revision(tmp_path)["dirty"] is True


def test_harness_revision_outside_a_repository_is_unknown(tmp_path: Path) -> None:
    assert harness_revision(tmp_path) == {"commit": None, "dirty": None}
