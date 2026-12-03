"""Unit tests for pqcbench.cli.completion's shell-completion helpers, and the shared
instance-id listing they (and `list-instances`) reuse."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import typer

from pqcbench.authoring.draft import list_instance_ids
from pqcbench.cli.completion import _complete_agent, _complete_model, _complete_path


def _fake_context(bench_root: Path | None) -> typer.Context:
    # _complete_path only ever reads ctx.params.get("bench_root") — a real typer.Context
    # needs a full Click Command to construct, which is unnecessary ceremony for exercising
    # that one line of decision logic.
    return cast(typer.Context, SimpleNamespace(params={"bench_root": bench_root}))


def _make_instance_dir(bench_root: Path, instance_id: str) -> None:
    instance_dir = bench_root / "instances" / instance_id
    instance_dir.mkdir(parents=True)
    (instance_dir / "instance.json").write_text(json.dumps({"id": instance_id}))


def test_list_instance_ids_returns_sorted_ids_with_instance_json(tmp_path: Path) -> None:
    _make_instance_dir(tmp_path, "b-instance")
    _make_instance_dir(tmp_path, "a-instance")
    (tmp_path / "instances" / "not-an-instance").mkdir(parents=True)

    assert list_instance_ids(tmp_path) == ["a-instance", "b-instance"]


def test_list_instance_ids_missing_instances_dir_returns_empty(tmp_path: Path) -> None:
    assert list_instance_ids(tmp_path) == []


def test_complete_path_filters_by_incomplete_prefix(tmp_path: Path) -> None:
    _make_instance_dir(tmp_path, "keycloak-a")
    _make_instance_dir(tmp_path, "keycloak-b")
    _make_instance_dir(tmp_path, "other")
    ctx = _fake_context(tmp_path)

    assert sorted(_complete_path(ctx, "keycloak")) == ["keycloak-a", "keycloak-b"]


def test_complete_path_falls_back_to_default_bench_root_when_unset() -> None:
    ctx = _fake_context(None)

    # DEFAULT_BENCH_ROOT is the real repo's bench/ dir; just confirm this doesn't raise
    # and returns a list, for a prefix unlikely to collide with a real instance id.
    assert isinstance(_complete_path(ctx, "nonexistent-prefix-xyz"), list)


def test_complete_model_filters_by_incomplete_prefix() -> None:
    matches = _complete_model("anthropic/claude-sonnet")

    assert matches  # EVAL_MODELS has at least one anthropic/claude-sonnet* entry
    assert all(model_id.startswith("anthropic/claude-sonnet") for model_id in matches)


def test_complete_model_no_match_returns_empty() -> None:
    assert _complete_model("nonexistent-provider/nonexistent-model") == []


def test_complete_agent_filters_by_incomplete_prefix() -> None:
    matches = _complete_agent("rea")

    assert matches == ["react"]


def test_complete_agent_no_match_returns_empty() -> None:
    assert _complete_agent("nonexistent-agent") == []
