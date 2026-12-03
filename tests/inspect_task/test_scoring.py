"""Unit tests for `pqcbench.inspect_task.scoring`'s pure helpers."""

from __future__ import annotations

from pathlib import Path

from pydantic import HttpUrl

from pqcbench.inspect_task.scoring import _pct_of_budget, _write_agent_patch
from pqcbench.schema import Instance, MigrationBucket

_SHA_A = "a" * 40
_SHA_B = "b" * 40


def _instance(
    id: str = "some-id",  # pylint: disable=redefined-builtin
    dependency_paths: tuple[str, ...] = (),
) -> Instance:
    return Instance(
        id=id,
        repo_url=HttpUrl("https://github.com/o/r"),
        languages=["java"],
        base_commit=_SHA_A,
        gold_commit=_SHA_B,
        gold_patch_path="gold.patch",
        test_patch_path="test.patch",
        problem_statement="Add ML-KEM support.",
        bucket=MigrationBucket.ASSISTED,
        fail_to_pass=["x"],
        dependency_paths=dependency_paths,
    )


def test_write_agent_patch_writes_under_agent_model_and_instance_id(tmp_path: Path) -> None:
    path = _write_agent_patch(
        tmp_path, "react", "openrouter/openai/gpt-4o-mini", _instance(), "PATCH TEXT"
    )

    assert path == tmp_path / "react__openrouter__openai__gpt-4o-mini__some-id.patch"
    assert path.read_text() == "PATCH TEXT"


def test_write_agent_patch_creates_patches_dir(tmp_path: Path) -> None:
    nested = tmp_path / "patches" / "run-x"
    _write_agent_patch(nested, "react", "some/model", _instance(), "diff")

    assert nested.is_dir()


def test_pct_of_budget_divides_used_by_limit() -> None:
    assert _pct_of_budget(25.0, 100.0) == 0.25


def test_pct_of_budget_is_none_when_limit_unset() -> None:
    assert _pct_of_budget(25.0, None) is None


def test_pct_of_budget_is_none_when_used_unset() -> None:
    assert _pct_of_budget(None, 100.0) is None


def test_build_score_records_discarded_test_file_changes_by_kind() -> None:
    from pqcbench.authoring.diff_split import TestFileChange
    from pqcbench.inspect_task.scoring import build_score
    from pqcbench.scorer.patch_scorer import ScoreResult

    changes = [
        TestFileChange(path="tests/test_a.py", change="added"),
        TestFileChange(path="b_test.go", change="modified"),
        TestFileChange(path="c_test.go", change="modified"),
        TestFileChange(path="src/x.py", change="renamed", old_path="tests/test_x.py"),
    ]
    score = build_score(
        ScoreResult(correct=True, explanation="F2P 1/1", stripped_test_changes=changes),
        agent_id="react",
        stop_reason="stop",
        total_tokens=1,
        total_cost_usd=0.0,
        max_agent_messages=None,
        max_per_instance_tokens=None,
        max_agent_cost_usd=None,
    )
    assert isinstance(score.value, dict)
    assert {k: score.value[k] for k in score.value if k.startswith("test_files_")} == {
        "test_files_added": 1,
        "test_files_modified": 2,
        "test_files_deleted": 0,
        "test_files_renamed": 1,
    }
    assert score.metadata is not None
    assert score.metadata["stripped_test_changes"][3] == {
        "path": "src/x.py",
        "change": "renamed",
        "old_path": "tests/test_x.py",
    }
