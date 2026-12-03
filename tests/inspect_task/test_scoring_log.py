"""Unit tests for saving the scoring container's output next to the agent patch."""

from __future__ import annotations

from pathlib import Path

from pqcbench.inspect_task.scoring import scoring_log_path, write_scoring_log
from pqcbench.scorer.patch_scorer import ScoreResult


def test_write_scoring_log_saves_next_to_the_patch(tmp_path: Path) -> None:
    patch_path = tmp_path / "react__model__some-id.patch"
    write_scoring_log(
        patch_path, ScoreResult(correct=False, explanation="", scoring_log="$ [build]")
    )

    assert scoring_log_path(patch_path) == tmp_path / "react__model__some-id.log"
    assert scoring_log_path(patch_path).read_text() == "$ [build]"


def test_write_scoring_log_skips_an_empty_log(tmp_path: Path) -> None:
    patch_path = tmp_path / "react__model__some-id.patch"
    write_scoring_log(patch_path, ScoreResult(correct=False, explanation=""))

    assert not scoring_log_path(patch_path).exists()
