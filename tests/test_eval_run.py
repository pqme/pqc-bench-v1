"""`eval.run.run_batch`: the arguments it hands `inspect_eval`."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from pqcbench.config import EvalSettings
from pqcbench.eval import run as eval_run


def test_one_sample_error_does_not_fail_the_whole_eval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Inspect's default cancels every other sample of the model on the first error; an
    errored sample is refilled by `campaign run`, so it must not take the rest down."""
    seen: dict[str, Any] = {}
    monkeypatch.setattr(eval_run, "pqcbench_task", lambda **_: "task")
    monkeypatch.setattr(
        eval_run, "inspect_eval", lambda _tasks, **kwargs: seen.update(kwargs) or []
    )
    eval_run.run_batch(
        [object()],  # type: ignore[list-item]
        [],
        settings=EvalSettings(),
        capabilities={},
        bench_root=tmp_path,
        patches_dir=tmp_path / "patches",
        log_dir=tmp_path / "logs",
    )
    assert seen["fail_on_error"] is False
