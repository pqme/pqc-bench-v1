"""Unit tests for agent-phase progress logging."""

from __future__ import annotations

import asyncio
import logging
import re
from pathlib import Path

import pytest
from inspect_ai import Task, eval as inspect_eval
from inspect_ai.dataset import Sample
from inspect_ai.hooks import ModelUsageData
from inspect_ai.model import ModelUsage, get_model
from inspect_ai.solver import chain, generate

from pqcbench.eval.progress import AgentProgressHooks, format_progress, track_agent_progress


def test_format_progress_with_budgets() -> None:
    line = format_progress("kage", 7, (123_456, 2_000_000), (0.0123, 2.0))
    assert line == "[kage] agent turn 7: 123,456 (6% of 2,000,000) tokens, $0.0123 (1% of $2.0000)"


def test_format_progress_without_budgets() -> None:
    assert format_progress("kage", 1, (900, None), (0.0, None)) == (
        "[kage] agent turn 1: 900 tokens, $0.0000"
    )


def test_hook_ignores_model_calls_outside_a_pqcbench_sample(
    caplog: pytest.LogCaptureFixture,
) -> None:
    data = ModelUsageData(model_name="m", usage=ModelUsage(), call_duration=0.0)
    with caplog.at_level(logging.INFO, logger="pqcbench.eval.progress"):
        asyncio.run(AgentProgressHooks().on_model_usage(data))
    assert not caplog.records


def test_hook_logs_each_model_call_of_a_marked_sample(
    caplog: pytest.LogCaptureFixture, tmp_path: Path
) -> None:
    task = Task(
        dataset=[Sample(id="some-instance", input="hi")],
        solver=chain(track_agent_progress(), generate(), generate()),
    )
    with caplog.at_level(logging.INFO, logger="pqcbench.eval.progress"):
        inspect_eval(task, model=get_model("mockllm/model"), display="none", log_dir=str(tmp_path))
    # Inspect prefixes a log record made inside a sample with a `sample=<id>` line.
    turns = re.findall(
        r"\[some-instance\] agent turn (\d+): [\d,]+ tokens",
        "\n".join(r.getMessage() for r in caplog.records if r.name == "pqcbench.eval.progress"),
    )
    assert turns == ["1", "2"]
