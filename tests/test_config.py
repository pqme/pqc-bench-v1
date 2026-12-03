"""Unit tests for EvalSettings' budget-related defaults. Constructed with chdir'd away from
the repo root and every PQCBENCH_* env var cleared — this repo's own .env sets several of
these for local use, and pydantic-settings reads a relative ./.env file directly (not just
os.environ), so a test of "what's the true default" has to hide from it the same way
tests/test_inspect_task.py's cost-limit tests already do."""

from __future__ import annotations

from pathlib import Path

import pytest

from pqcbench.config import EvalSettings


def _isolated_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> EvalSettings:
    for name in (
        "PQCBENCH_MAX_AGENT_MESSAGES",
        "PQCBENCH_MAX_PER_INSTANCE_TOKENS",
        "PQCBENCH_MAX_AGENT_COST_USD",
        "PQCBENCH_MAX_OUTPUT_TOKENS_PER_TURN",
        "PQCBENCH_MAX_RUN_TOKENS",
        "PQCBENCH_MAX_RUN_COST_USD",
        "PQCBENCH_BASH_TIMEOUT_SECONDS",
        "PQCBENCH_MAX_TOOL_OUTPUT_BYTES",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)
    return EvalSettings()


def test_max_agent_messages_defaults_to_unlimited(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert _isolated_settings(tmp_path, monkeypatch).max_agent_messages is None


def test_max_per_instance_tokens_defaults_to_unlimited(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert _isolated_settings(tmp_path, monkeypatch).max_per_instance_tokens is None


def test_max_agent_cost_usd_defaults_to_unlimited(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert _isolated_settings(tmp_path, monkeypatch).max_agent_cost_usd is None


def test_max_output_tokens_per_turn_defaults_to_a_small_budget_not_a_capability_ceiling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Deliberately small (a budget choice) — not raised to match any model's real max
    # output capacity (Claude Sonnet 4.5: 64,000; Claude Sonnet 5: 128,000, per OpenRouter).
    assert _isolated_settings(tmp_path, monkeypatch).max_output_tokens_per_turn == 8_192


def test_max_run_tokens_defaults_to_unlimited(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert _isolated_settings(tmp_path, monkeypatch).max_run_tokens is None


def test_max_run_cost_usd_defaults_to_unlimited(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert _isolated_settings(tmp_path, monkeypatch).max_run_cost_usd is None


def test_bash_timeout_seconds_defaults_to_five_minutes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert _isolated_settings(tmp_path, monkeypatch).bash_timeout_seconds == 300


def test_bash_timeout_seconds_reads_from_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PQCBENCH_BASH_TIMEOUT_SECONDS", "45")
    monkeypatch.chdir(tmp_path)
    assert EvalSettings().bash_timeout_seconds == 45


def test_max_tool_output_bytes_defaults_below_inspects_own_16kib(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert _isolated_settings(tmp_path, monkeypatch).max_tool_output_bytes == 4_096


def test_max_tool_output_bytes_reads_from_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PQCBENCH_MAX_TOOL_OUTPUT_BYTES", "2048")
    monkeypatch.chdir(tmp_path)
    assert EvalSettings().max_tool_output_bytes == 2048
