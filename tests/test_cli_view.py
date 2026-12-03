"""`pqcbench view --campaign` points the viewer at the campaign's own log directory."""

from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from pqcbench.cli import app
from pqcbench.cli import view as view_module


def test_view_campaign_uses_the_campaign_log_dir(tmp_path: Path, monkeypatch) -> None:
    """The viewer is started on results/campaigns/<name>/inspect-logs."""
    logs = tmp_path / "campaigns" / "c1" / "inspect-logs"
    logs.mkdir(parents=True)
    monkeypatch.setenv("PQCBENCH_RESULTS_DIR", str(tmp_path))
    calls: list[list[str]] = []
    monkeypatch.setattr(view_module.subprocess, "run", lambda cmd, **_: calls.append(cmd))
    result = CliRunner().invoke(app, ["view", "--campaign", "c1", "--no-open-browser"])
    assert result.exit_code == 0, result.output
    assert str(logs) in calls[0]


def test_view_rejects_campaign_with_log_dir(tmp_path: Path) -> None:
    """The two ways of naming a directory are exclusive."""
    result = CliRunner().invoke(
        app, ["view", "--campaign", "c1", "--log-dir", str(tmp_path), "--no-open-browser"]
    )
    assert result.exit_code == 2
