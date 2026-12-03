"""Tests for the `pqcbench campaign` commands and their shell completions, against a
temporary campaigns/ directory and stubbed instance loading. `campaign run` is only
exercised up to its plan (--dry-run): the real run path is `eval.run`'s, shared with
`pqcbench run`."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
import typer
import yaml
from typer.testing import CliRunner

from pqcbench.cli import app
from pqcbench.cli.completion import (
    _complete_campaign,
    _complete_campaign_instance,
    _complete_campaign_model,
    _complete_campaign_run,
)

INSTANCES = ["inst-a", "inst-b"]
VARIANTS = ["inst-a-x-keygen"]
MODEL = "google/gemini-3.8-flash"

runner = CliRunner()


@pytest.fixture(name="campaigns_root")
def _campaigns_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "campaigns"
    monkeypatch.setattr("pqcbench.campaign.CAMPAIGNS_DIR", root)
    monkeypatch.setattr(
        "pqcbench.cli.campaign_cmds.load_all_instances",
        lambda _root, include_variants=False: [
            SimpleNamespace(
                id=i,
                discovery_fingerprint=f"fp-{i}",
                parent_id="inst-a" if i in VARIANTS else None,
                component=None,
                component_role=None,
            )
            for i in INSTANCES + (VARIANTS if include_variants else [])
        ],
    )
    monkeypatch.setenv("PQCBENCH_MAX_AGENT_COST_USD", "2.0")
    return root


def _invoke(*args: str) -> Any:
    return runner.invoke(app, ["campaign", *args])


def _init(*extra: str) -> Any:
    return _invoke(
        "init", "camp", "-i", "inst-a", "-i", "inst-b", "-a", "react", "-m", MODEL, *extra
    )


def _run_file(
    path: Path, *, cost: float = 2.0, instance: str = "inst-a", model: str = MODEL
) -> Path:
    data = {
        "metadata": {"settings": {"max_agent_cost_usd": cost}},
        "models": [
            {
                "agent": "react",
                "model": f"openrouter/{model}",
                "samples": [
                    {"instance_id": instance, "score": "C", "termination_reason": "completed"}
                ],
            }
        ],
    }
    path.write_text(json.dumps(data))
    return path


def _context(args: list[str] | None = None, **params: Any) -> typer.Context:
    return cast(typer.Context, SimpleNamespace(params=params, args=args or []))


def test_init_writes_campaign_with_pinned_settings(campaigns_root: Path) -> None:
    result = _init("--trials", "2")

    assert result.exit_code == 0, result.output
    spec = yaml.safe_load((campaigns_root / "camp" / "campaign.yaml").read_text())
    assert spec["instances"] == INSTANCES
    assert spec["trials"] == 2
    assert spec["settings"]["max_agent_cost_usd"] == 2.0
    assert (campaigns_root / "camp" / "runs").is_dir()


def test_init_all_instances(campaigns_root: Path) -> None:
    result = _invoke("init", "camp", "--all-instances", "-m", MODEL)

    assert result.exit_code == 0, result.output
    spec = yaml.safe_load((campaigns_root / "camp" / "campaign.yaml").read_text())
    assert spec["instances"] == INSTANCES
    assert spec["agents"] == ["react"]


def test_init_all_instances_leaves_component_variants_out(campaigns_root: Path) -> None:
    result = _invoke("init", "camp", "--all-instances", "-m", MODEL)

    assert result.exit_code == 0, result.output
    spec = yaml.safe_load((campaigns_root / "camp" / "campaign.yaml").read_text())
    assert not set(VARIANTS) & set(spec["instances"])


def test_init_accepts_a_named_component_variant(campaigns_root: Path) -> None:
    result = _invoke("init", "camp", "-i", VARIANTS[0], "-m", MODEL)

    assert result.exit_code == 0, result.output
    spec = yaml.safe_load((campaigns_root / "camp" / "campaign.yaml").read_text())
    assert spec["instances"] == VARIANTS


@pytest.mark.parametrize(
    "args",
    [
        ("init", "camp", "-m", MODEL),
        ("init", "camp", "--all-instances", "-i", "inst-a"),
        ("init", "camp", "-i", "inst-z"),
        ("init", "camp", "-i", "inst-a", "-m", "vendor/unknown"),
    ],
)
def test_init_rejects_bad_input(campaigns_root: Path, args: tuple[str, ...]) -> None:
    result = _invoke(*args)

    assert result.exit_code == 1
    assert not (campaigns_root / "camp").exists()


def test_import_then_status_and_dry_run(campaigns_root: Path, tmp_path: Path) -> None:
    _init()
    run_file = _run_file(tmp_path / "run-20261001T000000Z-aaaaaa.json")

    assert _invoke("import", "camp", str(run_file)).exit_code == 0
    assert (campaigns_root / "camp" / "runs" / run_file.name).is_file()
    again = _invoke("import", "camp", str(run_file))
    assert again.exit_code == 0 and "already imported" in again.output

    status = _invoke("status", "camp", "--missing")
    assert status.exit_code == 0, status.output
    assert "1 complete" in " ".join(status.output.split()) and "inst-b" in status.output

    plan = _invoke("run", "camp", "--dry-run")
    assert plan.exit_code == 0, plan.output
    assert "1 cell(s) short" in plan.output


def test_import_rejects_other_settings_and_foreign_cells(
    campaigns_root: Path, tmp_path: Path
) -> None:
    _init()

    other_budget = _invoke("import", "camp", str(_run_file(tmp_path / "run-1.json", cost=5.0)))
    foreign = _invoke("import", "camp", str(_run_file(tmp_path / "run-2.json", instance="inst-z")))

    assert other_budget.exit_code == 1 and "different settings" in other_budget.output
    assert foreign.exit_code == 1 and "outside the campaign" in foreign.output
    assert not list((campaigns_root / "camp" / "runs").glob("run-*.json"))


def test_exclude_records_reason_and_reopens_the_cell(campaigns_root: Path, tmp_path: Path) -> None:
    _init()
    _invoke("import", "camp", str(_run_file(tmp_path / "run-20261001T000000Z-aaaaaa.json")))

    result = _invoke(
        "exclude", "camp", "--run", "20261001T000000Z-aaaaaa", "-i", "inst-a", "-r", "harness bug"
    )

    assert result.exit_code == 0, result.output
    assert "Excluded 1 result(s)" in result.output
    entries = yaml.safe_load((campaigns_root / "camp" / "exclusions.yaml").read_text())
    assert entries[0]["run"] == "run-20261001T000000Z-aaaaaa"
    assert entries[0]["reason"] == "harness bug"
    assert "2 cell(s) short" in _invoke("run", "camp", "--dry-run").output
    # Already excluded: nothing new matches, so nothing is written.
    assert _invoke("exclude", "camp", "-i", "inst-a", "-r", "again").exit_code == 1


def test_exclude_requires_a_filter(campaigns_root: Path) -> None:
    _init()

    result = _invoke("exclude", "camp", "-r", "no filter")

    assert result.exit_code == 1
    assert not (campaigns_root / "camp" / "exclusions.yaml").exists()


def test_status_fails_on_drift(campaigns_root: Path, tmp_path: Path) -> None:
    _init()
    _invoke("import", "camp", str(_run_file(tmp_path / "run-1.json")))
    spec_path = campaigns_root / "camp" / "campaign.yaml"
    spec_path.write_text(
        spec_path.read_text().replace("max_agent_cost_usd: 2.0", "max_agent_cost_usd: 4.0")
    )

    result = _invoke("status", "camp")

    assert result.exit_code == 1
    assert "different settings" in result.output


def test_run_nothing_to_do_when_complete(campaigns_root: Path, tmp_path: Path) -> None:
    _init()
    _invoke("import", "camp", str(_run_file(tmp_path / "run-1.json")))
    _invoke("import", "camp", str(_run_file(tmp_path / "run-2.json", instance="inst-b")))

    result = _invoke("run", "camp")

    assert result.exit_code == 0
    assert "Nothing to run" in result.output


def test_run_rejects_instances_outside_the_campaign(campaigns_root: Path) -> None:
    _init()

    result = _invoke("run", "camp", "-i", "inst-z", "--dry-run")

    assert result.exit_code == 1
    assert "not in campaign camp" in result.output


def test_unknown_campaign(campaigns_root: Path) -> None:
    result = _invoke("status", "nope")

    assert result.exit_code == 1
    assert "no campaign 'nope'" in result.output


def test_completions(campaigns_root: Path, tmp_path: Path) -> None:
    _init()
    _invoke("import", "camp", str(_run_file(tmp_path / "run-20261001T000000Z-aaaaaa.json")))

    assert _complete_campaign("ca") == ["camp"]
    assert _complete_campaign("x") == []
    assert _complete_campaign_run(_context(name="camp"), "run-2026") == [
        "run-20261001T000000Z-aaaaaa"
    ]
    assert _complete_campaign_run(_context(), "") == []
    assert _complete_campaign_instance(_context(name="camp"), "inst-") == INSTANCES
    assert _complete_campaign_model(_context(name="camp"), "goo") == [MODEL]


def test_completion_finds_the_campaign_name_in_unparsed_args(
    campaigns_root: Path, tmp_path: Path
) -> None:
    _init()
    _invoke("import", "camp", str(_run_file(tmp_path / "run-20261001T000000Z-aaaaaa.json")))
    # What click 8.5 hands over while completing an option's value: `name` still unparsed.
    context = _context(["camp"], name=None)

    assert _complete_campaign_run(context, "") == ["run-20261001T000000Z-aaaaaa"]
    assert _complete_campaign_instance(context, "") == INSTANCES


def test_instance_completion_falls_back_without_a_campaign(
    campaigns_root: Path, tmp_path: Path
) -> None:
    bench = tmp_path / "bench"
    (bench / "instances" / "inst-q").mkdir(parents=True)
    (bench / "instances" / "inst-q" / "instance.json").write_text("{}")

    assert _complete_campaign_instance(_context(name="nope", bench_root=bench), "") == ["inst-q"]


def test_status_separates_the_two_tracks_when_a_campaign_has_both(campaigns_root: Path) -> None:
    assert _invoke("init", "camp", "-i", "inst-a", "-i", VARIANTS[0], "-m", MODEL).exit_code == 0

    result = runner.invoke(app, ["campaign", "status", "camp"], env={"COLUMNS": "200"})

    assert result.exit_code == 0, result.output
    assert "Track" in result.output
    assert "whole" in result.output and "component" in result.output


def test_status_has_no_track_column_for_a_whole_migration_campaign(campaigns_root: Path) -> None:
    assert _invoke("init", "camp", "--all-instances", "-m", MODEL).exit_code == 0

    result = _invoke("status", "camp")

    assert result.exit_code == 0, result.output
    assert "Track" not in result.output
