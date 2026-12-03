"""Tests for the component-variant commands (`derive-variant`, `component-matrix`) and for how
variants are kept apart from whole-migration instances (`resplit --all`, `load_all_instances`),
against a temporary bench. Nothing here needs Docker."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from pqcbench.authoring.draft import DRAFT_FILENAME, InstanceDraft
from pqcbench.authoring.validate import load_all_instances
from pqcbench.cli import app
from pqcbench.docker.client import ExecResult
from tests.docker_fakes import FakeDockerClient
from tests.docker_runner_fixtures import COLLECT_CMD
from tests.variant_fixtures import GOLD, HOLE, finish_variant, write_parent

PARENT = "lib-1234abcd"

runner = CliRunner(env={"COLUMNS": "200"})


def _run(bench: Path, *args: str):
    return runner.invoke(app, [*args, "--bench-root", str(bench)])


def test_derive_variant_command_writes_the_variant(tmp_path: Path) -> None:
    write_parent(tmp_path)

    result = _run(tmp_path, "derive-variant", PARENT, "keygen")

    assert result.exit_code == 0, result.output
    assert "derived" in result.output and f"{PARENT}-x-keygen" in result.output
    draft = InstanceDraft.model_validate_json(
        (tmp_path / "instances" / f"{PARENT}-x-keygen" / DRAFT_FILENAME).read_text()
    )
    assert draft.parent_id == PARENT


def test_derive_variant_command_reports_errors_instead_of_a_traceback(tmp_path: Path) -> None:
    write_parent(tmp_path)
    assert _run(tmp_path, "derive-variant", PARENT, "keygen").exit_code == 0

    again = _run(tmp_path, "derive-variant", PARENT, "keygen")
    assert again.exit_code == 1
    assert "--force" in again.output

    assert _run(tmp_path, "derive-variant", PARENT, "keygen", "--force").exit_code == 0

    unknown = _run(tmp_path, "derive-variant", PARENT, "decaps")
    assert unknown.exit_code == 1
    assert "no component 'decaps'" in unknown.output


def _two_measured_variants(bench: Path, encaps_fail_to_pass: list[str]) -> None:
    write_parent(bench)
    for component, fail_to_pass in (
        ("keygen", ["t_keygen", "t_both"]),
        ("encaps", encaps_fail_to_pass),
    ):
        assert _run(bench, "derive-variant", PARENT, component).exit_code == 0
        finish_variant(bench / "instances" / f"{PARENT}-x-{component}", fail_to_pass=fail_to_pass)


def test_component_matrix_command_summarizes_the_measured_variants(tmp_path: Path) -> None:
    _two_measured_variants(tmp_path, ["t_encaps", "t_both"])

    result = _run(tmp_path, "component-matrix", PARENT)

    assert result.exit_code == 0, result.output
    assert "keygen" in result.output and "encaps" in result.output
    # The parent's fail_to_pass is t_keygen, t_encaps, t_both: all covered by a hole.
    assert "fail under no hole" not in result.output
    assert "cannot tell" not in result.output


def test_component_matrix_command_flags_indistinguishable_and_uncovered(tmp_path: Path) -> None:
    _two_measured_variants(tmp_path, ["t_keygen", "t_both"])

    result = _run(tmp_path, "component-matrix", PARENT)

    assert result.exit_code == 0, result.output
    assert "cannot tell encaps, keygen apart" in result.output
    assert "1 of the parent's 3" in result.output and "fail under no hole" in result.output


def test_component_matrix_command_needs_variants(tmp_path: Path) -> None:
    write_parent(tmp_path)
    result = _run(tmp_path, "component-matrix", PARENT)
    assert result.exit_code == 1
    assert "no component variants yet" in result.output


def test_resplit_all_skips_variants_and_a_named_variant_fails_cleanly(tmp_path: Path) -> None:
    write_parent(tmp_path)
    assert _run(tmp_path, "derive-variant", PARENT, "keygen").exit_code == 0
    variant_id = f"{PARENT}-x-keygen"

    everything = _run(tmp_path, "resplit", "--all")
    assert variant_id not in everything.output
    assert PARENT in everything.output

    named = _run(tmp_path, "resplit", variant_id)
    assert named.exit_code == 1
    assert "component variant" in named.output
    assert f"derive-variant {PARENT} keygen --force" in " ".join(named.output.split())


def test_load_all_instances_keeps_variants_out_unless_asked(tmp_path: Path) -> None:
    write_parent(tmp_path)
    assert _run(tmp_path, "derive-variant", PARENT, "keygen").exit_code == 0
    finish_variant(tmp_path / "instances" / f"{PARENT}-x-keygen")

    assert [i.id for i in load_all_instances(tmp_path)] == [PARENT]
    assert [i.id for i in load_all_instances(tmp_path, include_variants=True)] == [
        PARENT,
        f"{PARENT}-x-keygen",
    ]


def test_validate_command_accepts_a_finished_variant(tmp_path: Path) -> None:
    write_parent(tmp_path)
    assert _run(tmp_path, "derive-variant", PARENT, "keygen").exit_code == 0
    variant_dir = tmp_path / "instances" / f"{PARENT}-x-keygen"
    finish_variant(variant_dir)

    raw = json.loads((variant_dir / DRAFT_FILENAME).read_text())
    assert raw["parent_id"] == PARENT and raw["_todo"] == []
    result = _run(tmp_path, "validate", f"{PARENT}-x-keygen")
    assert result.exit_code == 0, result.output


def test_component_matrix_command_reports_unattributed_tests(tmp_path: Path) -> None:
    _two_measured_variants(tmp_path, ["t_encaps", "t_both"])
    keygen_dir = tmp_path / "instances" / f"{PARENT}-x-keygen"
    finish_variant(keygen_dir, none_to_pass=["t_both"])

    result = _run(tmp_path, "component-matrix", PARENT)

    assert result.exit_code == 0, result.output
    assert "Unattributed" in result.output
    # t_both is only attributable to encaps now, so it no longer counts as shared.
    assert "attributed to no component" not in result.output


def _check_variant_setup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, xml: str
) -> tuple[Path, FakeDockerClient]:
    """A finished variant whose measured tests are `t#t_keygen` (F2P) and `t#t_other` (P2P),
    with `RealDockerClient` swapped for a fake that reports `xml` as the test results."""
    write_parent(tmp_path)
    assert _run(tmp_path, "derive-variant", PARENT, "keygen").exit_code == 0
    variant_dir = tmp_path / "instances" / f"{PARENT}-x-keygen"
    finish_variant(variant_dir, fail_to_pass=["t#t_keygen"], pass_to_pass=["t#t_other"])
    client = FakeDockerClient()
    client.exec_responses[COLLECT_CMD] = ExecResult(0, xml)
    monkeypatch.setattr("pqcbench.docker.client.RealDockerClient", lambda: client)
    monkeypatch.setattr("pqcbench.cli.authoring.gh_auth_token", lambda: None)
    return variant_dir, client


_ALL_PASS = (
    '<testsuite><testcase classname="t" name="t_keygen"/>'
    '<testcase classname="t" name="t_other"/></testsuite>'
)
_KEYGEN_FAILS = (
    '<testsuite><testcase classname="t" name="t_keygen"><failure message="x"/></testcase>'
    '<testcase classname="t" name="t_other"/></testsuite>'
)


def test_check_variant_scores_the_variants_own_solution_with_the_provided_patches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    variant_dir, client = _check_variant_setup(tmp_path, monkeypatch, _ALL_PASS)

    result = _run(tmp_path, "check-variant", f"{PARENT}-x-keygen")

    assert result.exit_code == 0, result.output
    assert "solution OK" in result.output
    written = {c[1][2]: c[1][3] for c in client.calls if c[0] == "put_text_file"}
    assert written["__pqcbench_provided_1.patch"] == GOLD
    assert written["__pqcbench_provided_2.patch"] == HOLE
    # the submission is the variant's own gold.patch, i.e. the reversed hole
    assert written["__pqcbench_gold.patch"] == (variant_dir / "gold.patch").read_text()


def test_check_variant_fails_when_the_own_solution_does_not_pass_the_measured_tests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _check_variant_setup(tmp_path, monkeypatch, _KEYGEN_FAILS)

    result = _run(tmp_path, "check-variant", f"{PARENT}-x-keygen")

    assert result.exit_code == 1
    assert "not accepted (tests_failed)" in " ".join(result.output.split())


def test_check_variant_refuses_a_whole_migration_and_an_undiscovered_variant(
    tmp_path: Path,
) -> None:
    write_parent(tmp_path)
    whole = _run(tmp_path, "check-variant", PARENT)
    assert whole.exit_code == 1 and "not a component variant" in whole.output

    assert _run(tmp_path, "derive-variant", PARENT, "keygen").exit_code == 0
    pending = _run(tmp_path, "check-variant", f"{PARENT}-x-keygen")
    assert pending.exit_code == 1 and "discover-tests" in " ".join(pending.output.split())


def test_component_matrix_command_shows_own_tests(tmp_path: Path) -> None:
    _two_measured_variants(tmp_path, ["t_encaps", "t_both"])
    encaps_dir = tmp_path / "instances" / f"{PARENT}-x-encaps"
    (encaps_dir / "enrichment.patch").write_text("x")
    finish_variant(
        encaps_dir,
        fail_to_pass=["t_encaps", "t_both", "t_own"],
        enrichment_patch_path="enrichment.patch",
    )

    result = _run(tmp_path, "component-matrix", PARENT)

    assert result.exit_code == 0, result.output
    assert "Own tests" in result.output
