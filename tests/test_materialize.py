"""Tests for composing a component variant's starting tree into one net patch, and for the
dataset records built from it. The git sequence is checked against a fake runner; one test
runs real git on a local repository to check what the net patch actually contains."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest
from pydantic import HttpUrl

from pqcbench.authoring.export import instance_to_record, variant_starting_patch
from pqcbench.authoring.git_runner import SubprocessGitRunner
from pqcbench.authoring.materialize import starting_tree_patch
from pqcbench.authoring.validate import load_instance_for_discovery
from pqcbench.authoring.variant import derive_variant
from pqcbench.schema import ComponentRole, Instance, MigrationBucket
from tests.variant_fixtures import GOLD, HOLE, SHA_A, SHA_B, write_parent


class _RecordingGit:
    """Structurally a `GitRunner`: records each call and answers `diff` with canned text."""

    def __init__(self, diff: str = "NET-DIFF") -> None:
        self.calls: list[tuple[list[str], Path | None]] = []
        self.applied: list[str] = []
        self._diff = diff

    def run(self, args: list[str], cwd: Path | None = None) -> str:
        self.calls.append((args, cwd))
        if "apply" in args:
            self.applied.append(Path(args[-1]).read_text())
        return self._diff if "diff" in args else ""


def test_starting_tree_patch_fetches_the_base_applies_each_patch_and_diffs() -> None:
    git = _RecordingGit()

    patch = starting_tree_patch("https://github.com/o/r", SHA_A, ["ONE", "TWO"], git)

    assert patch == "NET-DIFF"
    verbs = [
        next(a for a in args if a in ("init", "fetch", "checkout", "apply", "add", "diff"))
        for args, _ in git.calls
    ]
    assert verbs == ["init", "fetch", "checkout", "apply", "apply", "add", "diff"]
    assert git.applied == ["ONE", "TWO"]
    fetch = git.calls[1][0]
    assert fetch[-2:] == ["https://github.com/o/r", SHA_A]
    assert "--depth" in fetch
    assert git.calls[-1][0] == ["diff", "--cached", "--binary"]
    cwds = {cwd for _, cwd in git.calls}
    assert len(cwds) == 1 and cwds != {None}


def test_starting_tree_patch_authenticates_through_a_header_not_the_url() -> None:
    git = _RecordingGit()
    starting_tree_patch("https://github.com/o/r", SHA_A, [], git, github_token="s3cret")

    fetch = git.calls[1][0]
    assert fetch[0] == "-c" and fetch[1].startswith("http.extraheader=AUTHORIZATION: basic ")
    assert not any("s3cret" in arg for args, _ in git.calls for arg in args)
    assert all("s3cret" not in arg for arg in fetch)


def test_starting_tree_patch_without_a_token_adds_no_auth() -> None:
    git = _RecordingGit()
    starting_tree_patch("https://github.com/o/r", SHA_A, [], git)
    assert "-c" not in git.calls[1][0]


def test_starting_tree_patch_cleans_up_its_scratch_checkout() -> None:
    git = _RecordingGit()
    starting_tree_patch("u", SHA_A, ["P"], git)
    (scratch,) = {cwd.parent for _, cwd in git.calls if cwd is not None}
    assert not scratch.exists()


def _git(repo: Path, *args: str) -> str:
    env = {
        **os.environ,
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_SYSTEM": os.devnull,
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": "t@example.org",
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@example.org",
    }
    return subprocess.run(
        ["git", *args], cwd=repo, env=env, check=True, capture_output=True, text=True
    ).stdout


def test_net_patch_shows_the_component_only_as_its_stubs(tmp_path: Path) -> None:
    origin = tmp_path / "origin"
    (origin / "src").mkdir(parents=True)
    _git(origin, "init", "-q")
    (origin / "src" / "kem.rs").write_text("fn old() {}\nfn end() {}\n")
    _git(origin, "add", "-A")
    _git(origin, "commit", "-q", "-m", "base")
    base = _git(origin, "rev-parse", "HEAD").strip()

    # GOLD adds real keygen+encaps; HOLE stubs keygen back out (see tests.variant_fixtures).
    net = starting_tree_patch(f"file://{origin}", base, [GOLD, HOLE], SubprocessGitRunner())

    assert "fn keygen() { todo!() }" in net
    assert "fn encaps() { real() }" in net  # a provided component stays real
    assert "fn keygen() { real() }" not in net  # the answer never appears
    # And it is a usable patch: applying it to the base gives the stubbed tree.
    (tmp_path / "patch.diff").write_text(net)
    _git(origin, "apply", str(tmp_path / "patch.diff"))
    assert (origin / "src" / "kem.rs").read_text() == (
        "fn old() {}\nfn keygen() { todo!() }\nfn encaps() { real() }\nfn end() {}\n"
    )


def test_a_patch_that_does_not_apply_raises(tmp_path: Path) -> None:
    origin = tmp_path / "origin"
    (origin / "src").mkdir(parents=True)
    _git(origin, "init", "-q")
    (origin / "src" / "kem.rs").write_text("unrelated\n")
    _git(origin, "add", "-A")
    _git(origin, "commit", "-q", "-m", "base")
    base = _git(origin, "rev-parse", "HEAD").strip()

    with pytest.raises(RuntimeError, match="apply"):
        starting_tree_patch(f"file://{origin}", base, [GOLD], SubprocessGitRunner())


def _instance(**fields: object) -> Instance:
    base: dict[str, object] = {
        "id": "lib-1234abcd",
        "repo_url": HttpUrl("https://github.com/o/r"),
        "languages": ["rust"],
        "base_commit": SHA_A,
        "gold_commit": SHA_B,
        "gold_patch_path": "gold.patch",
        "test_patch_path": "test.patch",
        "problem_statement": "Add ML-KEM.",
        "bucket": MigrationBucket.NATIVE,
        "fail_to_pass": ["t"],
    }
    return Instance.model_validate(base | fields)


def test_a_whole_migration_record_has_empty_variant_fields_and_no_starting_patch(
    tmp_path: Path,
) -> None:
    parent_dir = write_parent(tmp_path)
    record = instance_to_record(_instance(), parent_dir, agent_safe=False)

    assert (record["parent_id"], record["component"], record["component_role"]) == (
        None,
        None,
        None,
    )
    assert "starting_patch" not in record and "hole_patch" not in record
    assert record["gold_patch"] == GOLD


def _variant_record(tmp_path: Path, *, agent_safe: bool) -> dict:
    parent_dir = write_parent(tmp_path)

    variant_dir = derive_variant(tmp_path, parent_dir.name, "keygen")
    variant = load_instance_for_discovery(variant_dir)
    return instance_to_record(
        variant, variant_dir, agent_safe=agent_safe, starting_patch="NET-STARTING-PATCH"
    )


def test_an_agent_safe_variant_record_has_the_starting_patch_and_no_answer(
    tmp_path: Path,
) -> None:
    record = _variant_record(tmp_path, agent_safe=True)

    assert record["parent_id"] == "lib-1234abcd"
    assert record["component"] == "keygen"
    assert record["component_role"] == ComponentRole.KEYGEN.value
    assert record["starting_patch"] == "NET-STARTING-PATCH"
    leaked = {"gold_patch", "hole_patch", "test_patch", "fail_to_pass", "environment"}
    assert not leaked & record.keys()
    # Neither the parent's gold patch (it holds the real keygen) nor the hole may appear.
    serialized = str(record)
    assert "fn keygen() { real() }" not in serialized
    assert "todo!()" not in serialized


def test_the_oracle_variant_record_adds_the_hole_and_the_reversed_gold(tmp_path: Path) -> None:
    record = _variant_record(tmp_path, agent_safe=False)

    assert record["hole_patch"] == HOLE
    assert "fn keygen() { real() }" in record["gold_patch"]  # the reversed hole: the answer
    assert record["starting_patch"] == "NET-STARTING-PATCH"
    assert "test_patch" in record and "environment" in record


def test_a_variant_record_without_a_starting_patch_is_refused(tmp_path: Path) -> None:

    parent_dir = write_parent(tmp_path)
    variant_dir = derive_variant(tmp_path, parent_dir.name, "keygen")
    variant = load_instance_for_discovery(variant_dir)
    with pytest.raises(ValueError, match="needs a starting_patch"):
        instance_to_record(variant, variant_dir, agent_safe=True)


def test_variant_starting_patch_feeds_the_parents_gold_then_the_hole(tmp_path: Path) -> None:

    parent_dir = write_parent(tmp_path)
    variant_dir = derive_variant(tmp_path, parent_dir.name, "keygen")
    variant = load_instance_for_discovery(variant_dir)
    git = _RecordingGit()

    assert variant_starting_patch(variant, variant_dir, git, None) == "NET-DIFF"
    assert git.applied == [GOLD, HOLE]
    assert git.calls[1][0][-2:] == ["https://github.com/o/r", SHA_A]
