"""Unit tests for scoring a submitted patch, against a fake DockerClient."""

from __future__ import annotations

from typing import cast

import subprocess
from pathlib import Path

import pytest
from pydantic import HttpUrl

from pqcbench.docker.client import ExecResult
from pqcbench.docker import runner
from pqcbench.docker.runner import HarnessStepError
from pqcbench.schema import Environment, Instance, MigrationBucket
from pqcbench.scorer.patch_scorer import _out_of_scope_paths, score_patch
from tests.docker_fakes import FakeDockerClient

_SHA_A = "a" * 40
_SHA_B = "b" * 40
_COLLECT_CMD = (
    "sh",
    "-c",
    "find . \\( -path '*surefire-reports*/TEST-*.xml' -o -path '*failsafe-reports*/TEST-*.xml' "
    "-o -name 'pqcbench-junit-report.xml' \\) -exec cat {} \\;",
)

_ALL_PASS_XML = """<?xml version="1.0"?>
<testsuite>
  <testcase classname="org.example.FooTest" name="testBar"/>
  <testcase classname="org.example.FooTest" name="testBaz"/>
</testsuite>
"""

_ONE_FAIL_XML = """<?xml version="1.0"?>
<testsuite>
  <testcase classname="org.example.FooTest" name="testBar"/>
  <testcase classname="org.example.FooTest" name="testBaz">
    <failure message="boom"/>
  </testcase>
</testsuite>
"""


def _diff(path: str) -> str:
    """A minimal, structurally-valid single-file unified diff touching `path`."""
    return (
        f"diff --git a/{path} b/{path}\n"
        "index 1111111..2222222 100644\n"
        f"--- a/{path}\n"
        f"+++ b/{path}\n"
        "@@ -1 +1,2 @@\n"
        " line\n"
        "+added\n"
    )


def _env() -> Environment:
    return Environment(
        id="java17-maven",
        description="Java 17 + Maven",
        base_image="maven:3.9-eclipse-temurin-17",
        build_command="mvn -q install",
        test_command="mvn -q test",
    )


def _instance(dependency_paths: tuple[str, ...] = ()) -> Instance:
    return Instance(
        id="some-id",
        repo_url=HttpUrl("https://github.com/o/r"),
        languages=["java"],
        base_commit=_SHA_A,
        gold_commit=_SHA_B,
        gold_patch_path="gold.patch",
        test_patch_path="test.patch",
        problem_statement="Add ML-KEM support.",
        bucket=MigrationBucket.ASSISTED,
        fail_to_pass=["org.example.FooTest#testBaz"],
        none_to_pass=["org.example.FooTest#testBaz"],
        pass_to_pass=["org.example.FooTest#testBar"],
        dependency_paths=dependency_paths,
    )


def test_score_patch_correct_when_all_wanted_tests_pass() -> None:
    client = FakeDockerClient()
    client.exec_responses[_COLLECT_CMD] = ExecResult(0, _ALL_PASS_XML)

    result = score_patch(
        _instance(),
        _env(),
        client,
        agent_patch_text=_diff("core/src/main/java/org/example/Foo.java"),
        test_patch_text="TEST",
    )

    assert result.correct is True
    assert "org.example.FooTest#testBaz" in result.test_results
    assert result.fail_to_pass_passed == 1
    assert result.fail_to_pass_total == 1
    assert result.none_to_pass_passed == 1
    assert result.none_to_pass_total == 1
    assert result.pass_to_pass_passed == 1
    assert "N2P 1/1" in result.explanation


def test_score_patch_incorrect_when_a_wanted_test_still_fails() -> None:
    client = FakeDockerClient()
    client.exec_responses[_COLLECT_CMD] = ExecResult(0, _ONE_FAIL_XML)

    result = score_patch(
        _instance(),
        _env(),
        client,
        agent_patch_text=_diff("core/src/main/java/org/example/Foo.java"),
        test_patch_text="TEST",
    )

    assert result.correct is False
    assert "testBaz" in result.explanation


def test_score_patch_incorrect_when_patch_does_not_apply() -> None:
    client = FakeDockerClient()
    client.exec_responses[("git", "apply", "__pqcbench_gold.patch")] = ExecResult(
        1, "error: patch does not apply"
    )

    result = score_patch(
        _instance(),
        _env(),
        client,
        agent_patch_text=_diff("core/src/main/java/org/example/Foo.java"),
        test_patch_text="TEST",
    )

    assert result.correct is False
    assert "apply gold_patch failed" in result.explanation
    assert "patch does not apply" in result.explanation


def test_score_patch_removes_scoring_image() -> None:
    client = FakeDockerClient()
    client.exec_responses[_COLLECT_CMD] = ExecResult(0, _ALL_PASS_XML)

    score_patch(
        _instance(),
        _env(),
        client,
        agent_patch_text=_diff("core/src/main/java/org/example/Foo.java"),
        test_patch_text="TEST",
    )

    assert not [tag for tag in client.existing_images if tag.startswith("pqcbench-score-")]
    assert [call for call in client.calls if call[0] == "remove_image"]


def test_score_patch_rejects_submission_touching_a_dependency_file() -> None:
    client = FakeDockerClient()
    agent_patch_text = _diff("Cargo.toml")

    result = score_patch(
        _instance(), _env(), client, agent_patch_text=agent_patch_text, test_patch_text="TEST"
    )

    assert result.correct is False
    assert result.rejection_reason == "dependency_file_modified"
    assert "Cargo.toml" in result.explanation
    # Rejected before any Docker work at all.
    assert client.calls == []


def test_score_patch_rejects_submission_touching_an_instance_dependency_path() -> None:
    # lib/hpke/CMakeLists.txt isn't in the global basename-matched set, but this instance
    # declares it as extra dependency plumbing (Instance.dependency_paths).
    client = FakeDockerClient()
    agent_patch_text = _diff("lib/hpke/CMakeLists.txt")

    result = score_patch(
        _instance(dependency_paths=("lib/hpke/CMakeLists.txt",)),
        _env(),
        client,
        agent_patch_text=agent_patch_text,
        test_patch_text="TEST",
    )

    assert result.correct is False
    assert result.rejection_reason == "dependency_file_modified"
    assert "lib/hpke/CMakeLists.txt" in result.explanation
    assert client.calls == []


def test_score_patch_sets_rejection_reason_when_patch_does_not_apply() -> None:
    client = FakeDockerClient()
    client.exec_responses[("git", "apply", "__pqcbench_gold.patch")] = ExecResult(
        1, "error: patch does not apply"
    )

    result = score_patch(
        _instance(),
        _env(),
        client,
        agent_patch_text=_diff("core/src/main/java/org/example/Foo.java"),
        test_patch_text="TEST",
    )

    assert result.rejection_reason == "patch_apply_failed"


def test_score_patch_sets_rejection_reason_when_test_patch_does_not_apply() -> None:
    client = FakeDockerClient()
    client.exec_responses[("git", "apply", "__pqcbench_test.patch")] = ExecResult(
        1, "error: patch failed"
    )

    result = score_patch(
        _instance(),
        _env(),
        client,
        agent_patch_text=_diff("core/src/main/java/org/example/Foo.java"),
        test_patch_text="TEST",
    )

    assert result.rejection_reason == "test_patch_apply_failed"


def test_score_patch_sets_rejection_reason_when_build_fails() -> None:
    client = FakeDockerClient()
    # The starting tree builds; the build with the submission applied doesn't.
    client.exec_responses[("sh", "-c", "mvn -q install")] = [
        ExecResult(0, ""),
        ExecResult(1, "COMPILATION ERROR"),
    ]

    result = score_patch(
        _instance(),
        _env(),
        client,
        agent_patch_text=_diff("core/src/main/java/org/example/Foo.java"),
        test_patch_text="TEST",
    )

    assert result.correct is False
    assert result.rejection_reason == "build_failed"
    assert "COMPILATION ERROR" in result.explanation


def test_score_patch_raises_on_harness_failure_instead_of_rejecting() -> None:
    # A clone failure says nothing about the submission — it must surface, not be
    # recorded as one more incorrect answer.
    client = FakeDockerClient()
    client.exec_responses[("git", "clone", "https://github.com/o/r", "repo")] = ExecResult(
        128, "fatal: could not read from remote"
    )

    with pytest.raises(HarnessStepError) as excinfo:
        score_patch(
            _instance(),
            _env(),
            client,
            agent_patch_text=_diff("core/src/main/java/org/example/Foo.java"),
            test_patch_text="TEST",
        )
    assert excinfo.value.step == "clone"


def test_score_patch_sets_rejection_reason_when_tests_fail() -> None:
    client = FakeDockerClient()
    client.exec_responses[_COLLECT_CMD] = ExecResult(0, _ONE_FAIL_XML)

    result = score_patch(
        _instance(),
        _env(),
        client,
        agent_patch_text=_diff("core/src/main/java/org/example/Foo.java"),
        test_patch_text="TEST",
    )

    assert result.rejection_reason == "tests_failed"


def test_score_patch_sets_rejection_reason_when_no_test_reports_produced() -> None:
    client = FakeDockerClient()
    client.exec_responses[_COLLECT_CMD] = ExecResult(0, "")

    result = score_patch(
        _instance(),
        _env(),
        client,
        agent_patch_text=_diff("core/src/main/java/org/example/Foo.java"),
        test_patch_text="TEST",
    )

    assert result.correct is False
    assert result.rejection_reason == "tests_not_run"
    assert "no test reports" in result.explanation


def test_score_patch_no_rejection_reason_on_normal_scored_outcome() -> None:
    client = FakeDockerClient()
    client.exec_responses[_COLLECT_CMD] = ExecResult(0, _ALL_PASS_XML)

    result = score_patch(
        _instance(),
        _env(),
        client,
        agent_patch_text=_diff("core/src/main/java/org/example/Foo.java"),
        test_patch_text="TEST",
    )

    assert result.rejection_reason is None


def test_score_patch_applies_dependency_patch_before_agent_patch() -> None:
    client = FakeDockerClient()
    client.exec_responses[_COLLECT_CMD] = ExecResult(0, _ALL_PASS_XML)

    score_patch(
        _instance(),
        _env(),
        client,
        agent_patch_text=_diff("core/src/main/java/org/example/Foo.java"),
        test_patch_text="TEST",
        dependency_patch_text="diff --git a/pom.xml b/pom.xml\n",
    )

    cmds = [cast(tuple[str, ...], call[1][1]) for call in client.calls if call[0] == "exec_run"]
    apply_cmds = [cmd for cmd in cmds if cmd[:2] == ("git", "apply")]
    assert apply_cmds[0] == ("git", "apply", "__pqcbench_dependency.patch")
    assert apply_cmds[1] == ("git", "apply", "__pqcbench_gold.patch")


@pytest.mark.parametrize("agent_patch_text", ["", "\n  \n"])
def test_score_patch_rejects_empty_submission(agent_patch_text: str) -> None:
    client = FakeDockerClient()

    result = score_patch(
        _instance(), _env(), client, agent_patch_text=agent_patch_text, test_patch_text="TEST"
    )

    assert result.correct is False
    assert result.rejection_reason == "empty_patch"
    assert result.explanation.startswith("submission is empty")
    assert result.fail_to_pass_passed == 0
    assert result.fail_to_pass_total == 1
    # Rejected before any Docker work at all, not run and mislabelled 'patch_apply_failed'.
    assert client.calls == []


@pytest.mark.parametrize(
    "report_path",
    ["pqcbench-junit-report.xml", "core/target/surefire-reports/TEST-org.example.FooTest.xml"],
)
def test_score_patch_rejects_submission_including_a_test_report(report_path: str) -> None:
    # A submission may change only code; a shipped report could stand in for the scoring
    # run's own results.
    client = FakeDockerClient()
    agent_patch_text = _diff("core/src/main/java/org/example/Foo.java") + _diff(report_path)

    result = score_patch(
        _instance(), _env(), client, agent_patch_text=agent_patch_text, test_patch_text="TEST"
    )

    assert result.correct is False
    assert result.rejection_reason == "test_report_modified"
    assert report_path in result.explanation
    assert client.calls == []


def test_score_patch_records_every_scoring_step_in_its_log() -> None:
    client = FakeDockerClient()
    client.exec_responses[_COLLECT_CMD] = ExecResult(0, _ALL_PASS_XML)
    client.exec_responses[("sh", "-c", "mvn -q install")] = ExecResult(0, "BUILD SUCCESS")

    result = score_patch(
        _instance(),
        _env(),
        client,
        agent_patch_text=_diff("core/src/main/java/org/example/Foo.java"),
        test_patch_text="TEST",
    )

    log = result.scoring_log
    # The starting tree is built and warmed up first; the submission comes after, offline.
    steps = ["build", "warm-up", "apply gold_patch", "apply test_patch", "build", "test run"]
    positions, start = [], 0
    for step in steps:
        start = log.index(f"[{step}", start) + 1
        positions.append(start)
    assert positions == sorted(positions)
    assert log.count("[warm-up") == 1
    assert "BUILD SUCCESS" in log


def test_the_submission_is_only_ever_in_a_container_without_network() -> None:
    client = FakeDockerClient()
    client.exec_responses[_COLLECT_CMD] = ExecResult(0, _ALL_PASS_XML)
    score_patch(
        _instance(),
        _env(),
        client,
        agent_patch_text=_diff("core/src/main/java/org/example/Foo.java"),
        test_patch_text="TEST",
    )
    offline = {
        str(args[4]): bool(args[1]) for name, args in client.calls if name == "run_container"
    }
    applied_in = {
        cid
        for cid, cmd in _exec_calls(client)
        if cmd[:2] == ("git", "apply")
        and cmd[2] in ("__pqcbench_gold.patch", "__pqcbench_test.patch")
    }
    warmed_in = {cid for cid, cmd in _exec_calls(client) if "mvn -q test" in " ".join(cmd)}
    assert applied_in and all(offline[cid] for cid in applied_in)
    assert not applied_in & {cid for cid in warmed_in if not offline[cid]}


def test_score_patch_keeps_the_log_of_a_step_rejection() -> None:
    client = FakeDockerClient()
    client.exec_responses[("sh", "-c", "mvn -q install")] = [
        ExecResult(0, ""),
        ExecResult(1, "COMPILATION ERROR"),
    ]

    result = score_patch(
        _instance(),
        _env(),
        client,
        agent_patch_text=_diff("core/src/main/java/org/example/Foo.java"),
        test_patch_text="TEST",
    )

    assert result.rejection_reason == "build_failed"
    assert "[build]" in result.scoring_log
    assert "COMPILATION ERROR" in result.scoring_log


def test_score_patch_pre_docker_rejection_has_no_log() -> None:
    result = score_patch(
        _instance(), _env(), FakeDockerClient(), agent_patch_text="", test_patch_text="TEST"
    )

    assert result.scoring_log == ""


def _new_file_diff(path: str) -> str:
    return (
        f"diff --git a/{path} b/{path}\nnew file mode 100644\nindex 0000000..1111111\n"
        f"--- /dev/null\n+++ b/{path}\n@@ -0,0 +1 @@\n+x\n"
    )


def _delete_diff(path: str) -> str:
    return (
        f"diff --git a/{path} b/{path}\ndeleted file mode 100644\nindex 1111111..0000000\n"
        f"--- a/{path}\n+++ /dev/null\n@@ -1 +0,0 @@\n-x\n"
    )


def _rename_diff(old: str, new: str) -> str:
    return (
        f"diff --git a/{old} b/{new}\nsimilarity index 100%\n"
        f"rename from {old}\nrename to {new}\n"
    )


_SCOPE = ("src/kem.rs",)


def test_out_of_scope_paths_allows_the_stub_files_and_any_new_file() -> None:
    patch = _diff("src/kem.rs") + _new_file_diff("src/helper.rs")
    assert not _out_of_scope_paths(patch, _SCOPE)


def test_out_of_scope_paths_flags_an_edit_a_deletion_and_a_rename_of_other_files() -> None:
    patch = (
        _diff("src/other.rs")
        + _delete_diff("src/gone.rs")
        + _rename_diff("src/old.rs", "src/new.rs")
        + _diff("src/kem.rs")
    )
    assert _out_of_scope_paths(patch, _SCOPE) == ["src/other.rs", "src/gone.rs", "src/old.rs"]


def test_out_of_scope_paths_allows_renaming_a_stub_file() -> None:
    assert not _out_of_scope_paths(_rename_diff("src/kem.rs", "src/kem2.rs"), _SCOPE)


def test_score_patch_rejects_a_variant_submission_that_edits_other_existing_files() -> None:
    client = FakeDockerClient()

    result = score_patch(
        _instance(),
        _env(),
        client,
        agent_patch_text=_diff("src/kem.rs") + _diff("src/other.rs"),
        test_patch_text="TEST",
        scope_paths=_SCOPE,
    )

    assert result.correct is False
    assert result.rejection_reason == "out_of_scope_modified"
    assert "src/other.rs" in result.explanation and "src/kem.rs" not in result.explanation
    assert "new files are fine" in result.explanation
    assert result.fail_to_pass_passed == 0 and result.fail_to_pass_total == 1
    assert not client.calls  # rejected before any Docker work


def test_score_patch_scopes_nothing_when_no_scope_paths_are_given() -> None:
    client = FakeDockerClient()
    client.exec_responses[_COLLECT_CMD] = ExecResult(0, _ALL_PASS_XML)

    result = score_patch(
        _instance(),
        _env(),
        client,
        agent_patch_text=_diff("anywhere/at/all.java"),
        test_patch_text="TEST",
    )

    assert result.rejection_reason is None


def test_score_patch_accepts_a_variant_submission_inside_its_scope() -> None:
    client = FakeDockerClient()
    client.exec_responses[_COLLECT_CMD] = ExecResult(0, _ALL_PASS_XML)

    result = score_patch(
        _instance(),
        _env(),
        client,
        agent_patch_text=_diff("src/kem.rs") + _new_file_diff("src/helper.rs"),
        test_patch_text="TEST",
        scope_paths=_SCOPE,
    )

    assert result.correct is True


def test_the_other_rejections_still_come_before_the_scope_check() -> None:
    result = score_patch(
        _instance(),
        _env(),
        FakeDockerClient(),
        agent_patch_text=_diff("src/other.rs") + _diff("Cargo.toml"),
        test_patch_text="TEST",
        scope_paths=_SCOPE,
    )
    assert result.rejection_reason == "dependency_file_modified"


def test_score_patch_rejects_a_test_run_that_reaches_the_time_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A submission that hangs is wrong, not a harness error that re-runs the agent."""
    clock = iter(range(0, 10**9, 10_000))
    monkeypatch.setattr(runner.time, "monotonic", lambda: next(clock))
    client = FakeDockerClient()
    client.exec_responses[("sh", "-c", "mvn -q test")] = ExecResult(124, "")
    client.exec_responses[_COLLECT_CMD] = ExecResult(0, _ALL_PASS_XML)

    result = score_patch(
        _instance(),
        _env(),
        client,
        agent_patch_text=_diff("core/src/main/java/org/example/Foo.java"),
        test_patch_text="TEST",
    )

    assert result.correct is False
    assert result.rejection_reason == "tests_timed_out"
    assert result.fail_to_pass_passed == 0
    assert "[test run (network disabled)]" in result.scoring_log
    assert not [tag for tag in client.existing_images if tag.startswith("pqcbench-score-")]


def test_score_patch_gives_every_attempt_its_own_image() -> None:
    """Two models scored on one instance at once must not share (and retag) one image."""
    client = FakeDockerClient()
    client.exec_responses[_COLLECT_CMD] = ExecResult(0, _ALL_PASS_XML)
    for _ in range(2):
        score_patch(
            _instance(),
            _env(),
            client,
            agent_patch_text=_diff("core/src/main/java/org/example/Foo.java"),
            test_patch_text="TEST",
        )

    committed = [call[1][1] for call in client.calls if call[0] == "commit"]
    scoring = [
        tag
        for tag in committed
        if str(tag).startswith("pqcbench-score-some-id:") and not str(tag).endswith("-starting")
    ]
    assert len(scoring) == 2 and scoring[0] != scoring[1]


def _scored_patch_text(client: FakeDockerClient) -> str:
    """The submission text the scorer put into the container (applied as the gold patch)."""
    return next(
        str(args[3])
        for name, args in client.calls
        if name == "put_text_file" and args[2] == "__pqcbench_gold.patch"
    )


def test_a_submission_of_only_test_file_changes_is_empty_once_they_are_discarded() -> None:
    client = FakeDockerClient()
    result = score_patch(
        _instance(),
        _env(),
        client,
        agent_patch_text=_diff("core/src/test/java/org/example/FooTest.java"),
        test_patch_text="TEST",
    )
    assert result.rejection_reason == "empty_patch"
    assert [(c.path, c.change) for c in result.stripped_test_changes] == [
        ("core/src/test/java/org/example/FooTest.java", "modified")
    ]
    assert "discarded before scoring" in result.explanation
    assert result.fail_to_pass_total == 1 and result.fail_to_pass_passed == 0
    assert client.calls == []  # nothing left to score, so no Docker work


def test_test_file_changes_are_discarded_and_the_rest_is_scored() -> None:
    client = FakeDockerClient()
    code = _diff("core/src/main/java/org/example/Foo.java")
    added = _diff("core/src/test/java/org/example/NewTest.java").replace(
        "index 1111111..2222222 100644\n", "new file mode 100644\nindex 0000000..2222222\n"
    )
    deleted = (
        "diff --git a/tests/test_old.py b/tests/test_old.py\n"
        "deleted file mode 100644\n"
        "--- a/tests/test_old.py\n+++ /dev/null\n@@ -1 +0,0 @@\n-line\n"
    )
    result = score_patch(
        _instance(),
        _env(),
        client,
        agent_patch_text=added + code + deleted,
        test_patch_text="TEST",
    )
    assert _scored_patch_text(client) == code
    assert [(c.path, c.change) for c in result.stripped_test_changes] == [
        ("core/src/test/java/org/example/NewTest.java", "added"),
        ("tests/test_old.py", "deleted"),
    ]
    assert result.rejection_reason != "test_file_modified"


def test_a_test_file_renamed_to_a_code_path_is_discarded() -> None:
    """Renaming a test away deletes it from the suite, so the check reads both sides."""
    from pqcbench.scorer.patch_scorer import strip_test_changes

    rename = (
        "diff --git a/tests/test_kem.py b/src/kem_helpers.py\n"
        "similarity index 100%\nrename from tests/test_kem.py\nrename to src/kem_helpers.py\n"
    )
    code = _diff("src/kem.py")
    kept, stripped = strip_test_changes(rename + code)
    assert kept == code
    assert [c.model_dump() for c in stripped] == [
        {"path": "src/kem_helpers.py", "change": "renamed", "old_path": "tests/test_kem.py"}
    ]
    assert strip_test_changes(code) == (code, [])


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True
    ).stdout


def test_stripped_submission_leaves_every_test_file_as_at_base_with_real_git(
    tmp_path: Path,
) -> None:
    """Against a real `git apply`: a submission that edits code and adds, edits, deletes
    and renames away test files keeps only the code change, every original test file is
    byte-identical to the base commit, and a held-out test patch written against the
    originals still applies on top."""
    from pqcbench.scorer.patch_scorer import strip_test_changes

    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "tests").mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "t@example.invalid")
    _git(repo, "config", "user.name", "t")
    originals = {
        "tests/test_edit.py": "def test_a():\n    assert True\n",
        "tests/test_delete.py": "def test_b():\n    assert 1 == 1\n",
        "tests/test_rename.py": "def test_c():\n    assert 2 == 2\n",
    }
    (repo / "src/kem.py").write_text("def kem():\n    return 1\n")
    for path, text in originals.items():
        (repo / path).write_text(text)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "base")

    (repo / "src/kem.py").write_text("def kem():\n    return 2\n")
    (repo / "tests/test_new.py").write_text("def test_new():\n    assert True\n")
    (repo / "tests/test_edit.py").write_text("def test_a():\n    pass\n")
    _git(repo, "rm", "-q", "tests/test_delete.py")
    _git(repo, "mv", "tests/test_rename.py", "src/helpers.py")
    _git(repo, "add", "-A")
    submission = _git(repo, "diff", "--cached", "-M", "--binary")
    _git(repo, "reset", "-q", "--hard", "HEAD")

    (repo / "tests/test_edit.py").write_text(
        originals["tests/test_edit.py"] + "\ndef test_held_out():\n    pass\n"
    )
    held_out = _git(repo, "diff")
    _git(repo, "checkout", "-q", "--", ".")

    kept, stripped = strip_test_changes(submission)
    # git may report the delete and the add as one rename; either way every test path is named
    named = {c.path for c in stripped} | {c.old_path for c in stripped if c.old_path}
    assert {*originals, "tests/test_new.py"} <= named
    assert {c.change for c in stripped} >= {"modified", "renamed"}
    (tmp_path / "kept.patch").write_text(kept)
    (tmp_path / "held_out.patch").write_text(held_out)
    _git(repo, "apply", str(tmp_path / "kept.patch"))
    assert _git(repo, "status", "--porcelain") == " M src/kem.py\n"
    for path, text in originals.items():
        assert (repo / path).read_text() == text
    assert not (repo / "tests/test_new.py").exists() and not (repo / "src/helpers.py").exists()
    _git(repo, "apply", str(tmp_path / "held_out.patch"))


_ONLY_P2P_XML = """<?xml version="1.0"?>
<testsuite>
  <testcase classname="org.example.FooTest" name="testBar"/>
</testsuite>
"""


def test_tests_that_never_reported_are_missing_not_failed() -> None:
    """A package that didn't build reports nothing: that's not a failed assertion."""
    client = FakeDockerClient()
    client.exec_responses[_COLLECT_CMD] = ExecResult(0, _ONLY_P2P_XML)
    result = score_patch(
        _instance(),
        _env(),
        client,
        agent_patch_text=_diff("core/src/main/java/org/example/Foo.java"),
        test_patch_text="TEST",
    )
    assert result.rejection_reason == "tests_missing"
    assert (result.fail_to_pass_failed, result.fail_to_pass_absent) == (0, 1)
    assert (result.pass_to_pass_failed, result.pass_to_pass_absent) == (0, 0)
    assert "not reported: org.example.FooTest#testBaz" in result.explanation


def test_a_reported_failure_makes_it_tests_failed_and_is_counted_apart() -> None:
    client = FakeDockerClient()
    client.exec_responses[_COLLECT_CMD] = ExecResult(0, _ONE_FAIL_XML)
    result = score_patch(
        _instance(),
        _env(),
        client,
        agent_patch_text=_diff("core/src/main/java/org/example/Foo.java"),
        test_patch_text="TEST",
    )
    assert result.rejection_reason == "tests_failed"
    assert (result.fail_to_pass_failed, result.fail_to_pass_absent) == (1, 0)


def test_rejected_before_any_test_run_has_no_outcome_counts() -> None:
    result = score_patch(
        _instance(), _env(), FakeDockerClient(), agent_patch_text="", test_patch_text="T"
    )
    assert result.rejection_reason == "empty_patch"
    assert result.fail_to_pass_failed is None and result.fail_to_pass_absent is None


def test_the_starting_code_control_scores_no_submission_through_the_same_path() -> None:
    client = FakeDockerClient()
    client.exec_responses[_COLLECT_CMD] = ExecResult(0, _ONE_FAIL_XML)
    result = score_patch(
        _instance(),
        _env(),
        client,
        agent_patch_text="",
        test_patch_text="TEST",
        starting_code_control=True,
    )
    assert result.rejection_reason == "tests_failed"
    applied = [cmd[2] for _, cmd in _exec_calls(client) if cmd[:2] == ("git", "apply")]
    assert applied == ["__pqcbench_test.patch"]
    with pytest.raises(ValueError):
        score_patch(
            _instance(),
            _env(),
            client,
            agent_patch_text=_diff("core/src/main/java/org/example/Foo.java"),
            test_patch_text="TEST",
            starting_code_control=True,
        )


def _exec_calls(client: FakeDockerClient) -> list[tuple[str, tuple[str, ...]]]:
    """(container id, command) of every exec the fake received."""
    return [
        (str(args[0]), tuple(str(part) for part in cast(tuple[object, ...], args[1])))
        for name, args in client.calls
        if name == "exec_run"
    ]


def test_a_rebuild_command_replaces_the_offline_build_and_runs_once_with_network() -> None:
    client = FakeDockerClient()
    client.exec_responses[_COLLECT_CMD] = ExecResult(0, _ALL_PASS_XML)
    env = _env().model_copy(update={"rebuild_command": "mvn -q -o compile"})
    score_patch(
        _instance(),
        env,
        client,
        agent_patch_text=_diff("core/src/main/java/org/example/Foo.java"),
        test_patch_text="TEST",
    )
    offline = {
        str(args[4]): bool(args[1]) for name, args in client.calls if name == "run_container"
    }
    builds = [
        (offline[cid], " ".join(cmd))
        for cid, cmd in _exec_calls(client)
        if "mvn -q install" in " ".join(cmd) or "mvn -q -o compile" in " ".join(cmd)
    ]
    assert [(off, "rebuild" if "-o compile" in cmd else "build") for off, cmd in builds] == [
        (False, "build"),
        (False, "rebuild"),
        (True, "rebuild"),
    ]


def test_harness_scratch_output_in_a_submission_is_dropped_before_applying() -> None:
    from pqcbench.scorer.patch_scorer import strip_harness_scratch

    scratch = _diff("tmp/pqcbench-reports/any_test/out.json")
    code = _diff("core/src/main/java/org/example/Foo.java")
    kept, dropped = strip_harness_scratch(scratch + code)
    assert kept == code and dropped == ["tmp/pqcbench-reports/any_test/out.json"]

    client = FakeDockerClient()
    client.exec_responses[_COLLECT_CMD] = ExecResult(0, _ALL_PASS_XML)
    result = score_patch(
        _instance(), _env(), client, agent_patch_text=scratch + code, test_patch_text="TEST"
    )
    assert result.correct
    assert "pqcbench-reports" not in _scored_patch_text(client)
