"""Unit tests for empirical fail_to_pass/pass_to_pass discovery, against a fake DockerClient
returning canned Surefire XML at the two checkpoints."""

from __future__ import annotations

import inspect
from typing import Any

import pytest

from pydantic import HttpUrl

from pqcbench.authoring.discover import (
    VariantDiscoveryError,
    compute_discovery_fingerprint,
    diff_checkpoints,
    discover_tests,
    discover_variant_tests,
    stable_results,
)
from pqcbench.docker.client import ExecResult
from pqcbench.docker.runner import HarnessStepError
from pqcbench.schema import Environment, Instance, MigrationBucket
from tests.docker_fakes import without_timeout


def _repositories(tags: list[str]) -> list[str]:
    """Image tags without their per-call random tag (`runner.unique_image_tag`)."""
    return [tag.rpartition(":")[0] for tag in tags]


_SHA_A = "a" * 40
_SHA_B = "b" * 40
_COLLECT_CMD = (
    "sh",
    "-c",
    "find . \\( -path '*surefire-reports*/TEST-*.xml' -o -path '*failsafe-reports*/TEST-*.xml' "
    "-o -name 'pqcbench-junit-report.xml' \\) -exec cat {} \\;",
)

# base: testBar passes, testBaz fails, testQux doesn't exist yet (added by the gold patch).
_BASE_XML = """<?xml version="1.0"?>
<testsuite>
  <testcase classname="org.example.FooTest" name="testBar"/>
  <testcase classname="org.example.FooTest" name="testBaz">
    <failure message="boom"/>
  </testcase>
</testsuite>
"""

# gold: everything passes, including the newly-added testQux.
_GOLD_XML = """<?xml version="1.0"?>
<testsuite>
  <testcase classname="org.example.FooTest" name="testBar"/>
  <testcase classname="org.example.FooTest" name="testBaz"/>
  <testcase classname="org.example.FooTest" name="testQux"/>
</testsuite>
"""


class _SequencedDockerClient:
    """Structurally a `DockerClient`. The report-collection command returns each of
    `xml_sequence` in order across successive calls (one per checkpoint); every other exec
    call succeeds trivially."""

    def __init__(self, xml_sequence: list[str]):
        self._xml_iter = iter(xml_sequence)
        self.removed_images: list[str] = []
        self.written: list[tuple[str, str]] = []

    def image_exists(self, tag: str) -> bool:
        del tag
        return False

    def build_image(self, dockerfile: str, tag: str) -> None:
        del dockerfile, tag

    def run_container(
        self,
        image: str,
        *,
        network_disabled: bool = False,
        privileged: bool = False,
        volumes: dict[str, str] | None = None,
    ) -> str:
        del image, network_disabled, privileged, volumes
        return "container-1"

    def volume_exists(self, name: str) -> bool:
        del name
        return False

    def create_volume(self, name: str) -> None:
        del name

    def tag_image(self, source_tag: str, target_tag: str) -> None:
        del source_tag, target_tag

    def push_image(self, tag: str) -> None:
        del tag

    def pull_image(self, tag: str) -> None:
        del tag

    def remote_image_exists(self, tag: str) -> bool:
        del tag
        return False

    def put_text_file(self, container_id: str, dest_dir: str, filename: str, content: str) -> None:
        del container_id, dest_dir
        self.written.append((filename, content))

    def exec_run(self, container_id: str, cmd: list[str], workdir: str | None = None) -> ExecResult:
        del container_id, workdir
        if tuple(cmd) == _COLLECT_CMD:
            return ExecResult(0, next(self._xml_iter))
        return ExecResult(0, "")

    def commit(self, container_id: str, tag: str) -> None:
        del container_id, tag

    def remove_container(self, container_id: str) -> None:
        del container_id

    def remove_image(self, tag: str) -> None:
        self.removed_images.append(tag)


def _env() -> Environment:
    return Environment(
        id="java17-maven",
        description="Java 17 + Maven",
        base_image="maven:3.9-eclipse-temurin-17",
        build_command="mvn -q install",
        test_command="mvn -q test",
    )


def _instance() -> Instance:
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
        fail_to_pass=["x"],
    )


def test_discover_tests_diffs_checkpoints() -> None:
    client = _SequencedDockerClient([_BASE_XML, _GOLD_XML, _GOLD_XML, _GOLD_XML])

    result = discover_tests(
        _instance(),
        _env(),
        client,
        raw_diff_text="RAW",
        gold_patch_text=_GOLD,
        test_patch_text="TEST",
    )

    assert result.fail_to_pass == (
        "org.example.FooTest#testBaz",
        "org.example.FooTest#testQux",
    )
    assert result.none_to_pass == ("org.example.FooTest#testQux",)
    assert result.pass_to_pass == ("org.example.FooTest#testBar",)


def test_discover_tests_result_carries_the_matching_fingerprint() -> None:
    client = _SequencedDockerClient([_BASE_XML, _GOLD_XML, _GOLD_XML, _GOLD_XML])

    result = discover_tests(
        _instance(),
        _env(),
        client,
        raw_diff_text="RAW",
        gold_patch_text=_GOLD,
        test_patch_text="TEST",
    )

    assert result.discovery_fingerprint == compute_discovery_fingerprint(
        "RAW", _GOLD, "TEST", _env()
    )


_GOLD = """\
diff --git a/src/Foo.java b/src/Foo.java
--- a/src/Foo.java
+++ b/src/Foo.java
@@ -1 +1 @@
-old
+new
"""

_GOLD_WITH_MANIFEST = """\
diff --git a/src/Foo.java b/src/Foo.java
--- a/src/Foo.java
+++ b/src/Foo.java
@@ -1 +1 @@
-old
+new
diff --git a/pom.xml b/pom.xml
--- a/pom.xml
+++ b/pom.xml
@@ -1 +1 @@
-<version>1</version>
+<version>2</version>
"""


def test_discover_tests_applies_the_dependency_patch_at_the_base_checkpoint() -> None:
    # A migration that adds a dependency can't build at base without it; the agent's sandbox
    # and the scorer pre-apply it, so the base measurement has to as well.
    client = _SequencedDockerClient([_BASE_XML, _GOLD_XML, _GOLD_XML, _GOLD_XML])

    discover_tests(
        _instance(),
        _env(),
        client,
        raw_diff_text="RAW",
        gold_patch_text=_GOLD_WITH_MANIFEST,
        test_patch_text="TEST",
    )

    base_files = dict(client.written[:2])
    assert "<version>2</version>" in base_files["__pqcbench_dependency.patch"]
    assert "src/Foo.java" not in base_files["__pqcbench_dependency.patch"]
    assert base_files["__pqcbench_test.patch"] == "TEST"
    assert "__pqcbench_gold.patch" not in base_files


def test_discover_tests_applies_no_dependency_patch_when_gold_has_no_manifest() -> None:
    client = _SequencedDockerClient([_BASE_XML, _GOLD_XML, _GOLD_XML, _GOLD_XML])

    discover_tests(
        _instance(),
        _env(),
        client,
        raw_diff_text="RAW",
        gold_patch_text=_GOLD,
        test_patch_text="TEST",
    )

    assert "__pqcbench_dependency.patch" not in dict(client.written)


def test_compute_discovery_fingerprint_is_unchanged_without_a_dependency_patch() -> None:
    # An instance without a dependency patch keeps the fingerprint it already has.
    assert compute_discovery_fingerprint(
        "RAW", _GOLD, "TEST", _env()
    ) == compute_discovery_fingerprint("RAW", _GOLD, "TEST", _env(), "")


def test_compute_discovery_fingerprint_changes_with_the_dependency_patch() -> None:
    assert compute_discovery_fingerprint(
        "RAW", _GOLD, "TEST", _env()
    ) != compute_discovery_fingerprint("RAW", _GOLD, "TEST", _env(), "diff --git a/pom.xml")


def test_discover_tests_fingerprint_covers_the_dependency_patch() -> None:
    client = _SequencedDockerClient([_BASE_XML, _GOLD_XML, _GOLD_XML, _GOLD_XML])

    result = discover_tests(
        _instance(),
        _env(),
        client,
        raw_diff_text="RAW",
        gold_patch_text=_GOLD_WITH_MANIFEST,
        test_patch_text="TEST",
    )

    manifest_block = _GOLD_WITH_MANIFEST[_GOLD_WITH_MANIFEST.index("diff --git a/pom.xml") :]
    assert result.discovery_fingerprint == compute_discovery_fingerprint(
        "RAW", _GOLD_WITH_MANIFEST, "TEST", _env(), manifest_block
    )


def test_compute_discovery_fingerprint_is_deterministic() -> None:
    assert compute_discovery_fingerprint(
        "RAW", _GOLD, "TEST", _env()
    ) == compute_discovery_fingerprint("RAW", _GOLD, "TEST", _env())


def test_compute_discovery_fingerprint_changes_with_raw_diff() -> None:
    assert compute_discovery_fingerprint(
        "RAW", _GOLD, "TEST", _env()
    ) != compute_discovery_fingerprint("RAW2", _GOLD, "TEST", _env())


def test_compute_discovery_fingerprint_changes_with_gold_patch() -> None:
    assert compute_discovery_fingerprint(
        "RAW", _GOLD, "TEST", _env()
    ) != compute_discovery_fingerprint("RAW", "GOLD2", "TEST", _env())


def test_compute_discovery_fingerprint_changes_with_test_patch() -> None:
    assert compute_discovery_fingerprint(
        "RAW", _GOLD, "TEST", _env()
    ) != compute_discovery_fingerprint("RAW", _GOLD, "TEST2", _env())


def test_compute_discovery_fingerprint_changes_with_env_spec() -> None:
    other_env = _env().model_copy(update={"build_command": "mvn -q -DskipTests install"})
    assert compute_discovery_fingerprint(
        "RAW", _GOLD, "TEST", _env()
    ) != compute_discovery_fingerprint("RAW", _GOLD, "TEST", other_env)


def test_compute_discovery_fingerprint_ignores_non_functional_env_fields() -> None:
    # id/description/tags are purely organizational/human-readable — a docs pass rewording
    # a description must not spuriously flag an instance as stale (see schema.py's
    # FUNCTIONAL_ENVIRONMENT_FIELDS docstring for the real incident this guards against).
    reworded_env = _env().model_copy(
        update={
            "id": "totally-different-id",
            "description": "a completely different, much longer description of this env",
            "tags": ["some", "new", "tags"],
        }
    )
    assert compute_discovery_fingerprint(
        "RAW", _GOLD, "TEST", _env()
    ) == compute_discovery_fingerprint("RAW", _GOLD, "TEST", reworded_env)


def test_compute_discovery_fingerprint_takes_no_contract_patch_argument() -> None:
    # contract.patch never contributes to fail_to_pass/none_to_pass/pass_to_pass (see
    # CONTRACT_PATCH_GUIDE.md), so it's not part of this fingerprint at all — a changed
    # contract.patch must never flag an instance's discovery result as stale.
    assert "contract_patch_text" not in inspect.signature(compute_discovery_fingerprint).parameters


def test_discover_tests_removes_temporary_images() -> None:
    client = _SequencedDockerClient([_BASE_XML, _GOLD_XML, _GOLD_XML, _GOLD_XML])

    discover_tests(
        _instance(),
        _env(),
        client,
        raw_diff_text="RAW",
        gold_patch_text=_GOLD,
        test_patch_text="TEST",
    )

    assert _repositories(client.removed_images) == [
        "pqcbench-discover-some-id-base",
        "pqcbench-discover-some-id-gold",
    ]


def test_discover_tests_no_regressions_or_new_failures() -> None:
    same_xml = _GOLD_XML
    client = _SequencedDockerClient([same_xml] * 4)

    result = discover_tests(
        _instance(),
        _env(),
        client,
        raw_diff_text="RAW",
        gold_patch_text=_GOLD,
        test_patch_text="TEST",
    )

    assert result.fail_to_pass == ()
    assert set(result.pass_to_pass) == {
        "org.example.FooTest#testBar",
        "org.example.FooTest#testBaz",
        "org.example.FooTest#testQux",
    }


class _BaseBuildFailsDockerClient(_SequencedDockerClient):
    """Like `_SequencedDockerClient`, but the *first* build command (the base checkpoint's)
    fails to compile — as happens when test_patch references symbols only gold_patch
    introduces. The second (gold checkpoint's) build succeeds normally."""

    def __init__(self, xml_sequence: list[str]):
        super().__init__(xml_sequence)
        self._build_calls = 0

    def exec_run(self, container_id: str, cmd: list[str], workdir: str | None = None) -> ExecResult:
        if without_timeout(cmd) == ("sh", "-c", "mvn -q install"):
            self._build_calls += 1
            if self._build_calls == 1:
                return ExecResult(1, "cannot find symbol: ML_DSA_44")
        return super().exec_run(container_id, cmd, workdir=workdir)


def test_discover_tests_tolerates_base_checkpoint_build_failure() -> None:
    # No base XML: the base checkpoint never gets far enough to produce one. The gold
    # checkpoint still runs twice.
    client = _BaseBuildFailsDockerClient([_GOLD_XML, _GOLD_XML, _GOLD_XML])

    result = discover_tests(
        _instance(),
        _env(),
        client,
        raw_diff_text="RAW",
        gold_patch_text=_GOLD,
        test_patch_text="TEST",
    )

    # Every gold-passing test is none_to_pass, since none of them ran at all at base.
    assert set(result.none_to_pass) == {
        "org.example.FooTest#testBar",
        "org.example.FooTest#testBaz",
        "org.example.FooTest#testQux",
    }
    assert result.fail_to_pass == result.none_to_pass
    assert result.pass_to_pass == ()


# gold, second run: testBaz flaked, and testQux's random suffix changed (a new name).
_GOLD_RERUN_XML = """<?xml version="1.0"?>
<testsuite>
  <testcase classname="org.example.FooTest" name="testBar"/>
  <testcase classname="org.example.FooTest" name="testBaz">
    <failure message="flaky"/>
  </testcase>
  <testcase classname="org.example.FooTest" name="testQux2"/>
</testsuite>
"""


def test_discover_tests_drops_unstable_gold_results() -> None:
    client = _SequencedDockerClient([_BASE_XML, _GOLD_XML, _GOLD_RERUN_XML, _GOLD_XML])

    result = discover_tests(
        _instance(),
        _env(),
        client,
        raw_diff_text="raw",
        gold_patch_text=_GOLD,
        test_patch_text="test",
    )

    assert result.pass_to_pass == ("org.example.FooTest#testBar",)
    assert not result.fail_to_pass
    assert not result.none_to_pass


def test_discover_tests_drops_a_test_that_flakes_only_in_the_last_gold_run() -> None:
    """Two runs agreeing is not enough: jsch's sntrup761 test failed once in five gold runs."""
    client = _SequencedDockerClient([_BASE_XML, _GOLD_XML, _GOLD_XML, _GOLD_RERUN_XML])

    result = discover_tests(
        _instance(),
        _env(),
        client,
        raw_diff_text="raw",
        gold_patch_text=_GOLD,
        test_patch_text="test",
    )

    assert result.pass_to_pass == ("org.example.FooTest#testBar",)


def test_stable_results_keeps_only_tests_agreeing_in_every_run() -> None:
    runs = [{"a": True, "b": True}, {"a": True, "b": True}, {"a": True, "b": False}]
    assert stable_results(*runs) == {"a": True}


def test_stable_results_keeps_only_agreeing_tests() -> None:
    first = {"a": True, "b": False, "c": True, "d": True}
    second = {"a": True, "b": False, "c": False, "e": True}
    assert stable_results(first, second) == {"a": True, "b": False}


def test_diff_checkpoints_sorts_and_splits_the_three_lists() -> None:
    first = {"b": True, "c": False, "a": True}
    gold = {"d": True, "c": True, "b": True, "a": False}

    fail_to_pass, none_to_pass, pass_to_pass = diff_checkpoints(first, gold)

    assert fail_to_pass == ("c", "d")
    assert none_to_pass == ("d",)
    assert pass_to_pass == ("b",)


# --- component variants -------------------------------------------------------------------

# With the component stubbed: testBar still passes, testBaz and testQux fail (they use it).
_STUBBED_XML = """<?xml version="1.0"?>
<testsuite>
  <testcase classname="org.example.FooTest" name="testBar"/>
  <testcase classname="org.example.FooTest" name="testBaz">
    <failure message="unimplemented"/>
  </testcase>
  <testcase classname="org.example.FooTest" name="testQux">
    <failure message="unimplemented"/>
  </testcase>
</testsuite>
"""

# A stub that aborts the test process: testBaz fails, and testQux (after it) never reports.
_STUBBED_ABORTED_XML = """<?xml version="1.0"?>
<testsuite>
  <testcase classname="org.example.FooTest" name="testBar"/>
  <testcase classname="org.example.FooTest" name="testBaz">
    <failure message="panic: unimplemented"/>
  </testcase>
</testsuite>
"""

_PARENT_GOLD = "PARENT-GOLD"
_HOLE = "HOLE"


def _variant() -> Instance:
    return Instance.model_validate(
        _instance().model_dump()
        | {
            "id": "some-id-x-keygen",
            "parent_id": "some-id",
            "component": "keygen",
            "hole_patch_path": "../some-id/holes/keygen.patch",
        }
    )


def test_discover_variant_tests_measures_what_the_stubbed_component_breaks() -> None:
    client = _SequencedDockerClient([_STUBBED_XML, _GOLD_XML, _GOLD_XML, _GOLD_XML])

    result = discover_variant_tests(
        _variant(),
        _env(),
        client,
        raw_diff_text="RAW",
        gold_patch_text="REVERSED-HOLE",
        parent_gold_patch_text=_PARENT_GOLD,
        hole_patch_text=_HOLE,
        test_patch_text="TEST",
    )

    assert result.fail_to_pass == ("org.example.FooTest#testBaz", "org.example.FooTest#testQux")
    assert result.none_to_pass == ()
    assert result.pass_to_pass == ("org.example.FooTest#testBar",)


def test_discover_variant_tests_keeps_tests_with_no_result_graded_as_none_to_pass() -> None:
    # A stub aborted the test process: testBaz fails, testQux (after it) never reports.
    client = _SequencedDockerClient([_STUBBED_ABORTED_XML, _GOLD_XML, _GOLD_XML, _GOLD_XML])

    result = discover_variant_tests(
        _variant(),
        _env(),
        client,
        raw_diff_text="RAW",
        gold_patch_text="REVERSED-HOLE",
        parent_gold_patch_text=_PARENT_GOLD,
        hole_patch_text=_HOLE,
        test_patch_text="TEST",
    )

    # Like a whole-migration instance's absent tests: still fail_to_pass (so graded), and
    # flagged in none_to_pass so attribution can tell them from tests that definitely failed.
    assert result.fail_to_pass == ("org.example.FooTest#testBaz", "org.example.FooTest#testQux")
    assert result.none_to_pass == ("org.example.FooTest#testQux",)
    assert result.pass_to_pass == ("org.example.FooTest#testBar",)


def test_discover_variant_tests_applies_the_parent_gold_then_the_hole_then_the_tests() -> None:
    client = _SequencedDockerClient([_STUBBED_XML, _GOLD_XML, _GOLD_XML, _GOLD_XML])

    discover_variant_tests(
        _variant(),
        _env(),
        client,
        raw_diff_text="RAW",
        gold_patch_text="REVERSED-HOLE",
        parent_gold_patch_text=_PARENT_GOLD,
        hole_patch_text=_HOLE,
        test_patch_text="TEST",
    )

    written = dict(client.written)
    # The stubbed checkpoint came first, with provided patches; the gold checkpoint then
    # applied the parent's gold patch as `gold_patch_text`, with no hole.
    assert written["__pqcbench_provided_1.patch"] == _PARENT_GOLD
    assert written["__pqcbench_provided_2.patch"] == _HOLE
    assert written["__pqcbench_gold.patch"] == _PARENT_GOLD
    assert written["__pqcbench_test.patch"] == "TEST"
    assert [name for name, _ in client.written].count("__pqcbench_provided_2.patch") == 1


def test_discover_variant_tests_reuses_known_gold_results_without_a_gold_checkpoint() -> None:
    # Only the stubbed run's report is available; a second collect would raise StopIteration.
    client = _SequencedDockerClient([_STUBBED_XML])
    gold_passing = frozenset(
        {
            "org.example.FooTest#testBar",
            "org.example.FooTest#testBaz",
            "org.example.FooTest#testQux",
        }
    )

    result = discover_variant_tests(
        _variant(),
        _env(),
        client,
        raw_diff_text="RAW",
        gold_patch_text="REVERSED-HOLE",
        parent_gold_patch_text=_PARENT_GOLD,
        hole_patch_text=_HOLE,
        test_patch_text="TEST",
        gold_passing=gold_passing,
    )

    assert result.fail_to_pass == ("org.example.FooTest#testBaz", "org.example.FooTest#testQux")
    assert result.pass_to_pass == ("org.example.FooTest#testBar",)
    assert "__pqcbench_gold.patch" not in dict(client.written)
    assert _repositories(client.removed_images) == ["pqcbench-discover-some-id-x-keygen-stubbed"]


def test_discover_variant_tests_removes_its_temporary_images() -> None:
    client = _SequencedDockerClient([_STUBBED_XML, _GOLD_XML, _GOLD_XML, _GOLD_XML])
    discover_variant_tests(
        _variant(),
        _env(),
        client,
        raw_diff_text="RAW",
        gold_patch_text="REVERSED-HOLE",
        parent_gold_patch_text=_PARENT_GOLD,
        hole_patch_text=_HOLE,
        test_patch_text="TEST",
    )
    assert _repositories(client.removed_images) == [
        "pqcbench-discover-some-id-x-keygen-stubbed",
        "pqcbench-discover-some-id-x-keygen-gold",
    ]


def test_discover_variant_tests_fingerprint_covers_the_parent_gold_and_the_hole() -> None:
    client = _SequencedDockerClient([_STUBBED_XML, _GOLD_XML, _GOLD_XML, _GOLD_XML])

    result = discover_variant_tests(
        _variant(),
        _env(),
        client,
        raw_diff_text="RAW",
        gold_patch_text="REVERSED-HOLE",
        parent_gold_patch_text=_PARENT_GOLD,
        hole_patch_text=_HOLE,
        test_patch_text="TEST",
    )

    assert result.discovery_fingerprint == compute_discovery_fingerprint(
        "RAW",
        "REVERSED-HOLE",
        "TEST",
        _env(),
        provided_patch_texts=(_PARENT_GOLD, _HOLE),
    )
    assert result.discovery_fingerprint != compute_discovery_fingerprint(
        "RAW", "REVERSED-HOLE", "TEST", _env()
    )


class _FailingStepDockerClient(_SequencedDockerClient):
    """Like `_SequencedDockerClient`, but one exact command fails."""

    def __init__(self, xml_sequence: list[str], failing: tuple[str, ...], output: str):
        super().__init__(xml_sequence)
        self._failing = failing
        self._output = output

    def exec_run(self, container_id: str, cmd: list[str], workdir: str | None = None) -> ExecResult:
        if without_timeout(cmd) == self._failing:
            return ExecResult(1, self._output)
        return super().exec_run(container_id, cmd, workdir=workdir)


def test_discover_variant_tests_fails_loudly_when_the_hole_does_not_apply() -> None:
    client = _FailingStepDockerClient(
        [_STUBBED_XML], ("git", "apply", "__pqcbench_provided_2.patch"), "patch does not apply"
    )
    with pytest.raises(VariantDiscoveryError, match="apply provided_patch 2.*does not apply"):
        discover_variant_tests(
            _variant(),
            _env(),
            client,
            raw_diff_text="RAW",
            gold_patch_text="REVERSED-HOLE",
            parent_gold_patch_text=_PARENT_GOLD,
            hole_patch_text=_HOLE,
            test_patch_text="TEST",
        )


def test_discover_variant_tests_fails_loudly_when_the_stubbed_tree_does_not_build() -> None:
    # Unlike a whole-migration base checkpoint, where a build failure is expected.
    client = _FailingStepDockerClient(
        [_STUBBED_XML], ("sh", "-c", "mvn -q install"), "cannot find symbol: keygen"
    )
    with pytest.raises(VariantDiscoveryError, match="(?s)'build'.*cannot find symbol"):
        discover_variant_tests(
            _variant(),
            _env(),
            client,
            raw_diff_text="RAW",
            gold_patch_text="REVERSED-HOLE",
            parent_gold_patch_text=_PARENT_GOLD,
            hole_patch_text=_HOLE,
            test_patch_text="TEST",
        )


def test_discover_variant_tests_fails_loudly_when_no_test_reports_a_result() -> None:
    client = _SequencedDockerClient(["", _GOLD_XML, _GOLD_XML, _GOLD_XML])
    with pytest.raises(VariantDiscoveryError, match="no test reported a result"):
        discover_variant_tests(
            _variant(),
            _env(),
            client,
            raw_diff_text="RAW",
            gold_patch_text="REVERSED-HOLE",
            parent_gold_patch_text=_PARENT_GOLD,
            hole_patch_text=_HOLE,
            test_patch_text="TEST",
        )
    assert _repositories(client.removed_images) == ["pqcbench-discover-some-id-x-keygen-stubbed"]


# Typed as `Any` values: inferred as dict[str, str], `**_COMMON` would type every keyword
# argument it could fill (gold_passing too) as str.
_COMMON: dict[str, Any] = dict(
    raw_diff_text="RAW",
    gold_patch_text="REVERSED-HOLE",
    parent_gold_patch_text=_PARENT_GOLD,
    hole_patch_text=_HOLE,
    test_patch_text="TEST",
)


def test_discover_variant_tests_fails_when_the_own_tests_did_not_run_at_gold() -> None:
    # The enrichment added test files, but gold shows only tests the parent already had.
    client = _SequencedDockerClient([_STUBBED_XML, _GOLD_XML, _GOLD_XML, _GOLD_XML])
    with pytest.raises(VariantDiscoveryError, match="own tests did not run"):
        discover_variant_tests(
            _variant(),
            _env(),
            client,
            parent_tests=frozenset(
                {
                    "org.example.FooTest#testBar",
                    "org.example.FooTest#testBaz",
                    "org.example.FooTest#testQux",
                }
            ),
            adds_test_files=True,
            **_COMMON,
        )


def test_discover_variant_tests_accepts_own_tests_that_pass_at_gold() -> None:
    client = _SequencedDockerClient([_STUBBED_XML, _GOLD_XML, _GOLD_XML, _GOLD_XML])
    result = discover_variant_tests(
        _variant(),
        _env(),
        client,
        parent_tests=frozenset({"org.example.FooTest#testBar"}),
        adds_test_files=True,
        **_COMMON,
    )
    assert result.fail_to_pass


def test_discover_variant_tests_skips_the_own_test_check_without_new_files() -> None:
    client = _SequencedDockerClient([_STUBBED_XML, _GOLD_XML, _GOLD_XML, _GOLD_XML])
    result = discover_variant_tests(
        _variant(),
        _env(),
        client,
        parent_tests=frozenset(
            {
                "org.example.FooTest#testBar",
                "org.example.FooTest#testBaz",
                "org.example.FooTest#testQux",
            }
        ),
        adds_test_files=False,
        **_COMMON,
    )
    assert result.fail_to_pass


_GOLD_WITH_UNNAMED_XML = """<?xml version="1.0"?>
<testsuite>
  <testcase classname="org.example.FooTest" name="testBar"/>
  <testcase classname="org.example.FooTest" name="testBaz"/>
  <testcase classname="org.example.FooTest" name="testQux"/>
  <testcase classname="" name="top_level"/>
</testsuite>
"""


def test_discover_tests_counts_tests_the_reports_hold_without_a_classname() -> None:
    client = _SequencedDockerClient(
        [_BASE_XML, _GOLD_WITH_UNNAMED_XML, _GOLD_WITH_UNNAMED_XML, _GOLD_WITH_UNNAMED_XML]
    )

    result = discover_tests(
        _instance(),
        _env(),
        client,
        raw_diff_text="RAW",
        gold_patch_text=_GOLD,
        test_patch_text="TEST",
    )

    assert result.unnamed_tests == 1
    assert "top_level" not in " ".join(result.fail_to_pass + result.pass_to_pass)


def test_discover_tests_reports_zero_unnamed_tests_for_ordinary_reports() -> None:
    client = _SequencedDockerClient([_BASE_XML, _GOLD_XML, _GOLD_XML, _GOLD_XML])
    result = discover_tests(
        _instance(),
        _env(),
        client,
        raw_diff_text="RAW",
        gold_patch_text=_GOLD,
        test_patch_text="TEST",
    )
    assert result.unnamed_tests == 0


def test_discover_variant_tests_counts_unnamed_tests_from_the_stubbed_run() -> None:
    stubbed = _STUBBED_XML.replace("</testsuite>", '<testcase classname="" name="t"/></testsuite>')
    client = _SequencedDockerClient([stubbed, _GOLD_XML, _GOLD_XML, _GOLD_XML])

    result = discover_variant_tests(
        _variant(),
        _env(),
        client,
        raw_diff_text="RAW",
        gold_patch_text="REVERSED-HOLE",
        parent_gold_patch_text=_PARENT_GOLD,
        hole_patch_text=_HOLE,
        test_patch_text="TEST",
    )

    assert result.unnamed_tests == 1


def test_discover_tests_raises_when_the_base_checkpoint_fails_for_a_harness_reason() -> None:
    """Only a test patch that doesn't apply or a build that fails means "nothing ran at base".
    A clone failure there would otherwise record every gold test as none_to_pass."""
    client = _FailingStepDockerClient(
        [_GOLD_XML] * 3, ("git", "clone", "https://github.com/o/r", "repo"), "could not resolve"
    )
    with pytest.raises(HarnessStepError, match="clone"):
        discover_tests(
            _instance(),
            _env(),
            client,
            raw_diff_text="RAW",
            gold_patch_text=_GOLD,
            test_patch_text="TEST",
        )
