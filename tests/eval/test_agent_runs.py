"""Unit tests for recording the agent's own build/compile/test attempts — classification,
per-runner output parsing, outcome rules, and the live capture path against a fake
sandbox/store (no Docker, no Inspect eval)."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from inspect_ai.util import ExecResult

from pqcbench.eval import agent_runs
from pqcbench.eval.agent_runs import (
    AGENT_RUNS_STORE_KEY,
    AgentRun,
    build_run,
    classify_command,
    decide_outcome,
    parse_output,
    runs_from_store,
    summarize_runs,
)

# --- classify_command ---


@pytest.mark.parametrize(
    "command,expected",
    [
        ("cd /workspace/repo && mvn -q -pl core -am test 2>&1 | tail -100", ("maven", "test")),
        ("mvn -q -pl core,crypto/default -am install -DskipTests 2>&1 | tail", ("maven", "build")),
        ("./mvnw verify -DskipITs=false", ("maven", "test")),
        ("./gradlew build -x test", ("gradle", "build")),
        ("python -m pytest -q tests/test_kex.py", ("pytest", "test")),
        ("PYTHONPATH=src pytest tests", ("pytest", "test")),
        ("go test ./ssh/... -run TestKex", ("go", "test")),
        ("go build ./...", ("go", "build")),
        ("timeout 600 cargo test -p rustls-post-quantum", ("cargo", "test")),
        ("cargo check", ("cargo", "build")),
        ("cmake --build build && ctest --test-dir build", ("ctest", "test")),
        ("make -j4 build_libs", ("make", "build")),
        ("make run_tests TESTS=test_evp", ("make", "test")),
        ("npm test", ("node", "test")),
        ("cd packages/sdk && node --test test/*.test.mjs", ("node", "test")),
        ("dotnet build -c Release", ("dotnet", "build")),
        ("dotnet test test/Proj -f net9.0", ("dotnet", "test")),
        ("javac -d /tmp/out Test.java", ("javac", "build")),
        ("gcc -o probe probe.c -lssh2", ("cc", "build")),
    ],
)
def test_classify_command_recognizes_build_and_test_runners(
    command: str, expected: tuple[str, str]
) -> None:
    assert classify_command(command) == expected


@pytest.mark.parametrize(
    "command",
    ["ls -la", "cat pom.xml | grep test", "git diff", "grep -rn 'go test' .", "cmake -S . -B b"],
)
def test_classify_command_ignores_everything_else(command: str) -> None:
    assert classify_command(command) is None


# --- parse_output / decide_outcome ---

_MAVEN_FAILED = """\
[ERROR] Tests run: 4, Failures: 1, Errors: 0, Skipped: 0, Time elapsed: 0.1 s <<< FAILURE!
[ERROR] Failures:
[ERROR]   org.keycloak.jose.jwk.AKPJWKTest.testParse:42 expected:<1> but was:<2>
[ERROR] Tests run: 12, Failures: 1, Errors: 1, Skipped: 2
[INFO] BUILD FAILURE
"""
_MAVEN_COMPILE = """\
[ERROR] COMPILATION ERROR :
[ERROR] /w/core/src/main/java/A.java:[10,5] cannot find symbol
[INFO] BUILD FAILURE
"""


def test_parse_maven_test_failures_use_the_summary_line() -> None:
    parsed = parse_output("maven", _MAVEN_FAILED)
    assert (parsed.tests_passed, parsed.tests_failed) == (8, 2)
    assert parsed.failing_tests == ["org.keycloak.jose.jwk.AKPJWKTest.testParse"]
    assert decide_outcome("test", parsed, 0) == "tests_failed"


def test_parse_maven_compile_error() -> None:
    parsed = parse_output("maven", _MAVEN_COMPILE)
    assert parsed.compile_error
    assert decide_outcome("test", parsed, 0) == "compile_error"


def test_parse_pytest_summary_and_failures() -> None:
    output = (
        "FAILED tests/test_kex.py::_TestKex::test_mlkem - AssertionError\n"
        "ERROR tests/test_conn.py::test_x\n"
        "==== 1 failed, 40 passed, 2 skipped, 1 error in 3.21s ====\n"
    )
    parsed = parse_output("pytest", output)
    assert (parsed.tests_passed, parsed.tests_failed) == (40, 2)
    assert parsed.failing_tests == [
        "tests/test_kex.py::_TestKex::test_mlkem",
        "tests/test_conn.py::test_x",
    ]
    assert parse_output("pytest", "12 passed in 0.50s\n").tests_passed == 12


def test_parse_go_counts_tests_then_packages_and_compile_errors() -> None:
    verbose = (
        "--- PASS: TestA (0.00s)\n--- FAIL: TestB (0.01s)\nFAIL\tgolang.org/x/crypto/ssh\t0.2s\n"
    )
    assert parse_output("go", verbose).failing_tests == ["TestB"]
    packages = "ok  \tgolang.org/x/crypto/ssh\t1.2s\nFAIL\tgolang.org/x/crypto/ssh/test\t3s\n"
    parsed = parse_output("go", packages)
    assert (parsed.tests_passed, parsed.tests_failed) == (1, 1)
    broken = (
        "# golang.org/x/crypto/ssh\n./mlkem.go:12:5: undefined: mlkem\nFAIL\tx [build failed]\n"
    )
    assert decide_outcome("test", parse_output("go", broken), 1) == "compile_error"


def test_parse_cargo_sums_every_test_binary() -> None:
    output = (
        "test kem::mlkem::nist_keygen ... FAILED\n"
        "test result: FAILED. 3 passed; 1 failed; 0 ignored; 0 measured\n"
        "test result: ok. 10 passed; 0 failed; 2 ignored; 0 measured\n"
    )
    parsed = parse_output("cargo", output)
    assert (parsed.tests_passed, parsed.tests_failed) == (13, 1)
    assert parsed.failing_tests == ["kem::mlkem::nist_keygen"]
    assert parse_output("cargo", "error[E0425]: cannot find value `x`\n").compile_error


def test_parse_ctest_node_and_dotnet_summaries() -> None:
    ctest = "      2 - test_sshd (Failed)\n50% tests passed, 1 tests failed out of 2\n"
    assert parse_output("ctest", ctest).failing_tests == ["test_sshd"]
    assert parse_output("ctest", ctest).tests_passed == 1
    node = "ℹ tests 5\nℹ pass 4\nℹ fail 1\n"
    assert (parse_output("node", node).tests_passed, parse_output("node", node).tests_failed) == (
        4,
        1,
    )
    dotnet = (
        "Passed!  - Failed:     0, Passed:    21, Skipped:     0, Total:    21\n"
        "Failed!  - Failed:     1, Passed:    13, Skipped:     1, Total:    15\n"
    )
    assert (
        parse_output("dotnet", dotnet).tests_passed,
        parse_output("dotnet", dotnet).tests_failed,
    ) == (34, 1)


@pytest.mark.parametrize(
    "kind,output,exit_code,expected",
    [
        ("build", "", 0, "passed"),
        ("build", "make: *** [all] Error 2\n", 0, "build_failed"),
        ("build", "", 2, "build_failed"),
        ("test", "", 0, "unknown"),
        ("test", "", 1, "tests_failed"),
        ("test", "a.c:3:1: error: expected ';'\n", 1, "compile_error"),
    ],
)
def test_decide_outcome_without_test_counts(
    kind: Any, output: str, exit_code: int, expected: str
) -> None:
    assert decide_outcome(kind, parse_output("cc", output), exit_code) == expected


# --- build_run / summarize_runs ---

_SUREFIRE_XML = """<?xml version="1.0" encoding="UTF-8"?>
<testsuite name="a.BTest">
  <testcase classname="a.BTest" name="ok"/>
  <testcase classname="a.BTest" name="bad"><failure message="x"/></testcase>
</testsuite>
"""


def test_build_run_prefers_junit_reports_over_output() -> None:
    run = build_run(0, "mvn -q test | tail -5", "maven", "test", 0, "", _SUREFIRE_XML)
    assert (run.source, run.tests_passed, run.tests_failed) == ("junit-xml", 1, 1)
    assert run.failing_tests == ["a.BTest#bad"]
    assert run.outcome == "tests_failed"


def test_build_run_marks_timeouts() -> None:
    assert build_run(0, "mvn test", "maven", "test", None, "", timed_out=True).outcome == (
        "timed_out"
    )


def test_summarize_runs() -> None:
    runs = [
        build_run(0, "mvn compile", "maven", "build", 1, _MAVEN_COMPILE),
        build_run(1, "mvn test", "maven", "test", 1, _MAVEN_FAILED),
        build_run(
            2, "mvn test", "maven", "test", 0, "Tests run: 12, Failures: 0, Errors: 0, Skipped: 0\n"
        ),
    ]
    assert summarize_runs(runs) == {
        "agent_build_runs": 1,
        "agent_build_failures": 1,
        "agent_test_runs": 2,
        "agent_test_runs_failed": 1,
        "agent_first_passing_test_run": 2,
        "agent_last_tests": "12/12",
    }
    assert summarize_runs([])["agent_last_tests"] is None


def test_runs_from_store_round_trips_and_skips_junk() -> None:
    run = build_run(0, "go test ./...", "go", "test", 0, "ok  \tx\t1s\n")
    assert runs_from_store([run.model_dump(), {"bogus": 1}]) == [run]
    assert not runs_from_store(None)


# --- live capture ---


class _FakeStore:
    def __init__(self) -> None:
        self.data: dict[str, Any] = {}

    def get(self, key: str, default: Any = None) -> Any:
        return self.data.get(key, default)

    def set(self, key: str, value: Any) -> None:
        self.data[key] = value


class _FakeSandbox:
    """Answers `mktemp` and the report `find`; records every exec."""

    def __init__(self, reports: str = "") -> None:
        self.calls: list[list[str]] = []
        self._reports = reports

    async def exec(self, cmd: list[str], **_: Any) -> ExecResult[str]:
        self.calls.append(cmd)
        if cmd[0] == "mktemp":
            return ExecResult(True, 0, "/tmp/pqcbench-run-abc\n", "")
        if cmd[:2] == ["sh", "-c"] and "find" in cmd[2]:
            return ExecResult(True, 0, self._reports, "")
        return ExecResult(True, 0, "", "")


@pytest.fixture(name="fakes")
def _fakes(monkeypatch: pytest.MonkeyPatch) -> tuple[_FakeSandbox, _FakeStore, list[Any]]:
    box, fake_store, infos = _FakeSandbox(_SUREFIRE_XML), _FakeStore(), []
    monkeypatch.setattr(agent_runs, "sandbox", lambda: box)
    monkeypatch.setattr(agent_runs, "store", lambda: fake_store)

    class _Transcript:
        def info(self, data: Any, **_: Any) -> None:
            infos.append(data)

    monkeypatch.setattr(agent_runs, "transcript", _Transcript)
    return box, fake_store, infos


def test_observe_command_records_a_maven_run_from_its_reports(
    fakes: tuple[_FakeSandbox, _FakeStore, list[Any]],
) -> None:
    box, fake_store, infos = fakes

    async def run() -> ExecResult[str]:
        return ExecResult(False, 1, "[INFO] BUILD FAILURE\n", "")

    result = asyncio.run(agent_runs.observe_command("mvn -q test", run))

    assert result.returncode == 1
    (recorded,) = runs_from_store(fake_store.get(AGENT_RUNS_STORE_KEY))
    assert (recorded.source, recorded.tests_failed, recorded.outcome) == (
        "junit-xml",
        1,
        "tests_failed",
    )
    assert any("-newer /tmp/pqcbench-run-abc" in " ".join(c) for c in box.calls)
    assert ["rm", "-f", "/tmp/pqcbench-run-abc"] in box.calls
    assert infos == ["agent test #0 (maven): tests_failed, 1 passed / 1 failed"]


def test_observe_command_leaves_other_commands_alone(
    fakes: tuple[_FakeSandbox, _FakeStore, list[Any]],
) -> None:
    box, fake_store, _ = fakes

    async def run() -> ExecResult[str]:
        return ExecResult(True, 0, "file.txt\n", "")

    asyncio.run(agent_runs.observe_command("ls", run))

    assert not box.calls
    assert fake_store.get(AGENT_RUNS_STORE_KEY) is None


def test_observe_command_records_a_timeout_and_reraises(
    fakes: tuple[_FakeSandbox, _FakeStore, list[Any]],
) -> None:
    _, fake_store, _ = fakes

    async def run() -> ExecResult[str]:
        raise TimeoutError

    with pytest.raises(TimeoutError):
        asyncio.run(agent_runs.observe_command("cargo test", run))
    (recorded,) = runs_from_store(fake_store.get(AGENT_RUNS_STORE_KEY))
    assert recorded.outcome == "timed_out"


def test_observed_bash_matches_inspect_bash_for_the_model() -> None:
    from inspect_ai.tool import ToolDef, bash  # pylint: disable=import-outside-toplevel

    ours = ToolDef(agent_runs.observed_bash(timeout=300, background=True))
    theirs = ToolDef(bash(timeout=300, background=True))
    assert (ours.name, ours.description, ours.parameters, ours.parallel) == (
        theirs.name,
        theirs.description,
        theirs.parameters,
        theirs.parallel,
    )


def test_agent_run_model_is_what_the_scorer_stores() -> None:
    assert set(AgentRun.model_fields) >= {"outcome", "tests_passed", "tests_failed", "command"}
