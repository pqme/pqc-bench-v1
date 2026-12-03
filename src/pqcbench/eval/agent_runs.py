"""Recording the agent's own build/compile/test attempts during a sample, so a log shows
how it progressed toward its final submission rather than just the final score.

Every shell command an agent runs (`observed_bash`, and the ACI agent's `run_command`) goes
through `observe_command`. A command that invokes a known build or test runner is
classified (`classify_command`) and its outcome recorded as an `AgentRun`: compile error,
build failure, tests failed or passed, plus pass/fail counts where they can be read. These
are only ever the agent's own runs in its own sandbox, against the repo's visible tests —
the held-out `test_patch` and private `enrichment_patch` never exist there.

Counts come from machine-readable reports wherever the runner writes them by default:
Maven Surefire/Failsafe and Gradle write JUnit XML on every test run, whatever flags the
agent passes, so `observe_command` reads every such report written during the command
(newer than a marker file created just before it). Other runners only report on stdout,
so their summary lines are parsed instead (`parse_output`). The command's exit status is
recorded too, but it's a weak signal: agents routinely pipe output through `tail`, which
hides a failure's exit code, so failure markers in the output take precedence.

Recorded attempts land in the sample's Inspect store under `AGENT_RUNS_STORE_KEY` (saved
with the sample in the `.eval` log) plus a one-line `transcript().info` entry on the
timeline; the scorer summarizes them into `Score.value`/`Score.metadata`
(`summarize_runs`).
"""

from __future__ import annotations

import re
import shlex
from collections.abc import Awaitable, Callable
from typing import Literal

from inspect_ai.log import transcript
from inspect_ai.tool import Tool, ToolDef, bash
from inspect_ai.util import ExecResult, sandbox, store
from pydantic import BaseModel, ConfigDict

from pqcbench.docker.surefire import parse_surefire_reports

AGENT_RUNS_STORE_KEY = "pqcbench_agent_runs"

Kind = Literal["build", "test"]
Outcome = Literal["passed", "tests_failed", "compile_error", "build_failed", "timed_out", "unknown"]

# How much of a command and of the failing-test list to keep per attempt: enough to read
# what was run, without letting one huge heredoc or a 500-test failure bloat the log.
_MAX_COMMAND_CHARS = 500
_MAX_FAILING_TESTS = 20

# Runners that write JUnit XML reports on every test run without being asked to.
_JUNIT_REPORT_RUNNERS = frozenset({"maven", "gradle"})
_FIND_REPORTS_CMD = (
    "find . -type f -name '*.xml' -newer {marker} "
    "\\( -path '*surefire-reports*' -o -path '*failsafe-reports*' "
    "-o -path '*/build/test-results/*' \\) -exec cat {{}} + 2>/dev/null"
)


class AgentRun(BaseModel):
    """One build/compile/test command the agent ran, and how it went."""

    model_config = ConfigDict(frozen=True)

    index: int
    command: str
    runner: str
    kind: Kind
    exit_code: int | None
    outcome: Outcome
    tests_passed: int | None = None
    tests_failed: int | None = None
    failing_tests: list[str] = []
    source: Literal["junit-xml", "output"] = "output"


class ParsedOutput(BaseModel):
    """What a runner's output says about one attempt."""

    model_config = ConfigDict(frozen=True)

    compile_error: bool = False
    build_failed: bool = False
    tests_passed: int | None = None
    tests_failed: int | None = None
    failing_tests: list[str] = []


# --- Classification ------------------------------------------------------------------

_SEGMENT_SPLIT_RE = re.compile(r"&&|\|\||[;|\n]")
_ENV_ASSIGNMENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
_WRAPPERS = frozenset({"sudo", "time", "timeout", "nohup", "env", "exec", "nice"})
_C_COMPILERS = frozenset({"gcc", "g++", "cc", "c++", "clang", "clang++"})


def _segment_words(segment: str) -> list[str]:
    """`segment`'s words with leading env assignments, `cd`-free wrappers like `timeout
    600` and paths on the program name stripped, so `FOO=1 timeout 600 ./mvnw test`
    yields `["mvnw", "test"]`."""
    try:
        words = shlex.split(segment, comments=True)
    except ValueError:
        words = segment.split()
    while words and (_ENV_ASSIGNMENT_RE.match(words[0]) or words[0] in _WRAPPERS):
        words = words[1:]
        while words and (words[0].startswith("-") or words[0].isdigit()):
            words = words[1:]
    if words:
        words[0] = words[0].rsplit("/", 1)[-1]
    return words


def _classify_segment(words: list[str]) -> tuple[str, Kind] | None:
    # pylint: disable=too-many-return-statements,too-many-branches
    if not words:
        return None
    prog, args = words[0], words[1:]
    joined = " ".join(args)
    if prog in {"mvn", "mvnw"}:
        skips_tests = "-DskipTests" in joined or "-Dmaven.test.skip" in joined
        runs_tests = any(goal in args for goal in ("test", "verify", "install", "package"))
        return "maven", "test" if runs_tests and not skips_tests else "build"
    if prog in {"gradle", "gradlew"}:
        runs_tests = any(task in args for task in ("test", "check", "build")) and "-x" not in args
        return "gradle", "test" if runs_tests else "build"
    if prog in {"pytest", "py.test"} or (
        prog.startswith("python") and args[:2] == ["-m", "pytest"]
    ):
        return "pytest", "test"
    if prog in {"go", "gotestsum"}:
        if prog == "gotestsum" or (args and args[0] == "test"):
            return "go", "test"
        if args and args[0] in {"build", "vet", "install"}:
            return "go", "build"
        return None
    if prog == "cargo" and args:
        if args[0] in {"test", "nextest"}:
            return "cargo", "test"
        if args[0] in {"build", "check", "clippy"}:
            return "cargo", "build"
        return None
    if prog == "ctest":
        return "ctest", "test"
    if prog in {"make", "ninja", "cmake"}:
        if prog == "cmake" and "--build" not in args:
            return None
        if any(target in args for target in ("test", "check", "run_tests")):
            return prog, "test"
        return prog, "build"
    if prog in {"npm", "yarn", "pnpm"} and args:
        if args[0] == "test" or args[:2] == ["run", "test"]:
            return "node", "test"
        if args[:2] == ["run", "build"]:
            return "node", "build"
        return None
    if prog == "node" and "--test" in args:
        return "node", "test"
    if prog == "npx" and args and args[0] in {"jest", "vitest", "mocha", "tsc"}:
        return "node", "build" if args[0] == "tsc" else "test"
    if prog == "tsc":
        return "node", "build"
    if prog == "dotnet" and args and args[0] in {"test", "build"}:
        return "dotnet", "test" if args[0] == "test" else "build"
    if prog == "javac":
        return "javac", "build"
    if prog in _C_COMPILERS:
        return "cc", "build"
    return None


def classify_command(command: str) -> tuple[str, Kind] | None:
    """`(runner, kind)` if `command` runs a known build or test runner, else `None`. A
    command chaining several (`make && ctest`) counts as a test run, attributed to the
    first test runner in it; a build-only chain is attributed to its first build step."""
    found = [
        hit
        for segment in _SEGMENT_SPLIT_RE.split(command)
        if (hit := _classify_segment(_segment_words(segment))) is not None
    ]
    if not found:
        return None
    tests = [hit for hit in found if hit[1] == "test"]
    return tests[0] if tests else found[0]


# --- Output parsing ------------------------------------------------------------------

_COMPILE_ERROR_RES = [
    re.compile(r"COMPILATION ERROR|Compilation failure|Compilation failed"),
    re.compile(r"^error\[E\d+\]|error: could not compile", re.MULTILINE),
    re.compile(r"\berror CS\d+\b"),
    re.compile(r"\[build failed\]|^\S+\.go:\d+:\d+: ", re.MULTILINE),
    re.compile(
        r"^\S+\.(?:c|cc|cpp|cxx|h|hpp|java|ts|tsx):\d+(?::\d+)?: (?:fatal )?error", re.MULTILINE
    ),
    re.compile(r"^\S+\.(?:ts|tsx)\(\d+,\d+\): error TS\d+", re.MULTILINE),
]
_BUILD_FAILED_RES = [
    re.compile(r"BUILD FAILURE|BUILD FAILED|Build FAILED"),
    re.compile(r"^make(?:\[\d+\])?: \*\*\*|^ninja: build stopped|^FAILED: ", re.MULTILINE),
    re.compile(r"\[setup failed\]"),
]

# Maven: a summary line (no ", Time elapsed") per module, or the reactor's total.
_MAVEN_TESTS_RE = re.compile(
    r"Tests run: (\d+), Failures: (\d+), Errors: (\d+), Skipped: (\d+)(?!, Time elapsed)"
)
# Surefire's end-of-run "Failures:"/"Errors:" sections list `Class.method:line` entries,
# indented under the section header.
_MAVEN_FAILING_RE = re.compile(r"^\[ERROR\]\s{2,}([\w$]+(?:\.[\w$]+)+)(?::\d+)?\b", re.MULTILINE)
_GRADLE_TESTS_RE = re.compile(r"(\d+) tests? completed(?:, (\d+) failed)?")
_PYTEST_SUMMARY_RE = re.compile(
    r"^(?:=+ )?((?:\d+ (?:passed|failed|errors?|skipped|xfailed|xpassed|warnings?|deselected)"
    r"(?:, )?)+) in [\d.]+s",
    re.MULTILINE,
)
_PYTEST_FAILED_RE = re.compile(r"^(?:FAILED|ERROR) (\S+)", re.MULTILINE)
_GO_TEST_RE = re.compile(r"^\s*--- (PASS|FAIL): (\S+)", re.MULTILINE)
_GO_PKG_RE = re.compile(r"^(ok|FAIL)\s+(\S+)", re.MULTILINE)
_GOTESTSUM_RE = re.compile(r"DONE (\d+) tests?(?:, (\d+) skipped)?(?:, (\d+) failures?)?")
_CARGO_RE = re.compile(r"test result: (?:ok|FAILED)\. (\d+) passed; (\d+) failed")
_CARGO_FAILED_RE = re.compile(r"^test (\S+) \.\.\. FAILED", re.MULTILINE)
_CTEST_RE = re.compile(r"(\d+)% tests passed, (\d+) tests? failed out of (\d+)")
_CTEST_FAILED_RE = re.compile(r"^\s*\d+ - (\S+) \(Failed\)", re.MULTILINE)
_NODE_RE = re.compile(r"^[#ℹ] (pass|fail) (\d+)", re.MULTILINE)
_JEST_RE = re.compile(
    r"^Tests:\s+(?:(\d+) failed, )?(?:\d+ skipped, )?(?:(\d+) passed, )?\d+ total", re.MULTILINE
)
_DOTNET_RE = re.compile(r"(?:Passed|Failed)!\s+-\s+Failed:\s+(\d+),\s+Passed:\s+(\d+)")


Counts = tuple[int, int, list[str]]  # (passed, failed, failing test names)


def _maven_counts(output: str) -> Counts | None:
    if not (hits := _MAVEN_TESTS_RE.findall(output)):
        return None
    # The last summary line is the build's total when there's more than one module.
    run, failures, errors, skipped = (int(x) for x in hits[-1])
    return run - failures - errors - skipped, failures + errors, _MAVEN_FAILING_RE.findall(output)


def _gradle_counts(output: str) -> Counts | None:
    if not (hits := _GRADLE_TESTS_RE.findall(output)):
        return None
    total, failed = int(hits[-1][0]), int(hits[-1][1] or 0)
    return total - failed, failed, []


def _pytest_counts(output: str) -> Counts | None:
    if not (hits := _PYTEST_SUMMARY_RE.findall(output)):
        return None
    counts = {word: int(n) for n, word in re.findall(r"(\d+) (\w+)", hits[-1])}
    failed = counts.get("failed", 0) + counts.get("error", 0) + counts.get("errors", 0)
    return counts.get("passed", 0), failed, _PYTEST_FAILED_RE.findall(output)


def _go_counts(output: str) -> Counts | None:
    # Per-test lines (-v), else gotestsum's summary, else per-package ok/FAIL lines.
    if tests := _GO_TEST_RE.findall(output):
        failing = [name for status, name in tests if status == "FAIL"]
        return len(tests) - len(failing), len(failing), failing
    if hits := _GOTESTSUM_RE.findall(output):
        total, skipped, failed = (int(x or 0) for x in hits[-1])
        return total - skipped - failed, failed, []
    if packages := _GO_PKG_RE.findall(output):
        failing = [pkg for status, pkg in packages if status == "FAIL"]
        return len(packages) - len(failing), len(failing), failing
    return None


def _cargo_counts(output: str) -> Counts | None:
    # One "test result:" line per test binary.
    if not (hits := _CARGO_RE.findall(output)):
        return None
    passed = sum(int(p) for p, _ in hits)
    failed = sum(int(f) for _, f in hits)
    return passed, failed, _CARGO_FAILED_RE.findall(output)


def _ctest_counts(output: str) -> Counts | None:
    if not (hits := _CTEST_RE.findall(output)):
        return None
    _, failed, total = (int(x) for x in hits[-1])
    return total - failed, failed, _CTEST_FAILED_RE.findall(output)


def _node_counts(output: str) -> Counts | None:
    if hits := _NODE_RE.findall(output):
        counts = {status: int(n) for status, n in hits}
        return counts.get("pass", 0), counts.get("fail", 0), []
    if hits := _JEST_RE.findall(output):
        failed, passed = (int(x or 0) for x in hits[-1])
        return passed, failed, []
    return None


def _dotnet_counts(output: str) -> Counts | None:
    # One "Passed!/Failed! - Failed: F, Passed: P" line per test project.
    if not (hits := _DOTNET_RE.findall(output)):
        return None
    return sum(int(p) for _, p in hits), sum(int(f) for f, _ in hits), []


_COUNT_PARSERS: dict[str, Callable[[str], Counts | None]] = {
    "maven": _maven_counts,
    "gradle": _gradle_counts,
    "pytest": _pytest_counts,
    "go": _go_counts,
    "cargo": _cargo_counts,
    "ctest": _ctest_counts,
    "make": _ctest_counts,
    "ninja": _ctest_counts,
    "cmake": _ctest_counts,
    "node": _node_counts,
    "dotnet": _dotnet_counts,
}


def parse_output(runner: str, output: str) -> ParsedOutput:
    """What `output` says about one run of `runner`: compile errors, build failures, and
    test counts from its summary lines."""
    parser = _COUNT_PARSERS.get(runner)
    counts = parser(output) if parser is not None else None
    passed, failed, failing = counts if counts is not None else (None, None, [])
    return ParsedOutput(
        compile_error=any(regex.search(output) for regex in _COMPILE_ERROR_RES),
        build_failed=any(regex.search(output) for regex in _BUILD_FAILED_RES),
        tests_passed=passed,
        tests_failed=failed,
        failing_tests=failing[:_MAX_FAILING_TESTS],
    )


def decide_outcome(kind: Kind, parsed: ParsedOutput, exit_code: int | None) -> Outcome:
    """One outcome for an attempt. A compile error comes first: whatever didn't compile ran
    no tests, even if other modules/packages did (Go reports such a package as `FAIL ...
    [build failed]` too). Then test counts when there are any (a Maven test failure is also
    a `BUILD FAILURE`), then build failures, then the exit code. A test run with no counts
    and a clean exit stays `unknown` rather than `passed`, since its output may simply have
    been cut off by `tail`."""
    if parsed.compile_error:
        return "compile_error"
    if parsed.tests_failed is not None and (parsed.tests_passed or parsed.tests_failed):
        return "tests_failed" if parsed.tests_failed else "passed"
    if parsed.build_failed or (exit_code is not None and exit_code != 0):
        return "build_failed" if kind == "build" or parsed.build_failed else "tests_failed"
    if kind == "build" and exit_code == 0:
        return "passed"
    return "unknown"


# --- Live capture --------------------------------------------------------------------

RunCommand = Callable[[], Awaitable[ExecResult[str]]]


async def observe_command(command: str, run: RunCommand) -> ExecResult[str]:
    """Run `command` via `run` (the shell tool's own `sandbox().exec(...)`) and, if it's a
    build/test command, record the attempt (`record_run`). Anything else just runs.

    For a runner that writes JUnit XML (`_JUNIT_REPORT_RUNNERS`), a marker file is created
    right before the command so the reports it writes can be told apart from older ones
    afterward. Parallel tool calls each get their own marker, but a report written while
    two overlapping commands are both running is attributed to both."""
    classified = classify_command(command)
    if classified is None:
        return await run()
    runner, kind = classified
    marker = None
    if runner in _JUNIT_REPORT_RUNNERS:
        made = await sandbox().exec(["mktemp", "/tmp/pqcbench-run-XXXXXX"])
        marker = made.stdout.strip() if made.success else None
    try:
        result = await run()
    except TimeoutError:
        record_run(command, runner, kind, None, "", timed_out=True)
        raise
    finally:
        reports = ""
        if marker:
            found = await sandbox().exec(["sh", "-c", _FIND_REPORTS_CMD.format(marker=marker)])
            reports = found.stdout
            await sandbox().exec(["rm", "-f", marker])
    record_run(command, runner, kind, result.returncode, result.stderr + result.stdout, reports)
    return result


def observed_bash(timeout: int | None = None, background: bool = False) -> Tool:
    """Inspect's own `bash` tool exactly as the model sees it (same name, description,
    parameters, viewer and parallelism, copied from a reference instance) and running the
    command the same way (`bash --login -c`, stderr then stdout), but through
    `observe_command` so build/test attempts are recorded. Inspect's version discards the
    exit code, which this needs."""
    reference = ToolDef(bash(timeout=timeout, background=background))

    async def execute(command: str) -> str:
        result = await observe_command(
            command,
            lambda: sandbox().exec(["bash", "--login", "-c", command], timeout=timeout),
        )
        output = f"{result.stderr}\n" if result.stderr else ""
        return f"{output}{result.stdout}"

    return ToolDef(
        execute,
        name=reference.name,
        description=reference.description,
        parameters=reference.parameters,
        parallel=reference.parallel,
        viewer=reference.viewer,
    ).as_tool()


def build_run(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    index: int,
    command: str,
    runner: str,
    kind: Kind,
    exit_code: int | None,
    output: str,
    junit_reports: str = "",
    timed_out: bool = False,
) -> AgentRun:
    """The `AgentRun` for one attempt: JUnit XML reports written during it, when there
    are any, give exact per-test results; otherwise its output is parsed. A command the
    tool's timeout killed is `timed_out`, whatever its partial reports say."""
    parsed = parse_output(runner, output)
    source: Literal["junit-xml", "output"] = "output"
    if junit_reports.strip():
        try:
            results = parse_surefire_reports(junit_reports)
        except Exception:  # pylint: disable=broad-exception-caught  # half-written report
            results = {}
        if results:
            failing = sorted(test_id for test_id, ok in results.items() if not ok)
            parsed = parsed.model_copy(
                update={
                    "tests_passed": len(results) - len(failing),
                    "tests_failed": len(failing),
                    "failing_tests": failing[:_MAX_FAILING_TESTS],
                }
            )
            source = "junit-xml"
    return AgentRun(
        index=index,
        command=command[:_MAX_COMMAND_CHARS],
        runner=runner,
        kind=kind,
        exit_code=exit_code,
        outcome="timed_out" if timed_out else decide_outcome(kind, parsed, exit_code),
        tests_passed=parsed.tests_passed,
        tests_failed=parsed.tests_failed,
        failing_tests=parsed.failing_tests,
        source=source,
    )


def record_run(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    command: str,
    runner: str,
    kind: Kind,
    exit_code: int | None,
    output: str,
    junit_reports: str = "",
    timed_out: bool = False,
) -> AgentRun:
    """Build the `AgentRun` and append it to this sample's store and transcript."""
    runs: list[dict[str, object]] = store().get(AGENT_RUNS_STORE_KEY, [])
    run = build_run(len(runs), command, runner, kind, exit_code, output, junit_reports, timed_out)
    store().set(AGENT_RUNS_STORE_KEY, [*runs, run.model_dump()])
    counts = (
        f", {run.tests_passed} passed / {run.tests_failed} failed"
        if run.tests_failed is not None
        else ""
    )
    transcript().info(f"agent {kind} #{run.index} ({runner}): {run.outcome}{counts}")
    return run


# --- Summary for the scorer ------------------------------------------------------------

# The keys `summarize_runs` returns, in order (also the run-summary/CSV columns).
AGENT_RUN_SUMMARY_KEYS = (
    "agent_build_runs",
    "agent_build_failures",
    "agent_test_runs",
    "agent_test_runs_failed",
    "agent_first_passing_test_run",
    "agent_last_tests",
)


def summarize_runs(runs: list[AgentRun]) -> dict[str, int | str | None]:
    """Flat per-sample counts for `Score.value` (one sortable column each in `inspect
    view`). `agent_last_tests` is the last test run's `passed/total`, when it had counts."""
    builds = [r for r in runs if r.kind == "build"]
    tests = [r for r in runs if r.kind == "test"]
    counted = [r for r in tests if r.tests_failed is not None and r.tests_passed is not None]
    last = counted[-1] if counted else None
    first_green = next((r.index for r in tests if r.outcome == "passed"), None)
    return {
        "agent_build_runs": len(builds),
        "agent_build_failures": sum(r.outcome in ("compile_error", "build_failed") for r in runs),
        "agent_test_runs": len(tests),
        "agent_test_runs_failed": sum(r.outcome == "tests_failed" for r in tests),
        "agent_first_passing_test_run": first_green,
        "agent_last_tests": (
            f"{last.tests_passed}/{last.tests_passed + last.tests_failed}"
            if last is not None and last.tests_passed is not None and last.tests_failed is not None
            else None
        ),
    }


def runs_from_store(raw: object) -> list[AgentRun]:
    """The `AgentRun`s saved in a sample's store (a live `store()` or a logged
    `EvalSample.store`), skipping anything that doesn't parse."""
    if not isinstance(raw, list):
        return []
    runs = []
    for item in raw:
        try:
            runs.append(AgentRun.model_validate(item))
        except ValueError:
            continue
    return runs
