"""`_run_build`: the build step is retried only when it failed on a dependency download."""

from __future__ import annotations

from typing import cast

import pytest

from pqcbench.docker import runner
from pqcbench.docker.client import DockerClient, ExecResult
from pqcbench.docker.runner import HarnessStepError


class _ScriptedClient:
    """Returns the scripted results in order, one per `exec_run`."""

    def __init__(self, results: list[ExecResult]) -> None:
        self.results = list(results)
        self.calls = 0

    def exec_run(self, container_id, cmd, workdir=None):  # pylint: disable=unused-argument
        self.calls += 1
        return self.results.pop(0)


def _build(client: _ScriptedClient, log: list[str] | None = None) -> ExecResult:
    return runner._run_build(  # pylint: disable=protected-access
        cast(DockerClient, client), "c", ["sh", "-c", "build"], "/repo", step_log=log, delay=0
    )


def test_transient_failure_is_retried_until_it_passes() -> None:
    client = _ScriptedClient(
        [
            ExecResult(1, "Dependency verification failed for jetty-bom-12.1.13.pom"),
            ExecResult(1, "Could not GET 'https://repo.maven.apache.org/x': Read timed out"),
            ExecResult(0, "ok"),
        ]
    )
    log: list[str] = []
    assert _build(client, log).exit_code == 0
    assert client.calls == 3
    assert "[build]" in log[0] and "[build (retry 2)]" in log[2]


def test_compile_error_is_not_retried() -> None:
    client = _ScriptedClient([ExecResult(1, "error[E0308]: mismatched types"), ExecResult(0, "")])
    with pytest.raises(HarnessStepError) as exc:
        _build(client)
    assert exc.value.step == "build"
    assert client.calls == 1


def test_transient_failure_gives_up_after_the_retry_budget() -> None:
    """A persistent download failure still surfaces as a build failure."""
    client = _ScriptedClient([ExecResult(1, "Connection reset")] * (runner.BUILD_RETRIES + 1))
    with pytest.raises(HarnessStepError, match="Connection reset"):
        _build(client)
    assert client.calls == runner.BUILD_RETRIES + 1


def test_a_build_that_reaches_the_time_limit_is_not_retried(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Even when its output looks like a download error: the limit was the cause."""
    clock = iter(range(0, 10**9, 10_000))
    monkeypatch.setattr(runner.time, "monotonic", lambda: next(clock))
    client = _ScriptedClient([ExecResult(124, "Read timed out"), ExecResult(0, "")])
    with pytest.raises(HarnessStepError, match="timed out after 600s") as exc:
        runner._run_build(  # pylint: disable=protected-access
            cast(DockerClient, client),
            "c",
            ["timeout", "sh"],
            "/repo",
            delay=0,
            timeout_seconds=600,
        )
    assert exc.value.step == "build"
    assert client.calls == 1
