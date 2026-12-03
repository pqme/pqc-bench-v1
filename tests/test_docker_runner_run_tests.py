"""Unit tests for `run_tests` — the separate, network-disabled container that runs the test
suite against an already-prepared image. See `test_docker_runner_prepare.py` for the
network-enabled clone/checkout/build phase that produces that image."""

from __future__ import annotations

import threading
import time

import pytest

from pqcbench.docker.client import ExecResult
from pqcbench.docker.image import dind_volume_name
from pqcbench.docker import runner
from pqcbench.docker.runner import TestRunTimeout, is_test_report_path, run_tests
from pqcbench.schema import Environment
from tests.docker_fakes import FakeDockerClient
from tests.docker_runner_fixtures import (
    COLLECT_CMD,
    exec_cmds,
    make_dind_env,
    make_env,
    make_instance,
    raw_exec_cmds,
    run_container_calls,
)


def test_run_tests_collects_surefire_reports() -> None:
    client = FakeDockerClient()
    client.exec_responses[COLLECT_CMD] = ExecResult(0, "<xml/>")

    output = run_tests("img:1", make_env(), client, make_instance())

    assert output == "<xml/>"
    run_calls = [call for call in client.calls if call[0] == "run_container"]
    assert run_calls[0][1][1] is True  # network_disabled
    assert len([call for call in client.calls if call[0] == "remove_container"]) == 1


def test_run_tests_ignores_failing_exit_code() -> None:
    client = FakeDockerClient()
    client.exec_responses[("sh", "-c", "mvn -q test")] = ExecResult(1, "1 test failed")
    client.exec_responses[COLLECT_CMD] = ExecResult(0, "<xml/>")

    # Should not raise even though the test command itself exited non-zero.
    assert run_tests("img:1", make_env(), client, make_instance()) == "<xml/>"


def test_run_tests_scopes_to_test_ids_when_placeholder_present() -> None:
    env = Environment(
        id="java17-maven",
        description="...",
        base_image="maven:3.9-eclipse-temurin-17",
        test_command="mvn -q test -Dtest={test_ids}",
    )
    client = FakeDockerClient()
    client.exec_responses[COLLECT_CMD] = ExecResult(0, "<xml/>")

    run_tests("img:1", env, client, make_instance(), test_ids=["a.B#c", "a.B#d"])

    assert ("sh", "-c", "mvn -q test -Dtest=a.B#c,a.B#d") in exec_cmds(client)


def test_run_tests_ignores_test_ids_when_no_placeholder() -> None:
    client = FakeDockerClient()  # make_env()'s test_command has no {test_ids} placeholder
    client.exec_responses[COLLECT_CMD] = ExecResult(0, "<xml/>")

    run_tests("img:1", make_env(), client, make_instance(), test_ids=["a.B#c"])

    assert ("sh", "-c", "mvn -q test") in exec_cmds(client)


def test_run_tests_starts_dockerd_and_mounts_volume_when_docker_in_docker() -> None:
    instance = make_instance()
    env = make_dind_env()
    client = FakeDockerClient()
    client.exec_responses[COLLECT_CMD] = ExecResult(0, "<xml/>")

    run_tests("img:1", env, client, instance)

    volume_name = dind_volume_name(instance, env)
    run_calls = run_container_calls(client)
    assert run_calls[0][1] is True  # still network_disabled
    assert run_calls[0][2] is True  # privileged
    assert run_calls[0][3] == {volume_name: "/var/lib/docker"}
    assert any(cmd[0] == "sh" and "dockerd" in cmd[-1] for cmd in exec_cmds(client))
    # run_tests never creates the volume itself — prepare_instance already warmed it.
    assert not any(call[0] == "create_volume" for call in client.calls)


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("pqcbench-junit-report.xml", True),
        ("sub/dir/pqcbench-junit-report.xml", True),
        ("core/target/surefire-reports/TEST-org.example.FooTest.xml", True),
        ("sshd-core/target/surefire-reports-jce/TEST-org.example.FooTest.xml", True),
        ("it/target/failsafe-reports/TEST-org.example.FooIT.xml", True),
        ("core/target/surefire-reports/org.example.FooTest.txt", False),
        ("src/test/resources/TEST-vectors.xml", False),
        ("src/main/java/org/example/Foo.java", False),
    ],
)
def test_is_test_report_path_matches_what_the_collector_reads(path: str, expected: bool) -> None:
    assert is_test_report_path(path) is expected


class _Clock:
    """A `time.monotonic` stand-in that moves `step` seconds on every call."""

    def __init__(self, step: float) -> None:
        self.now = 0.0
        self.step = step

    def __call__(self) -> float:
        self.now += self.step
        return self.now


def test_run_tests_runs_the_test_command_under_the_environment_time_limit() -> None:
    client = FakeDockerClient()
    env = make_env().model_copy(update={"timeout_seconds": 900})

    run_tests("img:1", env, client, make_instance())

    assert ("timeout", "-k", "30", "900", "sh", "-c", "mvn -q test") in raw_exec_cmds(client)


def test_run_tests_deletes_old_reports_before_the_test_run() -> None:
    """The image still holds the warm-up's reports; a crashed run must not be graded by them."""
    client = FakeDockerClient()

    run_tests("img:1", make_env(), client, make_instance())

    cmds = exec_cmds(client)
    clear = next(i for i, cmd in enumerate(cmds) if "-delete" in cmd[-1])
    assert "pqcbench-junit-report.xml" in cmds[clear][-1]
    assert clear < cmds.index(("sh", "-c", "mvn -q test")) < cmds.index(COLLECT_CMD)


@pytest.mark.parametrize("exit_code", [124, 137])
def test_run_tests_raises_when_the_test_run_reaches_the_time_limit(
    monkeypatch: pytest.MonkeyPatch, exit_code: int
) -> None:
    monkeypatch.setattr(runner.time, "monotonic", _Clock(step=10_000))
    client = FakeDockerClient()
    client.exec_responses[("sh", "-c", "mvn -q test")] = ExecResult(exit_code, "")

    with pytest.raises(TestRunTimeout, match="1800s"):
        run_tests("img:1", make_env(), client, make_instance())
    assert len([call for call in client.calls if call[0] == "remove_container"]) == 1


def test_run_tests_does_not_call_a_quick_kill_a_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exit 137 well within the limit is a killed test process (e.g. OOM), not the limit."""
    monkeypatch.setattr(runner.time, "monotonic", _Clock(step=1))
    client = FakeDockerClient()
    client.exec_responses[("sh", "-c", "mvn -q test")] = ExecResult(137, "Killed")
    client.exec_responses[COLLECT_CMD] = ExecResult(0, "<xml/>")

    assert run_tests("img:1", make_env(), client, make_instance()) == "<xml/>"


def test_dind_volume_lock_lets_one_container_at_a_time_use_the_volume(
    tmp_path, monkeypatch
) -> None:
    """Two scorings of one docker_in_docker instance must not run dockerd on the same volume
    at once (containerd's metadata db lock makes the second fail)."""
    monkeypatch.setattr(runner.tempfile, "gettempdir", lambda: str(tmp_path))
    instance, env = make_instance(), make_dind_env()
    inside, overlap = [0], [False]
    gate = threading.Lock()

    def hold() -> None:
        with runner.dind_volume_lock(instance, env):
            with gate:
                inside[0] += 1
                overlap[0] |= inside[0] > 1
            time.sleep(0.05)
            with gate:
                inside[0] -= 1

    threads = [threading.Thread(target=hold) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not overlap[0]
    assert list((tmp_path / "pqcbench-dind-locks").iterdir())


def test_dind_volume_lock_is_a_no_op_without_docker_in_docker(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(runner.tempfile, "gettempdir", lambda: str(tmp_path))
    with runner.dind_volume_lock(make_instance(), make_env()):
        pass
    assert not (tmp_path / "pqcbench-dind-locks").exists()
