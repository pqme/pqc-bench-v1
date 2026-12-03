"""Shared fixtures for `test_docker_runner_prepare.py`/`test_docker_runner_run_tests.py` —
split out so both files build the same `Environment`/`Instance` and read the same fake-client
call log, against a fake `DockerClient` (no real Docker daemon needed)."""

from __future__ import annotations

from typing import cast

from pydantic import HttpUrl

from pqcbench.schema import Environment, Instance, MigrationBucket
from tests.docker_fakes import FakeDockerClient, without_timeout

SHA_A = "a" * 40
SHA_B = "b" * 40
COLLECT_CMD = (
    "sh",
    "-c",
    "find . \\( -path '*surefire-reports*/TEST-*.xml' -o -path '*failsafe-reports*/TEST-*.xml' "
    "-o -name 'pqcbench-junit-report.xml' \\) -exec cat {} \\;",
)


def make_env(*, build_command: str | None = "mvn -q -DskipTests install") -> Environment:
    return Environment(
        id="java17-maven",
        description="Java 17 + Maven",
        base_image="maven:3.9-eclipse-temurin-17",
        build_command=build_command,
        test_command="mvn -q test",
        workdir="/workspace",
    )


def make_instance() -> Instance:
    return Instance(
        id="keycloak-df76eea1",
        repo_url=HttpUrl("https://github.com/keycloak/keycloak"),
        languages=["java"],
        base_commit=SHA_A,
        gold_commit=SHA_B,
        gold_patch_path="gold.patch",
        test_patch_path="test.patch",
        problem_statement="Add ML-KEM support.",
        bucket=MigrationBucket.ASSISTED,
        fail_to_pass=["x"],
    )


def make_dind_env() -> Environment:
    return Environment(
        id="jsch-maven",
        description="Java 17 + Maven, with a nested Docker daemon for Testcontainers.",
        base_image="maven:3.9-eclipse-temurin-17",
        build_command="mvn -q -DskipTests install",
        test_command="mvn -q verify",
        workdir="/workspace",
        docker_in_docker=True,
    )


def exec_cmds(client: FakeDockerClient) -> list[tuple[str, ...]]:
    """Every command run, without its `timeout` prefix (`without_timeout`)."""
    return [
        without_timeout(cast(tuple[str, ...], call[1][1]))
        for call in client.calls
        if call[0] == "exec_run"
    ]


def raw_exec_cmds(client: FakeDockerClient) -> list[tuple[str, ...]]:
    """Every command run, exactly as sent."""
    return [cast(tuple[str, ...], call[1][1]) for call in client.calls if call[0] == "exec_run"]


def run_container_calls(
    client: FakeDockerClient,
) -> list[tuple[str, bool, bool, dict[str, str] | None, str]]:
    return [cast(tuple, call[1]) for call in client.calls if call[0] == "run_container"]
