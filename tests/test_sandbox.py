"""Unit tests for the agent's sandbox Dockerfile generation, against a fake DockerClient."""

from __future__ import annotations

import base64
import re
from pathlib import Path

from pydantic import HttpUrl

from pqcbench.docker.sandbox import (
    COMPOSE_FILENAME,
    DEPENDENCY_PATCH_FILENAME,
    DOCKERFILE_NAME,
    GITHUB_TOKEN_ENV_VAR,
    render_agent_compose,
    render_agent_dockerfile,
    write_agent_sandbox_dockerfile,
)
from pqcbench.schema import Environment, Instance, MigrationBucket
from tests.docker_fakes import FakeDockerClient

_SHA_A = "a" * 40
_SHA_B = "b" * 40


def _env() -> Environment:
    return Environment(
        id="java17-maven",
        description="Java 17 + Maven",
        base_image="maven:3.9-eclipse-temurin-17",
        build_command="mvn -q install",
        test_command="mvn -q test",
        workdir="/workspace",
    )


def _instance() -> Instance:
    return Instance(
        id="keycloak-df76eea1",
        repo_url=HttpUrl("https://github.com/keycloak/keycloak"),
        languages=["java"],
        base_commit=_SHA_A,
        gold_commit=_SHA_B,
        gold_patch_path="gold.patch",
        test_patch_path="test.patch",
        problem_statement="Add ML-KEM support.",
        bucket=MigrationBucket.ASSISTED,
        fail_to_pass=["x"],
    )


def test_render_agent_dockerfile_layers_on_env_image() -> None:
    dockerfile = render_agent_dockerfile(_instance(), _env(), "pqcbench-env-java17-maven:abc123")

    assert dockerfile.startswith("# syntax=docker/dockerfile:1\n")
    assert "FROM pqcbench-env-java17-maven:abc123\n" in dockerfile
    assert "git clone https://github.com/keycloak/keycloak repo" in dockerfile
    assert f"git checkout {_SHA_A}" in dockerfile
    assert "WORKDIR /workspace/repo" in dockerfile


def test_render_agent_dockerfile_clone_uses_optional_secret_mount() -> None:
    # The clone must never embed a credential directly in a RUN/ARG instruction (that
    # would be permanently recorded in the image's layer history) — only reference a
    # BuildKit secret mount, and fall back to an anonymous clone when it's empty.
    dockerfile = render_agent_dockerfile(_instance(), _env(), "pqcbench-env-java17-maven:abc123")

    assert "--mount=type=secret,id=github_token" in dockerfile
    assert "/run/secrets/github_token" in dockerfile
    assert "x-access-token" not in dockerfile.split("RUN --mount")[0]


def test_render_agent_compose_wires_secret_from_env_var() -> None:
    compose = render_agent_compose()

    assert f'dockerfile: "{DOCKERFILE_NAME}"' in compose
    assert "- github_token" in compose
    assert f"environment: {GITHUB_TOKEN_ENV_VAR}" in compose


def test_render_agent_dockerfile_strips_git_history() -> None:
    # The real gold commit (and everything after it) is otherwise reachable via `git log
    # --all`/`git show` in a plain clone — history must be replaced with a single orphan
    # commit so the agent can't discover it, while `git add`/`git diff` still work for
    # scoring's later extraction step.
    dockerfile = render_agent_dockerfile(_instance(), _env(), "pqcbench-env-java17-maven:abc123")

    assert "rm -rf .git" in dockerfile
    assert "git init" in dockerfile
    assert "git commit" in dockerfile
    # The history-stripping step must run after checkout, not before.
    assert dockerfile.index("git checkout") < dockerfile.index("rm -rf .git")


def test_render_agent_dockerfile_warms_build_and_test_commands() -> None:
    # Network is only available at build time (the running container gets network_mode:
    # none) — so build/test dependency resolution has to happen here, or the agent's first
    # attempt at either is the first time anything ever resolves them, offline.
    dockerfile = render_agent_dockerfile(_instance(), _env(), "pqcbench-env-java17-maven:abc123")

    assert "RUN cd repo && mvn -q install\n" in dockerfile
    assert _warmup_line(dockerfile).endswith("|| true) && git checkout -- . && git clean -fd")
    assert _warmup_test_command(dockerfile) == "mvn -q test"
    # Order: checkout -> strip history -> warm build -> warm test -> WORKDIR. A failing
    # build_command must fail the image build (a real problem); test_command's outcome is
    # discarded (a failing suite at base_commit is normal), so only it gets `|| true`.
    assert (
        dockerfile.index("rm -rf .git")
        < dockerfile.index("RUN cd repo && mvn -q install")
        < dockerfile.index(_warmup_line(dockerfile))
        < dockerfile.index("WORKDIR")
    )


def test_render_agent_dockerfile_resets_working_tree_after_test_warmup() -> None:
    # The warm-up test_command run writes real output into the repo (e.g. a JUnit report
    # file at the repo root) that must never leak into the agent's later `git diff`
    # extraction as a spurious "new file" -- confirmed against a real build.
    dockerfile = render_agent_dockerfile(_instance(), _env(), "pqcbench-env-java17-maven:abc123")

    assert "git checkout -- . && git clean -fd" in dockerfile
    assert dockerfile.index("base64 -d") < dockerfile.index("git clean -fd")
    # Plain `git clean -fd`, never `-fdx` -- `-x` would also delete a gitignored build
    # output directory the agent wants to reuse without recompiling.
    assert "clean -fdx" not in dockerfile


def test_render_agent_dockerfile_omits_build_warmup_when_env_has_no_build_command() -> None:
    env = _env().model_copy(update={"build_command": None})
    dockerfile = render_agent_dockerfile(_instance(), env, "pqcbench-env-java17-maven:abc123")

    assert "mvn -q install" not in dockerfile
    assert _warmup_test_command(dockerfile) == "mvn -q test"


def test_write_agent_sandbox_dockerfile_builds_env_image_first(tmp_path: Path) -> None:
    client = FakeDockerClient()
    output_dir = tmp_path / "sandbox"

    result = write_agent_sandbox_dockerfile(_instance(), _env(), client, output_dir)

    assert result == output_dir / COMPOSE_FILENAME
    dockerfile_path = output_dir / DOCKERFILE_NAME
    assert dockerfile_path.is_file()
    assert "git clone" in dockerfile_path.read_text()
    assert result.is_file()
    assert [call for call in client.calls if call[0] == "build_image"]


def test_write_agent_sandbox_dockerfile_reuses_cached_env_image(tmp_path: Path) -> None:
    from pqcbench.docker.image import env_image_tag

    client = FakeDockerClient(existing_images={env_image_tag(_env())})

    write_agent_sandbox_dockerfile(_instance(), _env(), client, tmp_path / "sandbox")

    assert not [call for call in client.calls if call[0] == "build_image"]


def test_render_agent_dockerfile_applies_dependency_patch_before_stripping_history() -> None:
    dockerfile = render_agent_dockerfile(
        _instance(),
        _env(),
        "pqcbench-env-java17-maven:abc123",
        dependency_patch_text="diff --git a/pom.xml b/pom.xml\n",
    )

    assert f"COPY {DEPENDENCY_PATCH_FILENAME}" in dockerfile
    assert f"git apply /tmp/{DEPENDENCY_PATCH_FILENAME}" in dockerfile
    assert (
        dockerfile.index("git checkout")
        < dockerfile.index(f"git apply /tmp/{DEPENDENCY_PATCH_FILENAME}")
        < dockerfile.index("rm -rf .git")
    )


def test_render_agent_dockerfile_omits_dependency_step_when_no_dependency_patch() -> None:
    dockerfile = render_agent_dockerfile(_instance(), _env(), "pqcbench-env-java17-maven:abc123")

    assert "DEPENDENCY_PATCH" not in dockerfile
    assert DEPENDENCY_PATCH_FILENAME not in dockerfile


def test_write_agent_sandbox_dockerfile_writes_dependency_patch_file(tmp_path: Path) -> None:
    client = FakeDockerClient()
    output_dir = tmp_path / "sandbox"
    patch_text = (
        "diff --git a/Cargo.toml b/Cargo.toml\n"
        "--- a/Cargo.toml\n+++ b/Cargo.toml\n"
        '@@ -1 +1,2 @@\n # Unicode context: \u2016\n+rand = "0.9.0"\n'
    )

    write_agent_sandbox_dockerfile(
        _instance(),
        _env(),
        client,
        output_dir,
        dependency_patch_text=patch_text,
    )

    # read_text() normalizes CRLF, hiding Windows corruption of Docker COPY inputs.
    assert (output_dir / DEPENDENCY_PATCH_FILENAME).read_bytes() == patch_text.encode("utf-8")


def test_write_agent_sandbox_dockerfile_omits_dependency_patch_file_when_unset(
    tmp_path: Path,
) -> None:
    client = FakeDockerClient()
    output_dir = tmp_path / "sandbox"

    write_agent_sandbox_dockerfile(_instance(), _env(), client, output_dir)

    assert not (output_dir / DEPENDENCY_PATCH_FILENAME).exists()


def _warmup_line(dockerfile: str) -> str:
    [line] = [line for line in dockerfile.splitlines() if "base64 -d" in line]
    return line


def _warmup_test_command(dockerfile: str) -> str:
    match = re.search(r"printf %s (\S+) \| base64 -d", _warmup_line(dockerfile))
    assert match is not None
    return base64.b64decode(match.group(1)).decode()


def test_render_agent_dockerfile_warmup_survives_exit_in_test_command() -> None:
    # A test_command ending in `exit "$status"` (kage, orion) must not end the RUN's own
    # shell before `|| true`: it runs in a child `sh -c`, the same way runner.py runs it.
    command = 'status=0; mvn -q test || status=$?; exit "$status"'
    env = _env().model_copy(update={"test_command": command})
    dockerfile = render_agent_dockerfile(_instance(), env, "pqcbench-env-java17-maven:abc123")

    assert _warmup_test_command(dockerfile) == command
    assert 'exit "$status"' not in dockerfile
    assert 'sh -c "$(printf %s' in _warmup_line(dockerfile)


def test_render_agent_dockerfile_keeps_multiline_test_command_on_one_line() -> None:
    # A raw newline ends a Dockerfile instruction: openssl's heredoc test_command used to
    # make the whole Dockerfile unparseable ("unterminated heredoc").
    command = "python3 - <<'PY'\nprint('hi')\nPY"
    env = _env().model_copy(update={"test_command": command})
    dockerfile = render_agent_dockerfile(_instance(), env, "pqcbench-env-java17-maven:abc123")

    assert _warmup_test_command(dockerfile) == command
    assert "<<'PY'" not in dockerfile
    assert all(
        line.startswith(("#", "FROM ", "RUN ", "COPY ", "WORKDIR "))
        for line in dockerfile.splitlines()
    )


def test_render_agent_dockerfile_git_ignores_test_reports() -> None:
    # Running the tests writes a report the harness reads as results; scoring rejects a
    # submission that includes one, so an ordinary test run must not get staged.
    dockerfile = render_agent_dockerfile(_instance(), _env(), "pqcbench-env-java17-maven:abc123")

    assert (
        "printf '%s\\n' 'pqcbench-junit-report.xml' 'pqcbench-cargo-test.json' "
        "'*surefire-reports*/' '*failsafe-reports*/' "
        ">> .git/info/exclude" in dockerfile
    )
    assert dockerfile.index(".git/info/exclude") < dockerfile.index("git commit -q -m base")


def test_render_agent_dockerfile_has_no_provided_patch_steps_by_default() -> None:
    dockerfile = render_agent_dockerfile(_instance(), _env(), "pqcbench-env-java17-maven:abc123")
    assert "provided" not in dockerfile
    assert "type=bind" not in dockerfile


def test_render_agent_dockerfile_mounts_each_provided_patch_in_order_before_history_is_stripped() -> (
    None
):
    dockerfile = render_agent_dockerfile(
        _instance(), _env(), "pqcbench-env-java17-maven:abc123", provided_patch_texts=("A", "B")
    )

    assert (
        "RUN --mount=type=bind,source=provided-1.patch,target=/tmp/provided-1.patch "
        "cd repo && git apply /tmp/provided-1.patch\n"
    ) in dockerfile
    assert (
        "RUN --mount=type=bind,source=provided-2.patch,target=/tmp/provided-2.patch "
        "cd repo && git apply /tmp/provided-2.patch\n"
    ) in dockerfile
    checkout = dockerfile.index("git checkout")
    first = dockerfile.index("provided-1.patch")
    second = dockerfile.index("provided-2.patch")
    stripped = dockerfile.index("rm -rf .git")
    assert checkout < first < second < stripped
    # Never COPYed (a COPY leaves the file in an image layer), and never committed.
    assert "COPY provided" not in dockerfile
    assert "git add" not in dockerfile[first:second]


def test_write_agent_sandbox_dockerfile_writes_the_provided_patches_into_the_build_context(
    tmp_path: Path,
) -> None:
    compose = write_agent_sandbox_dockerfile(
        _instance(),
        _env(),
        FakeDockerClient(),
        tmp_path,
        provided_patch_texts=("PARENT GOLD\n", "HOLE\n"),
    )

    assert compose == tmp_path / COMPOSE_FILENAME
    assert (tmp_path / "provided-1.patch").read_text() == "PARENT GOLD\n"
    assert (tmp_path / "provided-2.patch").read_text() == "HOLE\n"
    assert not (tmp_path / DEPENDENCY_PATCH_FILENAME).exists()
