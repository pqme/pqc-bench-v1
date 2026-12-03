"""Two-phase, network-isolated instance preparation and test execution.

**Phase 0 ("checkout", `ensure_base_checkout_image`)** — network enabled, cached: clone the
repo and check out `base_commit` once per (env, repo_url, base_commit), then commit and
reuse that image for every later call sharing the same instance+env — `discover_tests`'s
base and gold checkpoints, and every model's `score_patch` call, all start from it instead
of each redundantly re-cloning the same repo over the network (see `image.
base_checkout_image_tag`; todo.md item 8).

**Phase 1 ("prepare", `prepare_instance`)** — network enabled: starting from the cached
checkout image, apply `gold_patch` first when the gold checkpoint is being prepared, then
the held-out `test_patch` (gold-first, since a test_patch hunk can target a file gold_patch
itself creates — see `prepare_instance`'s own docstring), run `build_command`, then *warm
the test-tooling dependency cache* by running
`test_command` once and discarding its result, before committing the container's filesystem
into a fresh image. The warm-up step matters more than it looks: some test-runner
dependencies are resolved lazily by the `test` goal itself, not by an ordinary build — e.g.
Maven Surefire only resolves its JUnit provider (`surefire-junit4` etc.) when the `test`
goal actually starts, so `mvn install -DskipTests` alone leaves it unresolved. Without
warming it here, phase 2's network-*disabled* container would fail on that resolution
instead of running the tests.

**Phase 2 ("run_tests")** — network disabled: start a *new* container from that committed
image and run `test_command` for real. A patched repo genuinely can't reach the network
while its tests run, regardless of what the build step needed — network mode is fixed at
container creation, so this has to be a separate container, not a toggle on the same one.
"""

from __future__ import annotations

import base64
import contextlib
import fcntl
import logging
import re
import tempfile
import time
import uuid
from collections.abc import Iterator, Sequence
from pathlib import Path, PurePosixPath

from pqcbench.docker.client import DockerClient, ExecResult
from pqcbench.docker.embedded_restore import (
    STEP,
    drop_test_module_changes,
    read_starting_files,
    restore_test_items_in_container,
    scan_test_module_files,
    touches_restorable_source,
)
from pqcbench.docker.image import base_checkout_image_tag, dind_volume_name, ensure_env_image
from pqcbench.docker.registry import try_pull_before_build
from pqcbench.embedded_tests import EmbeddedTestRestore, RestoreError
from pqcbench.schema import Environment, Instance

logger = logging.getLogger(__name__)

_GOLD_PATCH_FILENAME = "__pqcbench_gold.patch"
_TEST_PATCH_FILENAME = "__pqcbench_test.patch"
_DEPENDENCY_PATCH_FILENAME = "__pqcbench_dependency.patch"
_PROVIDED_PATCH_FILENAME = "__pqcbench_provided_{index}.patch"
# `prepare_instance(offline_patch=True)`'s build of the starting tree, before the submission.
STARTING_BUILD_STEP = "build starting tree"

# Collects every test-report XML under the repo (any module/nesting depth) so
# `surefire.parse_surefire_reports` can turn them into per-test pass/fail. Three report-file
# conventions so far: Maven Surefire's one-file-per-class layout under `*surefire-reports*/`
# (unit tests, `mvn test`), Maven Failsafe's identical XML format under `*failsafe-reports*/`
# (integration tests, `*IT.java`, only run by `mvn verify`), and a single
# `pqcbench-junit-report.xml` an Environment's test_command writes itself for frameworks
# (e.g. pytest via `--junitxml=`) that don't have a Surefire-style directory convention of
# their own. The glob matches the directory name as a *substring*, not an exact
# "surefire-reports"/"failsafe-reports" — confirmed against a real build that a pom can
# reconfigure `<reportsDirectory>` per execution (e.g. mina-sshd's sshd-core module runs
# multiple surefire executions into `surefire-reports-nio2`/`surefire-reports-jce`, never
# the literal `surefire-reports` directory); an exact match would silently collect zero
# results for a repo like that, with discover-tests reporting empty fail_to_pass/none_to_pass
# instead of erroring.
_COLLECT_TEST_REPORTS_CMD = (
    "find . \\( -path '*surefire-reports*/TEST-*.xml' -o -path '*failsafe-reports*/TEST-*.xml' "
    "-o -name 'pqcbench-junit-report.xml' \\) -exec cat {} \\;"
)


# Deletes every file `_COLLECT_TEST_REPORTS_CMD` would read, run right before the scored
# (network-disabled) test run. The committed image still holds the reports the network-enabled
# warm-up wrote, and most test commands don't delete their own first: if the scored run then
# crashed before writing any (a killed JVM, a test binary that doesn't link), the collector
# would read the warm-up's instead and grade a run that never happened.
_CLEAR_TEST_REPORTS_CMD = (
    "find . \\( -path '*surefire-reports*/TEST-*.xml' -o -path '*failsafe-reports*/TEST-*.xml' "
    "-o -name 'pqcbench-junit-report.xml' \\) -type f -delete"
)

# Build, warm-up and test commands run under coreutils `timeout` with the environment's
# `timeout_seconds`. `timeout` sends SIGTERM at the limit and SIGKILL this much later if the
# command is still running; it then exits 124 (stopped) or 137 (killed).
_TIMEOUT_KILL_GRACE_SECONDS = 30
_TIMEOUT_EXIT_CODES = (124, 137)


def _timed_command(env: Environment, command: str) -> list[str]:
    """`command` as an exec argv, run by `sh -c` under `env.timeout_seconds`."""
    return [
        "timeout",
        "-k",
        str(_TIMEOUT_KILL_GRACE_SECONDS),
        str(env.timeout_seconds),
        "sh",
        "-c",
        command,
    ]


def _timed_out(result: ExecResult, started: float, timeout_seconds: int) -> bool:
    """Whether a `_timed_command` run was stopped by its time limit. The exit code alone is
    ambiguous (a test process killed by the OOM killer also exits 137), so the elapsed time
    has to have reached the limit as well."""
    return result.exit_code in _TIMEOUT_EXIT_CODES and time.monotonic() - started >= timeout_seconds


class TestRunTimeout(RuntimeError):
    """The scored test run hit the environment's `timeout_seconds` and was stopped. Raised by
    `run_tests` instead of returning reports: the tests didn't finish, so whatever reports
    exist are not a result. The scorer turns it into the `tests_timed_out` rejection (a
    submission that hangs is wrong, not a harness error to retry); discovery lets it
    propagate, since the gold checkpoint must finish within the limit."""

    __test__ = False  # not a pytest test class, despite the name

    def __init__(self, timeout_seconds: int, output: str) -> None:
        super().__init__(f"test run timed out after {timeout_seconds}s")
        self.timeout_seconds = timeout_seconds
        self.output = output


def is_test_report_path(path: str) -> bool:
    """Whether `path` (repo-relative) is a file `_COLLECT_TEST_REPORTS_CMD` would read as a
    test report. Kept next to that command so the two match. Scoring rejects a submission
    that includes one (`scorer.patch_scorer`, 'test_report_modified'): a report shipped in
    the patch would otherwise be read as the scoring run's results whenever the real test
    run doesn't overwrite it. The agent's sandbox git-ignores these paths
    (`docker.sandbox`), so an agent that merely runs the tests doesn't ship one by
    accident (seen live before that: gemini-3.8-flash's diff included
    `pqcbench-junit-report.xml`)."""
    parts = PurePosixPath(path).parts
    if not parts:
        return False
    name = parts[-1]
    if name == "pqcbench-junit-report.xml":
        return True
    return (
        name.startswith("TEST-")
        and name.endswith(".xml")
        and any("surefire-reports" in part or "failsafe-reports" in part for part in parts[:-1])
    )


def unique_image_tag(repository: str) -> str:
    """`repository` tagged with a fresh random tag, for a per-call image that
    `prepare_instance` commits and the caller removes. Never a fixed tag such as `:latest`:
    a campaign scores several models' patches for the same instance at the same time, and
    with one shared tag a second commit retags it, so the first attempt's tests run
    against the other patch and one removal deletes the image the other is still using."""
    return f"{repository}:{uuid.uuid4().hex[:16]}"


def _repo_dir(env: Environment) -> str:
    return f"{env.workdir}/repo"


_DIND_DATA_ROOT = "/var/lib/docker"
# Backgrounds `dockerd` against the volume-backed data root, then polls (up to 30s per
# attempt) until its socket answers — needed at the start of *every* fresh container for a
# docker_in_docker env, since a committed image only carries the volume's cached image
# layers, never a live daemon process. See `Environment.docker_in_docker`'s docstring for
# why a volume, not the image-commit cache every other environment relies on: a nested
# dockerd's data root ends up on its own mount (confirmed empirically — even a plain
# `docker commit` after a clean shutdown produces an empty /var/lib/docker), invisible to
# `docker commit`/`diff`, which only walk the container's own overlay layer.
#
# Retries the whole start-and-wait sequence up to 3 times: nested dockerd's own managed
# containerd occasionally loses a startup race on its first attempt (observed live —
# "failed to start containerd: ... process with PID N is still running", a stale-pidfile
# false positive from containerd's own supervisor, not anything this harness controls) and
# reliably succeeds on a clean retry. `pkill`'s failure (nothing to kill on the first
# attempt) is swallowed with `|| true` since that's the expected case, not an error.
#
# Stale pidfiles are removed before every attempt: dockerd trusts containerd's pidfile if its
# PID is alive, and one can survive from a previous attempt or from an image committed while
# dockerd was running — then dockerd waits on an unrelated (or zombie) process instead of
# starting its own containerd, timing out every attempt. The log is appended per attempt
# (not overwritten) so a failure shows why the *first* attempt failed, not just the last.
_START_DOCKERD_CMD = (
    ": > /var/log/dockerd.log; "
    "for attempt in 1 2 3; do "
    "pkill dockerd >/dev/null 2>&1 || true; pkill containerd >/dev/null 2>&1 || true; sleep 1; "
    "rm -f /var/run/docker.pid /var/run/docker/containerd/containerd.pid; "
    'echo "--- dockerd start attempt $attempt ---" >> /var/log/dockerd.log; '
    f"dockerd --data-root {_DIND_DATA_ROOT} >> /var/log/dockerd.log 2>&1 & "
    "for i in $(seq 1 30); do docker info >/dev/null 2>&1 && exit 0; sleep 1; done; "
    "done; "
    "cat /var/log/dockerd.log; exit 1"
)


@contextlib.contextmanager
def dind_volume_lock(instance: Instance, env: Environment) -> Iterator[None]:
    """Hold an exclusive lock on the instance's docker_in_docker volume for as long as one
    container has it mounted (no-op for other environments).

    The volume is one per instance, and the nested `dockerd` keeps containerd's metadata
    database open under it: a second container started on the same volume waits on that
    database's lock and fails "timeout waiting for containerd to start". A campaign scores
    several models on one instance at once (first seen on mina-sshd), so the containers
    take turns. An `flock` on a file per volume covers threads and separate processes alike
    (each acquisition opens its own file description); the kernel drops it if the process
    dies."""
    if not env.docker_in_docker:
        yield
        return
    lock_dir = Path(tempfile.gettempdir()) / "pqcbench-dind-locks"
    lock_dir.mkdir(exist_ok=True)
    with open(lock_dir / f"{dind_volume_name(instance, env)}.lock", "w", encoding="utf-8") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def _dind_volumes(instance: Instance, env: Environment) -> dict[str, str] | None:
    if not env.docker_in_docker:
        return None
    return {dind_volume_name(instance, env): _DIND_DATA_ROOT}


def _ensure_dockerd_running(
    client: DockerClient,
    container_id: str,
    env: Environment,
    workdir: str,
    step_log: list[str] | None = None,
) -> None:
    if not env.docker_in_docker:
        return
    _run_or_raise(
        client,
        container_id,
        ["sh", "-c", _START_DOCKERD_CMD],
        workdir,
        "start dockerd",
        step_log=step_log,
    )


def clone_auth_args(token: str | None) -> list[str]:
    """`git`-global-option arguments authenticating the clone via an HTTP header, if a
    token is available — never via the URL itself, so a failed clone's error output (which
    git echoes back verbatim, unlike config values) can't leak it. `None` (no `gh` auth
    locally, or a public repo) clones anonymously, exactly as before."""
    if not token:
        return []
    header = base64.b64encode(f"x-access-token:{token}".encode()).decode()
    return ["-c", f"http.extraheader=AUTHORIZATION: basic {header}"]


class HarnessStepError(RuntimeError):
    """A harness step's command exited non-zero. `step` names which one (`"clone"`,
    `"checkout"`, `"start dockerd"`, `"apply dependency_patch"`, `"apply gold_patch"`,
    `"apply test_patch"`, `"build"`), so a caller can tell a submission's own failure (its
    patch didn't apply or build) apart from a harness/infrastructure one (the clone failed)
    without parsing the message. Still a `RuntimeError`, so existing callers that only care
    *that* preparation failed (`discover_tests`' base checkpoint) are unaffected."""

    def __init__(self, step: str, exit_code: int, output: str) -> None:
        super().__init__(f"{step} failed (exit {exit_code}): {output}")
        self.step = step
        self.exit_code = exit_code
        self.output = output


def _record_step(step_log: list[str] | None, step: str, cmd: list[str], result: ExecResult) -> None:
    """Append one step's command, exit code and full output to `step_log`, if the caller
    asked for one. `scorer.patch_scorer` writes the result next to the saved agent patch,
    so a `tests_failed`/`tests_not_run` outcome has the real build/test output to look at
    (`Score.explanation` only carries a failing step's output)."""
    if step_log is not None:
        step_log.append(f"$ [{step}] {' '.join(cmd)}\n[exit {result.exit_code}]\n{result.output}")


def _record_text(step_log: list[str] | None, step: str, text: str) -> None:
    """Append a harness step that ran no command (its outcome only) to `step_log`."""
    if step_log is not None:
        step_log.append(f"[{step}]\n{text}")


def _run_or_raise(  # pylint: disable=too-many-arguments
    client: DockerClient,
    container_id: str,
    cmd: list[str],
    workdir: str,
    step: str,
    *,
    step_log: list[str] | None = None,
) -> ExecResult:
    result = client.exec_run(container_id, cmd, workdir=workdir)
    _record_step(step_log, step, cmd, result)
    if result.exit_code != 0:
        raise HarnessStepError(step, result.exit_code, result.output)
    return result


# Output of a build step that failed while fetching dependencies (network blip, mirror
# hiccup, Gradle's intermittent "Dependency verification failed" on a half-downloaded pom).
# A compile error or a patch that doesn't build never matches, so retrying on these only
# costs time when the failure really was a download.
_TRANSIENT_BUILD_ERROR = re.compile(
    r"Dependency verification failed|Could not (?:GET|HEAD|resolve|download)|"
    r"Connection (?:reset|timed out|refused)|Read timed out|Connect timed out|"
    r"Temporary failure in name resolution|Could not resolve host|"
    r"failed to download|unexpected end of file|Premature end of Content-Length|"
    r"TLS handshake timeout|HTTP (?:status )?(?:429|500|502|503|504)|"
    r"returned a? ?(?:429|500|502|503|504)|Received fatal alert",
    re.IGNORECASE,
)
BUILD_RETRIES = 2
BUILD_RETRY_DELAY_SECONDS = 5.0


def _run_build(  # pylint: disable=too-many-arguments
    client: DockerClient,
    container_id: str,
    cmd: list[str],
    workdir: str,
    *,
    step_log: list[str] | None = None,
    retries: int = BUILD_RETRIES,
    delay: float = BUILD_RETRY_DELAY_SECONDS,
    timeout_seconds: int | None = None,
) -> ExecResult:
    """Run the build step, retrying up to `retries` times, only when it failed with a
    dependency-download error (`_TRANSIENT_BUILD_ERROR`). Every attempt is recorded in
    `step_log`; a failure that isn't transient raises on the first attempt. `timeout_seconds`
    is the limit `cmd` runs under (`_timed_command`), if any: a build stopped by it raises at
    once, never retried, with the timeout named in the error."""
    attempt = 0
    while True:
        started = time.monotonic()
        result = client.exec_run(container_id, cmd, workdir=workdir)
        _record_step(step_log, "build" if attempt == 0 else f"build (retry {attempt})", cmd, result)
        if result.exit_code == 0:
            return result
        if timeout_seconds is not None and _timed_out(result, started, timeout_seconds):
            raise HarnessStepError(
                "build", result.exit_code, f"timed out after {timeout_seconds}s\n{result.output}"
            )
        if attempt >= retries or not _TRANSIENT_BUILD_ERROR.search(result.output or ""):
            raise HarnessStepError("build", result.exit_code, result.output)
        attempt += 1
        logger.warning("build failed on a download error, retrying (%d/%d)", attempt, retries)
        time.sleep(delay)


def ensure_base_checkout_image(  # pylint: disable=too-many-arguments
    instance: Instance,
    env: Environment,
    client: DockerClient,
    github_token: str | None = None,
    *,
    registry_namespace: str | None = None,
) -> str:
    """Return a cached image with `instance`'s repo already cloned and checked out at
    `base_commit` — the one clone+checkout every downstream step for this instance (the
    base-checkpoint test run, the gold-checkpoint test run in `discover_tests`, and every
    model's scored patch in `score_patch`) would otherwise redundantly repeat over the
    network. Built once per (env, repo_url, base_commit) — see `image.
    base_checkout_image_tag` — and, like `image.ensure_env_image`, never removed by this
    module; only the final per-patch images `prepare_instance` commits on top of it get
    cleaned up after use, since those genuinely differ per patch.

    If not already cached locally, tries pulling from the registry first — same
    `registry_namespace`/`registry.resolve_default_namespace()` fallback as
    `image.ensure_env_image`, see its docstring — before falling back to the real
    clone+checkout below."""
    tag = base_checkout_image_tag(instance, env)
    if client.image_exists(tag):
        return tag
    if try_pull_before_build(client, tag, registry_namespace):
        logger.info("[%s] pulled checkout image %s from registry", instance.id, tag)
        return tag

    env_image = ensure_env_image(env, client)
    logger.info(
        "[%s] cloning %s at %s into %s",
        instance.id,
        instance.repo_url,
        instance.base_commit[:12],
        tag,
    )
    container_id = client.run_container(env_image, network_disabled=False)
    try:
        _run_or_raise(
            client,
            container_id,
            ["git", *clone_auth_args(github_token), "clone", str(instance.repo_url), "repo"],
            env.workdir,
            "clone",
        )
        _run_or_raise(
            client,
            container_id,
            ["git", "checkout", instance.base_commit],
            _repo_dir(env),
            "checkout",
        )
        client.commit(container_id, tag)
    finally:
        client.remove_container(container_id)
    return tag


def _apply_provided_patches(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    client: DockerClient,
    container_id: str,
    repo_dir: str,
    patch_texts: Sequence[str],
    instance_id: str,
    step_log: list[str] | None,
) -> None:
    """`git apply` each of `patch_texts` in order, each as its own step: a later patch (the
    hole) is written against the tree the earlier one (the parent's gold patch) produces."""
    for number, patch_text in enumerate(patch_texts, start=1):
        logger.info("[%s] applying provided patch %d", instance_id, number)
        filename = _PROVIDED_PATCH_FILENAME.format(index=number)
        client.put_text_file(container_id, repo_dir, filename, patch_text)
        _run_or_raise(
            client,
            container_id,
            ["git", "apply", filename],
            repo_dir,
            f"apply provided_patch {number}",
            step_log=step_log,
        )


def _apply_gold_slot(
    client: DockerClient,
    container_id: str,
    repo_dir: str,
    patch_text: str,
    step_log: list[str] | None,
) -> list[EmbeddedTestRestore]:
    """Apply the gold (discovery) or submitted (scoring) patch, then put back the starting
    test items inside the source files it changed (`docker.embedded_restore`), so the tests
    that run are the ones the instance starts from. A restore failure is the harness's,
    never the patch's: it raises a `HarnessStepError` no caller maps to a rejection."""
    try:
        whole_files: list[EmbeddedTestRestore] = []
        if touches_restorable_source(patch_text):
            test_modules = scan_test_module_files(client, container_id, repo_dir)
            patch_text, whole_files = drop_test_module_changes(patch_text, test_modules)
        starting = read_starting_files(client, container_id, repo_dir, patch_text)
    except RestoreError as exc:
        raise HarnessStepError(STEP, 1, str(exc)) from exc
    if patch_text.strip() or not whole_files:
        client.put_text_file(container_id, repo_dir, _GOLD_PATCH_FILENAME, patch_text)
        _run_or_raise(
            client,
            container_id,
            ["git", "apply", _GOLD_PATCH_FILENAME],
            repo_dir,
            "apply gold_patch",
            step_log=step_log,
        )
    try:
        restores = whole_files + restore_test_items_in_container(
            client, container_id, repo_dir, starting
        )
    except RestoreError as exc:
        raise HarnessStepError(STEP, 1, str(exc)) from exc
    if restores:
        _record_text(step_log, STEP, "\n".join(r.model_dump_json() for r in restores))
    return restores


def _apply_starting_patches(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    client: DockerClient,
    container_id: str,
    repo_dir: str,
    instance: Instance,
    dependency_patch_text: str,
    provided_patch_texts: Sequence[str],
    step_log: list[str] | None,
) -> None:
    """The dependency patch, then the provided patches: the tree the agent started from."""
    if dependency_patch_text:
        logger.info("[%s] applying dependency patch", instance.id)
        client.put_text_file(
            container_id, repo_dir, _DEPENDENCY_PATCH_FILENAME, dependency_patch_text
        )
        _run_or_raise(
            client,
            container_id,
            ["git", "apply", _DEPENDENCY_PATCH_FILENAME],
            repo_dir,
            "apply dependency_patch",
            step_log=step_log,
        )
    _apply_provided_patches(
        client, container_id, repo_dir, provided_patch_texts, instance.id, step_log
    )


def _apply_patch_and_tests(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    client: DockerClient,
    container_id: str,
    repo_dir: str,
    instance: Instance,
    gold_patch_text: str | None,
    test_patch_text: str,
    step_log: list[str] | None,
    embedded_restores: list[EmbeddedTestRestore] | None,
) -> None:
    """`gold_patch_text` (if given), then the held-out `test_patch_text`.

    Gold first: a test_patch hunk can target a file gold_patch itself creates, so its hunk
    offsets are only valid once gold_patch is applied. Applying test_patch alone
    (gold_patch_text=None) can, and is expected to, fail then; discover_tests tolerates that
    at the base checkpoint."""
    if gold_patch_text is not None:
        logger.info("[%s] applying gold/submitted patch", instance.id)
        restores = _apply_gold_slot(client, container_id, repo_dir, gold_patch_text, step_log)
        if embedded_restores is not None:
            embedded_restores.extend(restores)
    logger.info("[%s] applying test patch", instance.id)
    client.put_text_file(container_id, repo_dir, _TEST_PATCH_FILENAME, test_patch_text)
    _run_or_raise(
        client,
        container_id,
        ["git", "apply", _TEST_PATCH_FILENAME],
        repo_dir,
        "apply test_patch",
        step_log=step_log,
    )


def _build_if_configured(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    client: DockerClient,
    container_id: str,
    repo_dir: str,
    env: Environment,
    instance: Instance,
    step_log: list[str] | None,
    command: str | None = None,
) -> None:
    """Run `command` (default: `env.build_command`), if there is one."""
    command = command or env.build_command
    if command:
        logger.info("[%s] building: %s", instance.id, command)
        _run_build(
            client,
            container_id,
            _timed_command(env, command),
            repo_dir,
            step_log=step_log,
            timeout_seconds=env.timeout_seconds,
        )


def _warm_up(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    client: DockerClient,
    container_id: str,
    repo_dir: str,
    env: Environment,
    instance: Instance,
    step_log: list[str] | None,
) -> None:
    """One test run with the network on, its result ignored, so any test-tooling dependency
    the build didn't fetch is resolved into the image the offline run starts from. Under the
    same time limit, so code that hangs can't hang preparation."""
    logger.info("[%s] warm-up test run (result ignored)", instance.id)
    warmup_cmd = _timed_command(env, env.warmup_command or env.test_command)
    warmup = client.exec_run(container_id, warmup_cmd, workdir=repo_dir)
    _record_step(step_log, "warm-up test run (result ignored)", warmup_cmd, warmup)


def _container(  # pylint: disable=too-many-arguments
    client: DockerClient,
    image: str,
    instance: Instance,
    env: Environment,
    *,
    network_disabled: bool,
) -> str:
    return client.run_container(
        image,
        network_disabled=network_disabled,
        privileged=env.docker_in_docker,
        volumes=_dind_volumes(instance, env),
    )


def prepare_instance(  # pylint: disable=too-many-arguments,too-many-locals
    instance: Instance,
    env: Environment,
    client: DockerClient,
    *,
    gold_patch_text: str | None,
    test_patch_text: str,
    image_tag: str,
    github_token: str | None = None,
    dependency_patch_text: str = "",
    provided_patch_texts: Sequence[str] = (),
    step_log: list[str] | None = None,
    embedded_restores: list[EmbeddedTestRestore] | None = None,
    offline_patch: bool = False,
) -> str:
    """Apply `dependency_patch_text` (if non-empty), then each of `provided_patch_texts` in
    order, then `gold_patch_text` (if given), then `test_patch_text`, on top of the cached
    `base_commit` checkout (`ensure_base_checkout_image` — built once, reused for every call
    sharing this instance+env), build, and commit the result as `image_tag`. Returns
    `image_tag`.

    `offline_patch=False` (discovery, `check-contract`) does all of it in one container with
    the network on, then a warm-up test run. `offline_patch=True` (scoring) is the trusted
    order: with the network on, only the starting tree (dependency and provided patches, the
    tree the agent's own sandbox was built from) is built and warmed up, and committed; then,
    in a new container with the network off, `gold_patch_text` (the submission) and
    `test_patch_text` are applied and built. Code from the submission never runs with network
    access, and the warm-up never runs it, so nothing it does can be fetched, or left behind,
    before the graded run. Its build is offline exactly as in the agent's sandbox, which has
    no network once built (`docker/sandbox.py`).

    Dependency-first, then gold, then test: a `test_patch` hunk can target a file
    `gold_patch` itself creates, so its hunk offsets are only valid once `gold_patch` has
    already been applied; applying `test_patch` alone against `base_commit` (the
    `gold_patch_text=None` case) is expected to fail in that case, and `discover_tests`
    tolerates that at the base checkpoint.

    `gold_patch_text=None` prepares the "base" checkpoint (test_patch only, no fix) used to
    discover which tests currently fail; passing it prepares the "gold" checkpoint used to
    confirm which of those now pass.

    `dependency_patch_text` is `diff_split.extract_dependency_patch(gold_patch)` — the real
    `gold_patch`'s dependency-manifest/lock hunks, applied here on the caller's behalf
    regardless of what `gold_patch_text` itself is. `discover_tests`/`check_contract` never
    pass it (default `""`, a no-op): they already apply the real, full `gold_patch` as
    `gold_patch_text`, which naturally includes these hunks — passing it again would double
    -apply and fail. Only `scorer.patch_scorer.score_patch` passes it: there,
    `gold_patch_text` is the *agent's own* patch, which is rejected outright if it touches
    a dependency file (see that module), so the dependency change has to land some other
    way for the build to actually succeed. Applied first (even before `gold_patch_text`)
    since it mirrors what `docker/sandbox.py` already baked into the agent's own sandbox
    checkout before it ever started working.

    `provided_patch_texts` is what a component variant starts from: the parent's full gold
    patch, then the hole that stubs one component back out of it
    (`authoring.validate.read_provided_patch_texts`). Each is applied with its own `git
    apply`, in order, since the hole is written against the tree the gold patch produces. The
    variant's agent patch (scoring) or nothing (the stubbed discovery checkpoint) goes in
    `gold_patch_text` on top, so the agent's diff is relative to the stubbed tree it was
    given. A failure here is a harness failure (step "apply provided_patch N"), never a
    rejection of the submission: the provided patches never depend on it. Empty (the
    default) for a whole-migration instance.

    `github_token`, if given, authenticates the clone (see `clone_auth_args`) — needed for
    a private mirror repo (`mirror.py`'s `--private` default). A plain parameter rather than
    fetched here, so this module's decision logic stays a pure function of its arguments,
    unit-testable against a fake `DockerClient`.

    `step_log`, if given, collects each step's command and output (`_record_step`).
    """
    checkout_image = ensure_base_checkout_image(instance, env, client, github_token)
    if env.docker_in_docker and not client.volume_exists(dind_volume_name(instance, env)):
        client.create_volume(dind_volume_name(instance, env))
    repo_dir = _repo_dir(env)
    with dind_volume_lock(instance, env):
        if not offline_patch:
            container_id = _container(client, checkout_image, instance, env, network_disabled=False)
            try:
                _ensure_dockerd_running(client, container_id, env, repo_dir, step_log)
                _apply_starting_patches(
                    client,
                    container_id,
                    repo_dir,
                    instance,
                    dependency_patch_text,
                    provided_patch_texts,
                    step_log,
                )
                _apply_patch_and_tests(
                    client,
                    container_id,
                    repo_dir,
                    instance,
                    gold_patch_text,
                    test_patch_text,
                    step_log,
                    embedded_restores,
                )
                _build_if_configured(client, container_id, repo_dir, env, instance, step_log)
                _warm_up(client, container_id, repo_dir, env, instance, step_log)
                client.commit(container_id, image_tag)
            finally:
                client.remove_container(container_id)
            return image_tag

        starting_image = f"{image_tag}-starting"
        container_id = _container(client, checkout_image, instance, env, network_disabled=False)
        try:
            _ensure_dockerd_running(client, container_id, env, repo_dir, step_log)
            _apply_starting_patches(
                client,
                container_id,
                repo_dir,
                instance,
                dependency_patch_text,
                provided_patch_texts,
                step_log,
            )
            try:
                _build_if_configured(client, container_id, repo_dir, env, instance, step_log)
                if env.rebuild_command:
                    # Once with the network on, so what it needs is in place offline.
                    _build_if_configured(
                        client, container_id, repo_dir, env, instance, step_log, env.rebuild_command
                    )
            except HarnessStepError as exc:
                # The starting tree is the harness's, not the submission's: never a rejection.
                raise HarnessStepError(STARTING_BUILD_STEP, exc.exit_code, exc.output) from exc
            _warm_up(client, container_id, repo_dir, env, instance, step_log)
            client.commit(container_id, starting_image)
        finally:
            client.remove_container(container_id)
        try:
            container_id = _container(client, starting_image, instance, env, network_disabled=True)
            try:
                _ensure_dockerd_running(client, container_id, env, repo_dir, step_log)
                _apply_patch_and_tests(
                    client,
                    container_id,
                    repo_dir,
                    instance,
                    gold_patch_text,
                    test_patch_text,
                    step_log,
                    embedded_restores,
                )
                _build_if_configured(
                    client, container_id, repo_dir, env, instance, step_log, env.rebuild_command
                )
                client.commit(container_id, image_tag)
            finally:
                client.remove_container(container_id)
        finally:
            client.remove_image(starting_image)
    return image_tag


def _test_command(env: Environment, test_ids: Sequence[str] | None) -> str:
    if test_ids and "{test_ids}" in env.test_command:
        return env.test_command.format(test_ids=",".join(test_ids))
    return env.test_command


def run_tests(  # pylint: disable=too-many-arguments
    image_tag: str,
    env: Environment,
    client: DockerClient,
    instance: Instance,
    test_ids: Sequence[str] | None = None,
    *,
    step_log: list[str] | None = None,
) -> str:
    """Run `env.test_command` in a fresh, network-disabled container from `image_tag`, then
    collect and return the concatenated Surefire XML reports it produced (empty string if
    none). The test command's own exit code is intentionally not checked here — a failing
    test suite is exactly the "before" case discovery expects, not an error. Every report
    already in the image (the warm-up's) is deleted first (`_CLEAR_TEST_REPORTS_CMD`), so
    what is returned was written by this run. The run is limited to `env.timeout_seconds`;
    reaching it raises `TestRunTimeout`.

    `test_ids`, if given, scopes the run to just those tests — but only when
    `env.test_command` actually contains the `{test_ids}` placeholder; otherwise the full
    suite runs regardless (correct either way, just possibly slower).

    `instance` is only used to look up the docker_in_docker volume (see `Environment.
    docker_in_docker`) — the volume was already warmed by `prepare_instance`, this never
    creates it. `step_log`, if given, collects the test run's command and output
    (`_record_step`); the report XML itself is returned, not logged."""
    with dind_volume_lock(instance, env):
        container_id = client.run_container(
            image_tag,
            network_disabled=True,
            privileged=env.docker_in_docker,
            volumes=_dind_volumes(instance, env),
        )
        try:
            repo_dir = _repo_dir(env)
            _ensure_dockerd_running(client, container_id, env, repo_dir, step_log)
            logger.info(
                "[%s] running %s test(s), network disabled",
                instance.id,
                len(test_ids) if test_ids else "all",
            )
            _run_or_raise(
                client,
                container_id,
                ["sh", "-c", _CLEAR_TEST_REPORTS_CMD],
                repo_dir,
                "clear old test reports",
                step_log=step_log,
            )
            test_cmd = _timed_command(env, _test_command(env, test_ids))
            started = time.monotonic()
            test_run = client.exec_run(container_id, test_cmd, workdir=repo_dir)
            _record_step(step_log, "test run (network disabled)", test_cmd, test_run)
            if _timed_out(test_run, started, env.timeout_seconds):
                raise TestRunTimeout(env.timeout_seconds, test_run.output)
            collected = client.exec_run(
                container_id, ["sh", "-c", _COLLECT_TEST_REPORTS_CMD], workdir=repo_dir
            )
            return collected.output
        finally:
            client.remove_container(container_id)
