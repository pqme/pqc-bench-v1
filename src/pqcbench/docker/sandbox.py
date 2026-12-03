"""Generating the Docker sandbox an Inspect AI agent works in for one instance: the cached
`Environment` image (via `image.ensure_env_image`), with the instance's repo already cloned
and checked out at `base_commit` layered on top — so the agent can start editing right away
instead of spending tool calls setting up its own workspace.

This is a *separate* container from the one `docker/runner.py` uses to build/score a
submission: the agent's sandbox is for it to work in; scoring happens later, independently,
in a fresh harness-controlled container (`scorer/patch_scorer.py`) — the agent's own sandbox
is never reused for scoring, so it can't influence its own grade.
"""

from __future__ import annotations

import base64
from collections.abc import Sequence
from pathlib import Path

from pqcbench.docker.client import DockerClient
from pqcbench.docker.image import ensure_env_image
from pqcbench.schema import Environment, Instance

DOCKERFILE_NAME = "Dockerfile"
COMPOSE_FILENAME = "compose.yaml"
DEPENDENCY_PATCH_FILENAME = "dependency.patch"
PROVIDED_PATCH_FILENAME = "provided-{index}.patch"

# Name of the host env var `compose.yaml`'s `secrets:` block sources the clone credential
# from (see inspect_task.pqcbench, which sets it from `gh_cli.gh_auth_token()` once before
# building samples). Compose reads it from the environment of the `docker compose` process
# it launches, which inherits ours.
GITHUB_TOKEN_ENV_VAR = "PQCBENCH_GH_TOKEN"

_CLONE_WITH_OPTIONAL_AUTH = (
    "TOKEN=$(cat /run/secrets/github_token 2>/dev/null || true); "
    'if [ -n "$TOKEN" ]; then '
    'AUTH=$(printf %s "x-access-token:$TOKEN" | base64 -w0); '
    'git -c "http.extraheader=AUTHORIZATION: basic $AUTH" clone {repo_url} repo; '
    "else "
    "git clone {repo_url} repo; "
    "fi"
)


def render_agent_dockerfile(
    instance: Instance,
    env: Environment,
    env_image_tag: str,
    dependency_patch_text: str = "",
    provided_patch_texts: Sequence[str] = (),
) -> str:
    """A Dockerfile layering a repo checkout at `instance.base_commit` on top of the
    already-built/cached `env_image_tag`, with git history stripped down to a single
    orphan commit at that state.

    The stripping matters: a plain `git clone` pulls the *entire* real repo history —
    which, for base_commit being "right before the migration", almost always still
    contains the real migration commit (and everything after it) reachable from the
    default branch. Without this, an agent can trivially find and read the gold patch via
    `git log --all` / `git show <sha>`, defeating the whole oracle/agent separation this
    benchmark depends on. A single fresh commit keeps normal git functionality working
    (the scorer needs `git add`/`git diff` in this same sandbox to extract the agent's
    changes) with nothing upstream left to discover.

    The clone step optionally authenticates via a BuildKit secret mount (`--mount=type=
    secret,id=github_token`, populated by `compose.yaml`'s `secrets:` block — see
    `render_agent_compose`) so a private mirror repo (`mirror.py`'s `--private` default)
    can still be cloned. A BuildKit secret is deliberately used instead of embedding a
    token in a `RUN`/`ARG` instruction: unlike those, it's never written into the built
    image's layers or `docker history` metadata — this Dockerfile's *text* has no token in
    it either way, only a reference to where one might be mounted at build time. Falls back
    to a plain anonymous clone when the secret is empty (public repo, or no `gh` auth
    locally), so this works unchanged for every instance that doesn't need it.

    `dependency_patch_text`, if non-empty (`diff_split.extract_dependency_patch(gold_patch)`
    — the migration's dependency-manifest/lock hunks, never the rest of `gold_patch`), is
    applied right after checkout, before history is stripped — so it becomes part of the
    single "base" commit the agent sees, indistinguishable from the rest of its starting
    checkout. This is the one deliberate exception to gold_patch never reaching the agent's
    sandbox (see CLAUDE.md's oracle/agent separation convention): a dependency declaration
    is boilerplate, not the migration's actual logic, and the agent has no way to add it
    correctly *and* have it resolved before `run_container`'s network is cut off later
    (`render_agent_compose`'s `network_mode: none`) — without this, an instance whose fix
    requires a genuinely new dependency (e.g. rustls-rustls's `aws-lc-rs`) would be
    unsolvable by construction, since `build_command` only ever prefetches what's already
    declared in the manifest *before* this step runs. `scorer/patch_scorer.py` rejects any
    agent submission that touches these same files outright, and re-applies this same text
    server-side before scoring — see that module's docstring.

    `provided_patch_texts` is a component variant's starting state: the parent's whole gold
    patch, then the hole that stubs one component back out of it
    (`authoring.validate.read_provided_patch_texts`), applied in order right after checkout
    and before history is stripped, so the agent starts from a single "base" commit in which
    every other component is real and its own is a stub. The parent's gold patch contains the
    component's real implementation, so these are mounted from the build context with
    `RUN --mount=type=bind` instead of `COPY`ed: a `COPY` would leave the file in an image
    layer even after a later `rm`, while a bind mount never writes it into one. They are also
    applied only to the working tree, never committed, so nothing of them is left in `.git`.
    Empty for a whole-migration instance.

    Also runs `env.build_command` (and, best-effort, `env.test_command`) once here, at
    build time — the only point in this image's lifecycle where network is actually
    available (the finished image's *running* container gets `network_mode: none`, per
    `render_agent_compose`). Without this, the agent's first build attempt is the first
    time anything ever resolves this repo's Maven/npm/etc. dependencies, and it has no
    network to do that with. Caught via a live trial: Keycloak's root `.mvn/extensions.xml`
    registers `maven-build-cache-extension`, which Maven loads unconditionally regardless
    of which modules `-pl` scopes the actual build to, so even a `mvn -q -pl core install`
    failed outright with "Cannot access central ... in offline mode" until this warm-up
    existed. Mirrors `docker/runner.py::prepare_instance`'s identical warm-up-then-commit
    pattern for the scoring/gold checkpoints — same reasoning, applied to the agent's own
    sandbox image. `build_command` failing here is a real problem with the instance/
    environment and should fail the image build loudly, same as it does in
    `prepare_instance`; `test_command`'s outcome is discarded (`|| true`) since a failing
    suite at `base_commit` is normal, not an error — only its side effect (resolving
    test-tooling deps like Surefire's JUnit provider into the image) is wanted here.

    `git checkout -- . && git clean -fd` immediately afterward resets the working tree back
    to whatever `build_command` committed, discarding whatever this warm-up run itself
    wrote — most commonly a JUnit report file at the repo root (`pqcbench-junit-report.xml`,
    written directly there by every `test_command` that isn't Surefire's own directory
    convention: pytest's `--junitxml=`, gotestsum's `--junitfile`, Catch2's `--reporter
    junit --out`, cargo2junit's redirect). Without this, that file shows up as a spurious
    "new file" in every submission's `git diff --cached` extraction (`inspect_task.py`'s
    scorer step) regardless of what the agent actually did — confirmed against a real
    `pqcbench run`. `-fd`, not `-fdx`: plain `git clean` only removes untracked files not
    already covered by `.gitignore`, so a gitignored build output directory (`build/`,
    `target/`, ...) the agent will want to reuse without recompiling is left untouched;
    `-x` would delete it along with everything else ignored.

    `test_command` is embedded base64-encoded and run as `sh -c "<decoded>"` (see
    `_warmup_test_run`), never pasted into the `RUN` line verbatim. Pasting broke two ways:
    a command ending in `exit "$status"` (kage, orion) ended the subshell before `|| true`
    applied, so a nonzero test run failed the whole image build, and a multi-line command
    (openssl's Python heredoc) isn't a valid single Dockerfile instruction at all
    ("unterminated heredoc"), so that instance's sandbox never built.
    """
    repo_dir = f"{env.workdir}/repo"
    clone = _CLONE_WITH_OPTIONAL_AUTH.format(repo_url=instance.repo_url)
    build_step = f"RUN cd repo && {env.build_command}\n" if env.build_command else ""
    dependency_step = (
        f"COPY {DEPENDENCY_PATCH_FILENAME} /tmp/{DEPENDENCY_PATCH_FILENAME}\n"
        f"RUN cd repo && git apply /tmp/{DEPENDENCY_PATCH_FILENAME} "
        f"&& rm /tmp/{DEPENDENCY_PATCH_FILENAME}\n"
        if dependency_patch_text
        else ""
    )
    provided_steps = "".join(
        f"RUN --mount=type=bind,source={filename},target=/tmp/{filename} "
        f"cd repo && git apply /tmp/{filename}\n"
        for filename in (
            PROVIDED_PATCH_FILENAME.format(index=n) for n in range(1, len(provided_patch_texts) + 1)
        )
    )
    return (
        "# syntax=docker/dockerfile:1\n"
        f"FROM {env_image_tag}\n"
        f"RUN --mount=type=secret,id=github_token {clone} "
        f"&& cd repo && git checkout {instance.base_commit}\n"
        f"{dependency_step}"
        f"{provided_steps}"
        "RUN cd repo && rm -rf .git && git init -q "
        "&& git config user.email pqcbench@localhost && git config user.name pqcbench "
        f"&& printf '%s\\n' {_TEST_REPORT_EXCLUDES} >> .git/info/exclude "
        "&& git add -A && git commit -q -m base\n"
        f"{build_step}"
        f"RUN cd repo && ({_warmup_test_run(env.test_command)} || true) "
        "&& git checkout -- . && git clean -fd\n"
        f"WORKDIR {repo_dir}\n"
    )


def render_agent_compose() -> str:
    """The compose.yaml wrapping `render_agent_dockerfile`'s output — needed (instead of
    handing Inspect the bare Dockerfile, which it auto-wraps with no `secrets:` support of
    its own) so the BuildKit secret mount above actually has something to mount: a build
    secret sourced from `GITHUB_TOKEN_ENV_VAR` in the host environment. Mirrors the shape
    Inspect itself would auto-generate for a bare Dockerfile (see inspect_ai's
    `COMPOSE_DOCKERFILE_YAML`), plus the `secrets:` wiring."""
    return (
        "services:\n"
        "  default:\n"
        "    build:\n"
        '      context: "."\n'
        f'      dockerfile: "{DOCKERFILE_NAME}"\n'
        "      secrets:\n"
        "        - github_token\n"
        '    command: "tail -f /dev/null"\n'
        "    init: true\n"
        "    network_mode: none\n"
        "    stop_grace_period: 1s\n"
        "secrets:\n"
        "  github_token:\n"
        f"    environment: {GITHUB_TOKEN_ENV_VAR}\n"
    )


# Git-ignore patterns for every path `docker.runner.is_test_report_path` matches, written to
# the agent's `.git/info/exclude`: running the tests writes a report the harness would read
# as results, and scoring rejects a submission that includes one ('test_report_modified').
# Ignoring them keeps an ordinary test run out of the `git add -A` extraction; only a
# deliberate `git add -f` can still ship one. Not a tracked file, so it's not in the diff.
#
# `pqcbench-cargo-test.json` is not a report the harness reads: a Rust `test_command`
# writes it as the input to `cargo2junit`. It is ignored for the same reason (an ordinary
# test run must not put a file in the agent's diff; seen live in a rustls variant run).
_TEST_REPORT_EXCLUDES = " ".join(
    (
        "'pqcbench-junit-report.xml'",
        "'pqcbench-cargo-test.json'",
        "'*surefire-reports*/'",
        "'*failsafe-reports*/'",
    )
)


def _warmup_test_run(test_command: str) -> str:
    """`test_command` as a one-line shell command that runs it exactly the way
    `docker/runner.py` does for scoring (`sh -c <test_command>`), whatever it contains: an
    `exit` only ends the child shell, and newlines (heredocs) never reach Dockerfile
    syntax. `base64` is already required by `_CLONE_WITH_OPTIONAL_AUTH`."""
    encoded = base64.b64encode(test_command.encode()).decode()
    return f'sh -c "$(printf %s {encoded} | base64 -d)"'


def write_agent_sandbox_dockerfile(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    instance: Instance,
    env: Environment,
    client: DockerClient,
    output_dir: Path,
    dependency_patch_text: str = "",
    provided_patch_texts: Sequence[str] = (),
) -> Path:
    """Ensure `env`'s image is built/cached, then write `output_dir`'s Dockerfile (layering
    `instance`'s repo checkout on top of it) and its wrapping compose.yaml. Returns
    `output_dir / COMPOSE_FILENAME` — pass that as the sandbox's `config` (a *file* path;
    Inspect's docker sandbox provider reads a compose.yaml directly, but auto-wraps a bare
    Dockerfile path with its own template that has no `secrets:` support, silently
    discarding any compose.yaml written alongside it — so it must be this file, not the
    Dockerfile's). `dependency_patch_text`, if non-empty, is also written into `output_dir`
    (as `DEPENDENCY_PATCH_FILENAME`) so the Dockerfile's `COPY` instruction has something
    in its build context to read — see `render_agent_dockerfile`. `provided_patch_texts` are
    written there too (`PROVIDED_PATCH_FILENAME`), for the Dockerfile's bind mounts."""
    env_image_tag = ensure_env_image(env, client)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / DOCKERFILE_NAME).write_text(
        render_agent_dockerfile(
            instance, env, env_image_tag, dependency_patch_text, provided_patch_texts
        )
    )
    for number, patch_text in enumerate(provided_patch_texts, start=1):
        (output_dir / PROVIDED_PATCH_FILENAME.format(index=number)).write_text(
            patch_text, encoding="utf-8", newline="\n"
        )
    (output_dir / COMPOSE_FILENAME).write_text(render_agent_compose())
    if dependency_patch_text:
        # Docker COPY preserves host bytes; Git needs LF patch context on Linux.
        (output_dir / DEPENDENCY_PATCH_FILENAME).write_text(
            dependency_patch_text, encoding="utf-8", newline="\n"
        )
    return output_dir / COMPOSE_FILENAME
