"""Turning `bench/instances/` into Inspect `Sample`s: system/user prompts and the
`Sample` itself, built from the harness's own knowledge of an instance's `Environment`
and budget rather than hand-typed per-instance facts. See `task.py` for the thin
orchestrator that wires this together with `scoring.py` into an Inspect `Task`."""

from __future__ import annotations

import re
from pathlib import Path

from inspect_ai.dataset import Sample
from inspect_ai.model import ChatMessageSystem, ChatMessageUser
from inspect_ai.util import SandboxEnvironmentSpec

from pqcbench.authoring.contract import format_contract_reference
from pqcbench.authoring.diff_split import (
    extract_dependency_manifest_patch,
    extract_dependency_patch,
)
from pqcbench.authoring.validate import (
    instance_dependency_patch,
    read_provided_patch_texts,
    read_scope_paths,
    read_test_patch_text,
)
from pqcbench.schema import Environment, Instance


def _system_prompt(env: Environment) -> str:
    """The agent's system prompt, built from what the harness actually knows about this
    run's `Environment` rather than hand-typed per-instance facts (a hardcoded claim like
    "python3 isn't installed" would be accurate for one base_image and wrong for the next,
    and would need updating by hand every time an Environment changes — exactly the kind of
    drift CLAUDE.md's design conventions warn about). The working directory, network
    access, and build/test commands are either a structural property of every sandbox this
    harness builds (network is always disabled — see docker/sandbox.py's
    render_agent_compose; the repo is always checked out at `env.workdir`/repo — see
    docker/sandbox.py's render_agent_dockerfile) or read straight off `env` at
    prompt-build time, so none of it can go stale.

    Three things deliberately are NOT in this prompt:

    - `env.setup_commands`: real provisioning that already ran with network access, before
      the agent's turn starts — nothing for the agent to do with that information, so
      stating it is just prompt noise.
    - Which tools/runtimes are installed: this prompt never lists any, so an instruction
      like "don't assume a tool beyond what's listed above is installed" would refer to an
      empty list — moot, and confusing (implies a list exists somewhere to check against).
    - A numeric turn/token/cost budget: the agent has no tool that reports its own running
      usage back to it, so a concrete number it can't check itself against is dead weight,
      not something it can actually plan around, and referencing "how much budget is left"
      (e.g. "if you're running low") assumes an awareness the agent doesn't have. The
      actual limits are still fully enforced regardless (Task-level
      message_limit/token_limit/cost_limit — see task.py's `pqcbench()`); what's asked for
      instead is the behavior those limits are meant to produce — work as if the budget is
      always tight — stated as a standing assumption, not a runtime check.

    Test files and dependency manifest/lock files are both stated first, ahead of any
    environment fact, and both are enforced server-side independently of this prompt
    (`patch_scorer.strip_test_changes`/`_touched_dependency_paths` — see CLAUDE.md's
    oracle/agent separation section for why the prompt alone was never meant to be
    sufficient). A live run where the agent modified a test file despite a softer, buried
    warning showed that where a rule is stated matters for getting it followed. The test
    rule forbids changing existing tests outright, wherever they live (a Rust inline test
    module in a source file is not a test path, so the scorer can't discard it), and
    allows tests of the agent's own only in new test files, which the scorer discards
    (`strip_test_changes`): the agent is told so, to remove them and not depend on them
    (putty's agent wrote test bindings for its own API, which the scorer then dropped).
    It used to say only "never modify, delete, or rename a test file", on pain of
    rejection, which agents read as allowing new test files, and test files were rejected.

    Added after a live trial (claude-sonnet-5 against the Keycloak instance) burned several
    of its ~60 message budget on things this prompt now heads off: two calls that tried to
    reach `api.github.com` and failed only after network already known to be disabled, and
    running out of turns before ever compiling its own change — it never caught a missing
    method it had forgotten to add, because it never ran `env.build_command` itself before
    submitting.

    Extended after a second live trial (`react` against Keycloak) failed a build entirely:
    the agent ran `mvn clean`, which needs `maven-clean-plugin` — a plugin neither
    `env.build_command` nor `env.test_command` ever invokes, so it was never resolved into
    the local cache during `docker/runner.py`'s network-enabled prepare phase, and `mvn
    clean` failed trying to fetch it with no network. The general lesson (not Maven- or
    `clean`-specific): only the *exact* commands this prompt names are guaranteed to have
    everything they need already cached — anything else, even a seemingly related variant
    of the same tool, is an unresolved-dependency risk with no network to fall back on.

    The "Scope" bullet was added after two live trials (gemini-3.8-flash against
    apache-mina-sshd-4f2ccf88) spent most of their $2 budget outside the repo: needing
    OpenSSH's exact sntrup761x25519 shared-secret construction (in neither the repo nor its
    dependencies, and no network to look it up), the agent ran `strings`/`objdump`/
    Python byte-scans over `/usr/bin/ssh` for 100+ turns — 95 of 250 tool calls in one run
    touched `/usr`/`/tmp`/`~/.m2`, its first edit only came at turn 110, and it hit the
    cost limit without submitting. Already-fetched dependencies stay explicitly in scope
    (reading e.g. Bouncy Castle's API out of the local Maven cache is legitimate work);
    the "make the most reasonable choice and move on" clause is what actually addresses
    the cause — an unanswerable question with nothing telling the agent to stop asking it.

    Shell commands (build, test) are each in their own fenced code block rather than
    inline after a label, so a multi-word command reads unambiguously as "this exact
    string, verbatim" rather than prose the model might paraphrase back.
    """
    repo_dir = f"{env.workdir}/repo"
    build_command = env.build_command or "(none configured for this instance)"
    rules = "\n".join(
        [
            "## Strict rules",
            "",
            "1. Never modify, delete, or rename an existing test, whether it is in a "
            "test file or inside a source file. If you want tests of your own, put them "
            "in new test files, never inside a source file. Changes to test files, new "
            "ones included, are discarded before grading and your change is graded only "
            "by held-out tests, so remove your test additions before you submit and do "
            "not make your code depend on them.",
            "2. Never modify, delete, or rename a dependency manifest or lock file "
            "(e.g. `pom.xml`, `requirements.txt`, `pyproject.toml`, `Cargo.toml`, "
            "`Cargo.lock`, `go.mod`, `go.sum`, `package.json`, `package-lock.json`, or "
            "similar). Breaking this rule gets your submission rejected outright, before "
            "it is even scored, no matter how correct the rest of your change is.",
            "",
            "3. Make the smallest change that satisfies the task: touch only the "
            "files/methods actually required for this migration, and leave every other "
            "file, class, method, or string exactly as it is.",
        ]
    )
    environment = "\n".join(
        [
            "## Environment",
            "",
            f"- Working directory: `{repo_dir}`",
            "- Network access: none — `git fetch`/`pull`/`clone`, `curl`, `wget`, and any "
            "request to an external host will fail, not just be slow.",
            '- Git history: squashed to a single commit named "base" — do not run `git '
            "log`, `git show`, `git blame`, or any other history-inspection command; "
            "there is nothing to find beyond this one commit.",
            "- Scope: everything this task needs is in the working directory and the "
            "dependencies already fetched for it (e.g. the build tool's local cache). Do "
            "not inspect system binaries or installed programs outside those (e.g. "
            "`strings`/`objdump` on `/usr/bin/*`, or their man pages) — they are not part "
            "of this codebase. If a detail isn't available there, make the most reasonable "
            "choice consistent with the existing code and move on.",
            "",
            f"Build command:\n```\n{build_command}\n```",
            "",
            f"Test command:\n```\n{env.test_command}\n```",
            "",
            "Only the packages/dependencies needed for the exact commands above have "
            "already been fetched — any other command, goal, flag, or profile of the "
            "same tool (e.g. a `clean` goal, a different build profile, installing "
            "something new) will try to fetch more over a network that isn't there, and "
            "fail.",
        ]
    )
    efficiency = "\n".join(
        [
            "## Work on a tight budget",
            "",
            "Assume you are always working with a small, strict budget of turns, "
            "tokens, and cost, even though you have no way to check how much of it "
            "remains — running out ends the task immediately and scores whatever had "
            "already been submitted.",
            "",
            "- Batch related exploration into fewer, larger tool calls instead of "
            "reading one file at a time.",
            "- Make edits directly instead of re-reading files you've already seen.",
            "- Prefer a targeted grep/search over dumping an entire file or a large "
            "generated/vendored source tree.",
            "- Run commands so they print the smallest output that still answers your "
            "question — everything a command prints becomes input you have to pay for "
            "and re-read on every later turn.",
            "- Run the build command yourself before submitting, if one is listed "
            "above, to catch a missing method or compile error while you can still fix "
            "it, rather than finding out only from your score.",
            "",
            "Call submit once the migration is complete.",
        ]
    )
    return (
        "You are a software engineer migrating a codebase from classical to "
        "post-quantum cryptography, at the commit right before this migration should "
        f"happen.\n\n{rules}\n\n{environment}\n\n{efficiency}"
    )


def _read_contract_reference(bench_root: Path, instance: Instance) -> str:
    """The agent-facing text for `instance.contract_test_path`, if it has one — the new test
    files it adds, rendered as a labeled reference block (`format_contract_reference`), never
    the raw patch (which is never applied to the agent's checkout)."""
    if instance.contract_test_path is None:
        return ""
    instance_dir = bench_root / "instances" / instance.id
    patch_text = (instance_dir / instance.contract_test_path).read_text()
    return format_contract_reference(patch_text)


def _read_dependency_patch(bench_root: Path, instance: Instance) -> str:
    """`gold_patch`'s dependency-manifest/lock hunks (`diff_split.extract_dependency_
    patch`), `""` if it touches none. The one deliberate exception to this module never
    reading `gold_patch` (see CLAUDE.md's oracle/agent separation convention): a dependency
    declaration is boilerplate, not the migration's actual logic, and the harness applies
    it on the agent's behalf rather than leaving it for the agent to reproduce (see
    `docker/sandbox.py` and `scorer/patch_scorer.py`) — `extract_dependency_patch` is what
    guarantees only manifest/lock files ever leave this function; no other line of
    `gold_patch` is ever read here or anywhere else in this package.

    `""` for a component variant: its parent's whole gold patch (dependency hunks included)
    is pre-applied as a provided patch instead (`_read_provided_patches`)."""
    instance_dir = bench_root / "instances" / instance.id
    gold_patch_text = (instance_dir / instance.gold_patch_path).read_text()
    return instance_dependency_patch(instance, gold_patch_text)


def _read_provided_patches(bench_root: Path, instance: Instance) -> tuple[str, ...]:
    """A component variant's starting state, to pre-apply on top of `base_commit` in the
    agent's sandbox and again before scoring: the parent's gold patch, then the hole that
    stubs its component back out. Empty for a whole-migration instance. The second
    deliberate exception to this package never reading gold: the parent's gold patch holds
    the component's real implementation, which is why `docker/sandbox.py` mounts it rather
    than copying it into an image layer, and why it is never put in the prompt."""
    return read_provided_patch_texts(instance, bench_root / "instances" / instance.id)


def _read_scope_paths(bench_root: Path, instance: Instance) -> tuple[str, ...] | None:
    """The existing files a component variant's submission may modify (`None`: no limit, for
    a whole-migration instance). Only paths are read from the hole, never its content."""
    return read_scope_paths(instance, bench_root / "instances" / instance.id)


def _read_dependency_reference(bench_root: Path, instance: Instance) -> str:
    """The dependency-manifest/lock hunks already applied to the agent's checkout, shown to
    it as reference text (`_user_prompt`). For a whole-migration instance that is
    `_read_dependency_patch`; for a component variant, the parent's gold patch's, which
    arrive as part of the provided patches rather than a separate dependency patch."""
    if instance.parent_id is None:
        return _read_dependency_patch(bench_root, instance)
    parent_gold_patch_text = _read_provided_patches(bench_root, instance)[0]
    return extract_dependency_patch(parent_gold_patch_text, instance.dependency_paths)


def _user_prompt(
    instance: Instance,
    contract_reference: str,
    dependency_patch_text: str,
    scope_paths: tuple[str, ...] | None = None,
) -> str:
    scope_section = (
        "\n\nSCOPE (the stubs you must implement are in these files; a submission that "
        "modifies, deletes or renames any other existing file is rejected, though you may add "
        "new files):\n" + "\n".join(f"- {path}" for path in scope_paths)
        if scope_paths
        else ""
    )
    contract_section = f"\n\n{contract_reference}" if contract_reference else ""
    manifest_diff = extract_dependency_manifest_patch(
        dependency_patch_text, instance.dependency_paths
    )
    dependency_section = (
        "\n\nDEPENDENCY CHANGE (already applied to your checkout — do not edit these "
        "file(s) yourself; a submission that touches them is rejected):\n"
        f"```diff\n{manifest_diff}```"
        if manifest_diff
        else ""
    )
    return (
        f"Repository: {instance.repo_url}\n"
        f"Language: {', '.join(instance.languages)}\n\n"
        f"Task:\n{instance.problem_statement}"
        f"{scope_section}"
        f"{dependency_section}"
        f"{contract_section}\n\n"
        "Make your changes, then call submit with a short summary of what you changed."
    )


def _to_sample(  # pylint: disable=too-many-arguments
    instance: Instance,
    env: Environment,
    sandbox_config_path: Path,
    contract_reference: str,
    dependency_patch_text: str,
    *,
    scope_paths: tuple[str, ...] | None = None,
) -> Sample:
    return Sample(
        id=instance.id,
        input=[
            ChatMessageSystem(content=_system_prompt(env)),
            ChatMessageUser(
                content=_user_prompt(
                    instance, contract_reference, dependency_patch_text, scope_paths
                )
            ),
        ],
        # Must be the compose.yaml `write_agent_sandbox_dockerfile` writes, not the bare
        # Dockerfile next to it: Inspect auto-wraps a bare Dockerfile path with its own
        # template (no `secrets:` support), silently ignoring any compose.yaml alongside
        # it — see docker/sandbox.py's `render_agent_compose` docstring.
        sandbox=SandboxEnvironmentSpec(type="docker", config=str(sandbox_config_path)),
        # The problem statement's title line, for `inspect view`/`samples_df()`. Recorded in
        # the log only (Inspect never adds it to the prompt), and the agent sees the full
        # statement anyway.
        description=instance.problem_statement.strip().splitlines()[0],
        metadata={"instance_id": instance.id},
    )


def _read_test_patch(bench_root: Path, instance: Instance) -> str:
    instance_dir = bench_root / "instances" / instance.id
    return read_test_patch_text(instance, instance_dir)


def _slug(text: str) -> str:
    """Filesystem-safe stand-in for `text` (a model id like "openrouter/anthropic/
    claude-sonnet-5" has slashes that would otherwise be read as path separators)."""
    return re.sub(r"[^A-Za-z0-9_.-]+", "__", text)
