"""Shared subprocess wrapper for shelling out to the `gh` CLI.

Used by `github_source.SubprocessGhClient` (API reads/diffs) and `mirror` (repo
existence/creation) — factored out here so both go through one subprocess-invocation path.
"""

from __future__ import annotations

import json
import subprocess


def run_gh(args: list[str], timeout: float = 60) -> str:
    """Run `gh <args>`, returning stdout. Raises `RuntimeError` if `gh` is missing or the
    command fails (including a non-existent repo/resource — callers needing to distinguish
    "doesn't exist" from other failures should check separately, e.g. `gh_repo_exists`)."""
    try:
        result = subprocess.run(
            ["gh", *args], capture_output=True, text=True, check=True, timeout=timeout
        )
    except FileNotFoundError as exc:
        raise RuntimeError(
            "the 'gh' CLI is required for this operation but was not found on PATH "
            "(see README.md for setup)"
        ) from exc
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"gh {' '.join(args)} failed: {exc.stderr.strip()}") from exc
    return result.stdout


def gh_repo_exists(full_name: str) -> bool:
    """Whether `full_name` ('org/repo') exists and is visible to the authenticated `gh`."""
    try:
        run_gh(["repo", "view", full_name, "--json", "name"])
        return True
    except RuntimeError:
        return False


def gh_repo_create(full_name: str, *, private: bool) -> None:
    """Create an empty GitHub repo at `full_name` ('org/repo')."""
    run_gh(["repo", "create", full_name, "--private" if private else "--public"])


def gh_auth_token() -> str | None:
    """The locally-authenticated `gh` CLI's current token, or `None` if `gh` is missing or
    not authenticated. Used to clone private mirror repos (see `mirror.py`'s `--private`
    default) inside Docker containers, which have no `gh`/git credential state of their
    own — never raises, since a public repo must still clone fine with no token at all."""
    try:
        return run_gh(["auth", "token"]).strip() or None
    except RuntimeError:
        return None


def gh_branch_sha(full_name: str, branch: str) -> str | None:
    """The commit SHA `branch` currently points to in `full_name` ('org/repo'), or None if
    the repo or branch doesn't exist (or isn't visible to the authenticated `gh`)."""
    try:
        raw = run_gh(["api", f"repos/{full_name}/branches/{branch}"])
    except RuntimeError:
        return None
    return json.loads(raw)["commit"]["sha"]
