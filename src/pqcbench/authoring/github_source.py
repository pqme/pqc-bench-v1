"""Resolving a parsed `GitHubRef` (commit/compare/pull) into a base/gold commit pair and a
unified diff, entirely through the `gh` CLI (metadata *and* diff text — no separate HTTP
client needed, since `gh api` returns diff-formatted output when asked for it).

Requires `gh` installed and authenticated (`gh auth login`) — see README.md.
"""

from __future__ import annotations

import base64
import json
from collections.abc import Callable
from typing import Any, Protocol, TypeVar

from pydantic import BaseModel, ConfigDict, Field

from pqcbench.authoring.binary_patch import repair_binary_diffs
from pqcbench.authoring.gh_cli import run_gh
from pqcbench.authoring.urls import GitHubRef

_T = TypeVar("_T", bound=BaseModel)


# --- Narrow shapes for the GitHub REST API responses this module actually reads.
# `extra="ignore"` (unlike the dataset schema's `extra="forbid"`) because these describe an
# API we don't own: GitHub is free to add fields we don't use without breaking us.


class _CommitParent(BaseModel):
    model_config = ConfigDict(extra="ignore")
    sha: str


class _CommitDetail(BaseModel):
    model_config = ConfigDict(extra="ignore")
    message: str


class _CommitResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")
    sha: str
    commit: _CommitDetail
    parents: list[_CommitParent] = Field(default_factory=list)


class _RefInfo(BaseModel):
    model_config = ConfigDict(extra="ignore")
    sha: str


class _PullResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")
    title: str
    body: str | None = None
    base: _RefInfo
    head: _RefInfo


class _MergeBaseCommit(BaseModel):
    model_config = ConfigDict(extra="ignore")
    sha: str


class _CompareResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")
    merge_base_commit: _MergeBaseCommit
    commits: list[_CommitResponse] = Field(default_factory=list)


class GhClient(Protocol):
    """What `resolve_github_ref` needs from `gh`. A `Protocol` so tests can inject a fake
    instead of shelling out."""

    def get_json(self, path: str, model: type[_T]) -> _T:
        """GET `path` from the GitHub API and parse it as `model`."""
        ...  # pylint: disable=unnecessary-ellipsis  # required stub body for pyright

    def get_diff(self, path: str) -> str:
        """GET `path` from the GitHub API in unified-diff format."""
        ...  # pylint: disable=unnecessary-ellipsis  # required stub body for pyright

    def get_file_content(self, repo_path: str, file_path: str, ref: str) -> bytes | None:
        """The raw bytes of `file_path` in `repo_path` at `ref`, or `None` if it doesn't
        exist there (a new/deleted file, from one side of a diff) — used to repair binary
        file diffs (see `binary_patch.py`), since GitHub's `.diff` media type never
        includes real binary content."""
        ...  # pylint: disable=unnecessary-ellipsis  # required stub body for pyright


class SubprocessGhClient:
    """Real `GhClient` backed by the `gh` CLI subprocess."""

    def get_json(self, path: str, model: type[_T]) -> _T:
        """GET `path` from the GitHub API and parse it as `model`."""
        raw = run_gh(["api", path])
        return model.model_validate(json.loads(raw))

    def get_diff(self, path: str) -> str:
        """GET `path` from the GitHub API in unified-diff format."""
        return run_gh(["api", path, "-H", "Accept: application/vnd.github.v3.diff"])

    def get_file_content(self, repo_path: str, file_path: str, ref: str) -> bytes | None:
        """The raw bytes of `file_path` in `repo_path` at `ref`, via the contents API —
        `None` on any failure (missing file, directory), matching this module's existing
        "doesn't exist" convention (`gh_cli.gh_branch_sha`). See `contents_api_bytes` for
        files over 1MB."""
        try:
            raw = run_gh(["api", f"{repo_path}/contents/{file_path}?ref={ref}"])
        except RuntimeError:
            return None
        return contents_api_bytes(
            json.loads(raw), lambda sha: json.loads(run_gh(["api", f"{repo_path}/git/blobs/{sha}"]))
        )


def contents_api_bytes(contents: Any, get_blob: Callable[[str], dict[str, Any]]) -> bytes | None:
    """Decode a contents API response into the file's bytes. For a file over 1MB the API
    sends `"encoding": "none"` and an empty `content`, which decodes as zero bytes: ingest
    once wrote two of circl's SLH-DSA test-vector zips (1.6MB and 3.1MB) into `test.patch`
    as empty files that way. Those are fetched through the git blobs API instead, which
    inlines up to 100MB. `None` when the decoded size doesn't match the reported one, so
    the caller keeps its stub rather than writing a wrong file. A directory comes back as
    a list, and is `None` too."""
    if not isinstance(contents, dict):
        return None
    content = contents.get("content")
    if content is None:
        return None
    if contents.get("encoding") == "none":
        content = get_blob(contents["sha"]).get("content")
        if content is None:
            return None
    data = base64.b64decode(content)
    if "size" in contents and len(data) != contents["size"]:
        return None
    return data


class ResolvedPatch(BaseModel):
    """Everything `ingest` needs from a resolved GitHub ref: the commit pair and diff."""

    model_config = ConfigDict(frozen=True)

    repo_url: str
    base_commit: str
    gold_commit: str
    diff_text: str
    problem_statement_draft: str
    source_url: str


def _commit_subject(message: str) -> str:
    """The first line of a git commit message (its "subject") — the body is prose written
    for repo maintainers reviewing the change, not a problem statement for an agent asked
    to reproduce it, and often leaks details (implementation notes, review discussion,
    co-author trailers) an agent shouldn't see before attempting the migration itself."""
    return message.split("\n", 1)[0].strip()


def resolve_github_ref(
    ref: GitHubRef, source_url: str, gh: GhClient | None = None
) -> ResolvedPatch:
    """Resolve a parsed `GitHubRef` to its base/gold commits, diff, and a draft problem
    statement (the commit message's subject line only, or the PR title only — see
    `_commit_subject` for why the body is dropped). Trusts the ref at face value —
    for a `commit` ref, `gold_commit` is that commit and `base_commit` is simply its direct
    parent; for `compare`/`pull`, `base_ref`/`base.sha` and `head_ref`/`head.sha` (or their
    merge-base, for `base_commit`) are exactly `base_commit`/`gold_commit`, as given. Which
    commit a caller passes in is their call to make (see `cli._mirror_source_url`, which
    builds a `compare` URL from an already-resolved `gold_commit` for exactly this reason —
    not this function's job to guess or second-guess)."""
    client: GhClient = gh or SubprocessGhClient()
    repo_path = f"repos/{ref.owner}/{ref.repo}"

    if ref.kind == "commit":
        if ref.sha is None:
            raise ValueError("commit ref is missing a sha")
        commit = client.get_json(f"{repo_path}/commits/{ref.sha}", _CommitResponse)
        if not commit.parents:
            raise ValueError(
                f"commit {ref.sha} has no parent (it's the repo's initial commit); "
                "can't derive base_commit"
            )
        base_commit = commit.parents[0].sha
        gold_commit = commit.sha
        diff_text = client.get_diff(f"{repo_path}/commits/{ref.sha}")
        problem_statement_draft = _commit_subject(commit.commit.message)

    elif ref.kind == "pull":
        if ref.number is None:
            raise ValueError("pull ref is missing a PR number")
        pull = client.get_json(f"{repo_path}/pulls/{ref.number}", _PullResponse)
        compare = client.get_json(
            f"{repo_path}/compare/{pull.base.sha}...{pull.head.sha}", _CompareResponse
        )
        base_commit = compare.merge_base_commit.sha
        gold_commit = pull.head.sha
        diff_text = client.get_diff(f"{repo_path}/pulls/{ref.number}")
        problem_statement_draft = pull.title.strip()

    else:
        if ref.base_ref is None or ref.head_ref is None:
            raise ValueError("compare ref is missing a base or head ref")
        compare = client.get_json(
            f"{repo_path}/compare/{ref.base_ref}...{ref.head_ref}", _CompareResponse
        )
        head_commit = client.get_json(f"{repo_path}/commits/{ref.head_ref}", _CommitResponse)
        messages = [_commit_subject(c.commit.message) for c in compare.commits]
        base_commit = compare.merge_base_commit.sha
        gold_commit = head_commit.sha
        diff_text = client.get_diff(f"{repo_path}/compare/{ref.base_ref}...{ref.head_ref}")
        problem_statement_draft = (
            "\n".join(messages) if messages else f"Compare {ref.base_ref}...{ref.head_ref}"
        )

    diff_text = repair_binary_diffs(diff_text, client, repo_path, base_commit, gold_commit)
    return ResolvedPatch(
        repo_url=ref.repo_url,
        base_commit=base_commit,
        gold_commit=gold_commit,
        diff_text=diff_text,
        problem_statement_draft=problem_statement_draft,
        source_url=source_url,
    )
