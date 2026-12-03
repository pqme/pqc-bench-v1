"""Mirrors an upstream repo's gold_commit lineage into your own GitHub org, then strips
CI/third-party-service config on top of it so tests can be manually enriched there without
dragging in external CI runners, bots, or auto-deploy triggers.

Because git commit SHAs are content-addressed, fetching gold_commit by SHA and pushing it
preserves its SHA exactly — so `gold_commit` (and `base_commit`, always one of its
ancestors, see `mirror_and_clean` below) resolved from the *original* upstream URL stay
valid in the mirror, unchanged. Only the new cleanup commit on top (and whatever you commit
while enriching tests) is new history. Nothing else from the upstream repo (its other
branches, tags, or PR refs) is fetched or pushed — the mirror intentionally contains only
gold_commit's ancestor history plus the cleanup work on top, not a full replica of the
original repo.

Workflow (see README.md / bench/raw_patches/README.md):
  1. `pqcbench mirror <original-url>` (this module) — mirror + push + clean, in one shot.
  2. You manually clone the mirror, enrich tests on the printed branch, commit, push.
  3. `pqcbench ingest <mirror-compare-url>` (unchanged) — now pointed at your mirror.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Protocol

from pydantic import BaseModel, ConfigDict

from pqcbench.authoring import gh_cli
from pqcbench.authoring.ci_cleanup import remove_ci_files
from pqcbench.authoring.git_runner import GitRunner, SubprocessGitRunner
from pqcbench.authoring.git_source import fetch_commit
from pqcbench.authoring.urls import GitHubRef, GitRepoRef

# The upstream being mirrored: a GitHub commit/compare/pull ref, or a plain git repository
# on any host (`ingest --base/--gold`). Mirroring only uses its owner, repo and clone URL.
SourceRef = GitHubRef | GitRepoRef

# A commit's full ancestor history can still be a large single push for an old, sizable
# repo; GitHub's push RPC can time out (HTTP 408) with git's default 1MiB http.postBuffer,
# which forces chunked transfer encoding — some paths between client and server handle
# that poorly on large payloads. Buffering the whole pack client-side avoids that; raising
# the low-speed cutoff avoids git itself giving up on a slow-but-progressing transfer.
_LARGE_PUSH_GIT_ARGS = (
    "-c",
    "http.postBuffer=524288000",
    "-c",
    "http.lowSpeedLimit=0",
    "-c",
    "http.lowSpeedTime=600",
)


class CreateRepo(Protocol):  # pylint: disable=too-few-public-methods
    """Signature of `gh_cli.gh_repo_create` — a `Protocol` since it has a keyword-only arg
    `Callable[[str, bool], None]` can't express."""

    def __call__(
        self, full_name: str, *, private: bool
    ) -> None: ...  # pylint: disable=unnecessary-ellipsis  # required stub body for pyright


def mirror_repo_name(original_org: str, original_repo: str) -> str:
    """`{original_org}___{original_repo}` — three underscores separate org and repo."""
    return f"{original_org}___{original_repo}"


class MirrorResult(BaseModel):
    """Where `mirror_and_clean` pushed the mirror, and what it did on top of it."""

    model_config = ConfigDict(frozen=True)

    mirror_full_name: str
    mirror_url: str
    base_commit: str
    cleaned_branch: str
    cleaned_commit: str
    removed_ci_files: tuple[str, ...]


def mirror_and_clean(  # pylint: disable=too-many-arguments,too-many-locals
    ref: SourceRef,
    *,
    github_org: str,
    base_commit: str,
    gold_commit: str,
    private: bool = True,
    git: GitRunner | None = None,
    repo_exists: Callable[[str], bool] = gh_cli.gh_repo_exists,
    create_repo: CreateRepo = gh_cli.gh_repo_create,
) -> MirrorResult:
    """Mirror `gold_commit`'s ancestor history (which always includes `base_commit` — see
    `github_source.resolve_github_ref`: `base_commit` is either `gold_commit`'s direct
    parent, or the merge-base of a compare/PR, both ancestors of `gold_commit` by
    definition) into `github_org` (creating the repo if missing), add one commit on top
    removing CI/third-party-service files (`ci_cleanup.DEFAULT_CI_PATTERNS` — every
    mainstream CI/CD system, not just GitHub Actions, plus automated-PR bots and
    auto-deploy triggers), and push that single cleaned branch. Nothing else from the
    upstream repo is ever fetched or pushed. `base_commit` is passed through unchanged
    (unaffected by mirroring) so the caller can print a ready-to-use compare URL.

    A repo that already exists is reused: a later migration in the same upstream repo (e.g.
    golang/crypto's ML-DSA after its ML-KEM) adds its own `pqcbench/<sha8>-cleaned` branch
    next to the earlier ones, which are left untouched. Every branch this pushes has its CI
    files removed at its head, so nothing with the upstream's real CI/bot config still
    intact is ever a pushed head, whichever branch GitHub picks as the default. No
    repo-settings change (e.g. disabling Actions) is needed on top of that.

    `repo_exists`/`create_repo` default to the real `gh` CLI (`gh_cli.py`) and are
    injectable so tests don't need real GitHub access."""
    runner: GitRunner = git or SubprocessGitRunner()
    mirror_name = mirror_repo_name(ref.owner, ref.repo)
    mirror_full_name = f"{github_org}/{mirror_name}"
    mirror_url = f"https://github.com/{mirror_full_name}"

    if not repo_exists(mirror_full_name):
        create_repo(mirror_full_name, private=private)

    with TemporaryDirectory(prefix="pqcbench-mirror-") as tmp:
        workdir = Path(tmp)
        bare_dir = workdir / "mirror.git"
        # An empty local bare repo, not a clone of the upstream: we only ever need
        # gold_commit's ancestry (which includes base_commit — see docstring), never the
        # other ~350 branches/tags, and definitely never GitHub's `refs/pull/*` (tens of
        # thousands of extra refs on an active repo like Keycloak, measured: 26,480 pull
        # refs vs. 39 branches + 314 tags). Cloning the whole repo just to push one commit's
        # lineage was pure waste — this fetches exactly what's needed and nothing else.
        #
        # --quiet on every fetch/push below: git only auto-suppresses its own progress
        # output when stderr is a real terminal, which it isn't here (subprocess pipe).
        runner.run(["init", "--bare", "--quiet", str(bare_dir)])

        # gold_commit isn't always reachable via a named branch or tag upstream. For a
        # PR-sourced instance it's intentionally the PR's own head commit, not the merge
        # commit (see github_source.resolve_github_ref, kind=="pull" — the diff should
        # reflect only what the PR actually changed, not whatever else landed on the base
        # branch around the same time), and once the PR merges, GitHub's
        # delete-branch-after-merge default removes the only ref pointing at that commit,
        # leaving it reachable solely via refs/pull/<n>/head. Fetching by SHA directly
        # (GitHub supports fetching any commit it considers "reachable", named ref or not)
        # sidesteps that, and pulls in the full ancestor chain — including base_commit —
        # regardless of what's named upstream.
        # A non-GitHub server may refuse a fetch by unadvertised SHA; `fetch_commit` falls
        # back to fetching every branch and tag there (see its docstring).
        fetch_commit(runner, bare_dir, ref.repo_url, gold_commit, "refs/heads/pqcbench-gold")

        checkout_dir = workdir / "checkout"
        runner.run(["clone", "--quiet", str(bare_dir), str(checkout_dir)])
        cleaned_branch = f"pqcbench/{gold_commit[:8]}-cleaned"
        runner.run(["checkout", "-b", cleaned_branch, gold_commit], cwd=checkout_dir)

        removed = remove_ci_files(checkout_dir)
        if removed:
            runner.run(["add", "-A"], cwd=checkout_dir)
            runner.run(
                [
                    "commit",
                    "-m",
                    "pqcbench: remove CI/third-party-service configs for isolated benchmarking",
                ],
                cwd=checkout_dir,
            )
        cleaned_commit = runner.run(["rev-parse", "HEAD"], cwd=checkout_dir).strip()

        # The only push to the remote: the cleaned branch, carrying gold_commit's full
        # ancestry (base_commit included) plus the cleanup commit on top. See docstring
        # for why every pushed head must be a cleaned one.
        runner.run(
            [
                *_LARGE_PUSH_GIT_ARGS,
                "push",
                "--quiet",
                mirror_url,
                f"{cleaned_branch}:{cleaned_branch}",
            ],
            cwd=checkout_dir,
        )

    return MirrorResult(
        mirror_full_name=mirror_full_name,
        mirror_url=mirror_url,
        base_commit=base_commit,
        cleaned_branch=cleaned_branch,
        cleaned_commit=cleaned_commit,
        removed_ci_files=tuple(removed),
    )


class MirrorLookup(BaseModel):
    """Where a `gold_commit`'s mirror branch lives, and whether it was already there."""

    model_config = ConfigDict(frozen=True)

    mirror_full_name: str
    branch: str
    commit: str
    reused: bool


def find_mirrored_branch(
    ref: SourceRef,
    *,
    github_org: str,
    gold_commit: str,
    branch_sha: Callable[[str, str], str | None] = gh_cli.gh_branch_sha,
) -> tuple[str, str, str] | None:
    """If `gold_commit` was already mirrored+cleaned into `github_org` by a prior
    `mirror_and_clean` call, return `(mirror_full_name, cleaned_branch, current_head_sha)`
    for that branch — its *current* head, so any manual test-enrichment commits pushed on
    top since are picked up too. None if no such repo/branch exists yet."""
    mirror_full_name = f"{github_org}/{mirror_repo_name(ref.owner, ref.repo)}"
    cleaned_branch = f"pqcbench/{gold_commit[:8]}-cleaned"
    sha = branch_sha(mirror_full_name, cleaned_branch)
    if sha is None:
        return None
    return mirror_full_name, cleaned_branch, sha


def ensure_mirrored(  # pylint: disable=too-many-arguments
    ref: SourceRef,
    *,
    github_org: str,
    base_commit: str,
    gold_commit: str,
    private: bool = True,
    git: GitRunner | None = None,
    repo_exists: Callable[[str], bool] = gh_cli.gh_repo_exists,
    create_repo: CreateRepo = gh_cli.gh_repo_create,
    branch_sha: Callable[[str, str], str | None] = gh_cli.gh_branch_sha,
) -> MirrorLookup:
    """Mirror `gold_commit` into `github_org` unless it's already there — reusing the
    existing cleaned branch's current head (see `find_mirrored_branch`) instead of
    re-mirroring, so a repeat call after manual test enrichment picks up that enrichment
    rather than clobbering it. This is the entry point for automatic mirroring (the
    `pqcbench ingest --auto-mirror` flag); the plain `mirror_and_clean` above stays the
    entry point for the manual `pqcbench mirror` command, which always mirrors fresh."""
    existing = find_mirrored_branch(
        ref, github_org=github_org, gold_commit=gold_commit, branch_sha=branch_sha
    )
    if existing is not None:
        mirror_full_name, branch, sha = existing
        return MirrorLookup(
            mirror_full_name=mirror_full_name, branch=branch, commit=sha, reused=True
        )

    result = mirror_and_clean(
        ref,
        github_org=github_org,
        base_commit=base_commit,
        gold_commit=gold_commit,
        private=private,
        git=git,
        repo_exists=repo_exists,
        create_repo=create_repo,
    )
    return MirrorLookup(
        mirror_full_name=result.mirror_full_name,
        branch=result.cleaned_branch,
        commit=result.cleaned_commit,
        reused=False,
    )
