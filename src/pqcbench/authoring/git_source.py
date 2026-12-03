"""Resolving a base/gold commit pair in a plain git repository on any host, with `git`
alone — the counterpart of `github_source.py` for a repo that isn't on GitHub (e.g. PuTTY,
whose real upstream is `git://git.tartarus.org/simon/putty.git`).

Deliberately narrow: it only resolves `--base`/`--gold` to full commit SHAs. A non-GitHub
source is always mirrored into the GitHub org before ingest (the mirror is the dataset's
source of truth, and `Instance.repo_url` has to be something the harness can clone with a
GitHub token), so the diff, binary-file content and problem statement all come from the
mirror through `github_source.py` exactly as for any other instance.
"""

from __future__ import annotations

import re
from pathlib import Path
from tempfile import TemporaryDirectory

from pqcbench.authoring.git_runner import GitRunner, SubprocessGitRunner
from pqcbench.authoring.urls import GitRepoRef

_FULL_SHA_RE = re.compile(r"^[0-9a-fA-F]{40}$")


def fetch_commit(runner: GitRunner, bare_dir: Path, repo_url: str, rev: str, dest_ref: str) -> str:
    """Fetch `rev` (and its ancestry) from `repo_url` into `bare_dir` as `dest_ref`, and
    return its full SHA. A full SHA is fetched directly first (GitHub serves any reachable
    commit that way, including PR heads no branch points at any more). A server that won't
    serve an unadvertised SHA (a plain `git daemon`, as on git.tartarus.org), or an
    abbreviated SHA or ref name, falls back to fetching every branch and tag and resolving
    `rev` locally."""
    if _FULL_SHA_RE.match(rev):
        try:
            runner.run(["fetch", "--quiet", repo_url, f"{rev}:{dest_ref}"], cwd=bare_dir)
            return rev.lower()
        except RuntimeError:
            pass
    runner.run(
        [
            "fetch",
            "--quiet",
            repo_url,
            "+refs/heads/*:refs/upstream/heads/*",
            "+refs/tags/*:refs/upstream/tags/*",
        ],
        cwd=bare_dir,
    )
    try:
        sha = runner.run(["rev-parse", "--verify", f"{rev}^{{commit}}"], cwd=bare_dir).strip()
    except RuntimeError as exc:
        raise ValueError(f"{rev!r} is not a commit reachable from {repo_url}") from exc
    runner.run(["update-ref", dest_ref, sha], cwd=bare_dir)
    return sha


def resolve_git_commits(
    ref: GitRepoRef, *, gold: str, base: str | None = None, git: GitRunner | None = None
) -> tuple[str, str]:
    """`(base_commit, gold_commit)` as full SHAs for `ref`'s repository, with the same
    semantics as a GitHub ref: no `base` means `gold`'s first parent (a commit URL), and
    an explicit `base` resolves to its merge-base with `gold` (a compare URL)."""
    runner: GitRunner = git or SubprocessGitRunner()
    with TemporaryDirectory(prefix="pqcbench-git-source-") as tmp:
        bare_dir = Path(tmp) / "repo.git"
        runner.run(["init", "--bare", "--quiet", str(bare_dir)])
        gold_sha = fetch_commit(runner, bare_dir, ref.repo_url, gold, "refs/heads/pqcbench-gold")
        if base is None:
            try:
                parent = runner.run(["rev-parse", "--verify", f"{gold_sha}^1"], cwd=bare_dir)
            except RuntimeError as exc:
                raise ValueError(
                    f"commit {gold_sha} has no parent (it's the repo's initial commit); "
                    "pass --base explicitly"
                ) from exc
            return parent.strip(), gold_sha
        base_sha = fetch_commit(runner, bare_dir, ref.repo_url, base, "refs/heads/pqcbench-base")
        merge_base = runner.run(["merge-base", base_sha, gold_sha], cwd=bare_dir).strip()
        return merge_base, gold_sha
