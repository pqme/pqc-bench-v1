"""Composing a component variant's starting tree into one patch.

A variant's agent starts from `base_commit` + the parent's gold patch + the hole
(`validate.read_provided_patch_texts`). Handing those two patches to anyone who must not see
the answer would leak it: the parent's gold patch contains the component's real
implementation, which the hole only *then* replaces with stubs. What can be shared is the net
change, `base_commit` -> starting tree, in which the component only ever appears as its stubs.

Two unified diffs can't be safely folded into one as text (the second is written against the
tree the first produces, and may rewrite the very lines it added), so the patches are applied
for real in a scratch checkout and the result is diffed. That needs the repository, so it
fetches `base_commit` (network, authenticated like the harness's own clone); the export that
uses it is opt-in for that reason.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from tempfile import TemporaryDirectory

from pqcbench.authoring.git_runner import GitRunner
from pqcbench.docker.runner import clone_auth_args


def starting_tree_patch(
    repo_url: str,
    base_commit: str,
    patch_texts: Sequence[str],
    git: GitRunner,
    *,
    github_token: str | None = None,
) -> str:
    """The single diff from `base_commit` to the tree reached by applying `patch_texts` in
    order. Fetches only `base_commit` (depth 1, by SHA), applies each patch with `git apply`
    (a patch that doesn't apply raises, via `git`), and returns `git diff` of the result,
    binary changes included. `github_token` authenticates the fetch for a private mirror,
    through an HTTP header rather than the URL (see `docker.runner.clone_auth_args`)."""
    with TemporaryDirectory(prefix="pqcbench-materialize-") as scratch:
        root = Path(scratch)
        repo = root / "repo"
        repo.mkdir()
        git.run(["init", "-q"], cwd=repo)
        git.run(
            [*clone_auth_args(github_token), "fetch", "-q", "--depth", "1", repo_url, base_commit],
            cwd=repo,
        )
        git.run(["checkout", "-q", "FETCH_HEAD"], cwd=repo)
        for number, patch_text in enumerate(patch_texts, start=1):
            patch_file = root / f"patch-{number}.patch"
            patch_file.write_text(patch_text)
            git.run(["apply", str(patch_file)], cwd=repo)
        git.run(["add", "-A"], cwd=repo)
        return git.run(["diff", "--cached", "--binary"], cwd=repo)
