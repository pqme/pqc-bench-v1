"""Repairs GitHub's `.diff` media type's "Binary files ... differ" stubs into real,
git-apply-able `GIT binary patch` blocks.

GitHub's diff API never emits actual binary patch content — only a human-readable stub
(confirmed live against a real PR that added a binary test-vector file: `gold.patch`
couldn't recreate it, and `git apply` failed on it). This module fetches each side's real
bytes via `GhClient.get_file_content` and diffs them locally with a real `git` binary,
which handles the base85 literal/delta encoding itself rather than reimplementing it here.

Only handles the common case: an add/delete/modify of one file at the same path on both
sides, not a rename-with-content-change — a binary test-vector file being renamed at the
same time its content changes is rare enough not to be worth the extra complexity. A file
`get_file_content` can't fetch (over the blobs API's 100MB, or a real error) is
conservatively left as the original stub rather than risking a corrupt patch.
"""

from __future__ import annotations

import re
import subprocess
import tempfile
from pathlib import Path
from typing import Protocol

from pqcbench.authoring.diff_split import file_path_of_block, split_diff_files

_BINARY_STUB_RE = re.compile(r"^Binary files .* differ$", re.MULTILINE)


class ContentFetcher(Protocol):  # pylint: disable=too-few-public-methods
    """The one `GhClient` capability this module needs — narrower than the full protocol
    (which also has `get_json`/`get_diff`, irrelevant here) so a test fake only needs to
    implement this single method, and so this module doesn't import `github_source` at all
    (which itself imports this module to call `repair_binary_diffs`). A single-method
    Protocol is the normal shape for "the one capability a module needs", not a design
    smell pylint's general-purpose class heuristic (too-few-public-methods) applies to."""

    def get_file_content(self, repo_path: str, file_path: str, ref: str) -> bytes | None:
        """The raw bytes of `file_path` in `repo_path` at `ref`, or `None` if absent."""
        ...  # pylint: disable=unnecessary-ellipsis  # required stub body for pyright


def _run_git_diff_binary(old_path: str, new_path: str, cwd: Path) -> str:
    result = subprocess.run(
        ["git", "diff", "--no-index", "--binary", old_path, new_path],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,  # git diff --no-index exits 1 when the inputs differ -- not an error
    )
    if result.returncode not in (0, 1):
        raise RuntimeError(f"git diff --no-index --binary failed: {result.stderr.strip()}")
    return result.stdout


def _repair_block(
    block: str, client: ContentFetcher, repo_path: str, base_sha: str, gold_sha: str
) -> str:
    if not _BINARY_STUB_RE.search(block):
        return block

    path = file_path_of_block(block)
    is_new = "\nnew file mode" in block
    is_deleted = "\ndeleted file mode" in block
    old_bytes = None if is_new else client.get_file_content(repo_path, path, base_sha)
    new_bytes = None if is_deleted else client.get_file_content(repo_path, path, gold_sha)
    if (old_bytes is None and not is_new) or (new_bytes is None and not is_deleted):
        return block  # couldn't fetch -- leave the stub rather than risk a bad patch

    with tempfile.TemporaryDirectory() as tmp:
        old_file, new_file = Path(tmp) / "old", Path(tmp) / "new"
        if old_bytes is not None:
            old_file.write_bytes(old_bytes)
        if new_bytes is not None:
            new_file.write_bytes(new_bytes)
        patch = _run_git_diff_binary(
            "old" if old_bytes is not None else "/dev/null",
            "new" if new_bytes is not None else "/dev/null",
            Path(tmp),
        )
        # Relative inputs avoid Git's quoting/escaping of Windows absolute paths.
        # Rewrite only path headers: replacing throughout could corrupt text fixtures.
        patch = re.sub(
            r"^diff --git .*", lambda _: f"diff --git a/{path} b/{path}", patch, flags=re.MULTILINE
        )
        patch = re.sub(r"^--- a/.*", lambda _: f"--- a/{path}", patch, flags=re.MULTILINE)
        patch = re.sub(r"^\+\+\+ b/.*", lambda _: f"+++ b/{path}", patch, flags=re.MULTILINE)

    return patch


def repair_binary_diffs(
    diff_text: str, client: ContentFetcher, repo_path: str, base_sha: str, gold_sha: str
) -> str:
    """Replace every "Binary files ... differ" stub in `diff_text` with a real,
    git-apply-able binary patch, fetching each side's actual content from `repo_path`
    ('repos/OWNER/REPO') at `base_sha` (old side) / `gold_sha` (new side)."""
    blocks = split_diff_files(diff_text)
    return "".join(_repair_block(block, client, repo_path, base_sha, gold_sha) for block in blocks)
