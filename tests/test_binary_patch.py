"""Unit tests for repairing GitHub's binary-file diff stubs into real, git-apply-able
binary patches, against a fake GhClient (no real `gh`/network calls) but real `git`
subprocess calls (git itself is a hard dependency of this whole repo)."""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import pytest

from pqcbench.authoring.binary_patch import repair_binary_diffs

_NEW_FILE_STUB = """\
diff --git a/vec.bin b/vec.bin
new file mode 100644
index 000000000..abc1234
Binary files /dev/null and b/vec.bin differ
"""

_DELETED_FILE_STUB = """\
diff --git a/vec.bin b/vec.bin
deleted file mode 100644
index abc1234..000000000
Binary files a/vec.bin and /dev/null differ
"""

_MODIFIED_FILE_STUB = """\
diff --git a/vec.bin b/vec.bin
index abc1234..def5678 100644
Binary files a/vec.bin and b/vec.bin differ
"""

_TEXT_FILE_BLOCK = """\
diff --git a/Algo.java b/Algo.java
index 1111111..2222222 100644
--- a/Algo.java
+++ b/Algo.java
@@ -1,2 +1,3 @@
 class Algo {
+    // ML-KEM
 }
"""


class _FakeClient:
    def __init__(self, content: dict[tuple[str, str], bytes]):
        self.content = content
        self.calls: list[tuple[str, str, str]] = []

    def get_file_content(self, repo_path: str, file_path: str, ref: str) -> bytes | None:
        self.calls.append((repo_path, file_path, ref))
        return self.content.get((file_path, ref))


def _apply_in_sequence(*patches: str, file_path: str = "vec.bin") -> bytes | None:
    """Apply each patch in order in a scratch git repo and return the final file's
    contents — proof the repaired patch is genuinely git-apply-able, not just plausible."""
    with tempfile.TemporaryDirectory() as tmp:
        repo = Path(tmp)
        subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
        for i, patch in enumerate(patches):
            patch_file = repo / f"{i}.patch"
            patch_file.write_text(patch, newline="\n")
            subprocess.run(
                ["git", "-c", "core.autocrlf=false", "apply", str(patch_file)],
                cwd=repo,
                check=True,
            )
        target = repo / file_path
        return target.read_bytes() if target.exists() else None


def test_repairs_new_binary_file_into_applyable_patch() -> None:
    client = _FakeClient({("vec.bin", "goldsha"): b"\x00\x01\xffbinary content"})
    repaired = repair_binary_diffs(_NEW_FILE_STUB, client, "repos/o/r", "basesha", "goldsha")

    assert "Binary files" not in repaired
    assert "GIT binary patch" in repaired
    assert "diff --git a/vec.bin b/vec.bin" in repaired
    assert _apply_in_sequence(repaired) == b"\x00\x01\xffbinary content"


def test_new_file_only_fetches_gold_side() -> None:
    client = _FakeClient({("vec.bin", "goldsha"): b"content"})
    repair_binary_diffs(_NEW_FILE_STUB, client, "repos/o/r", "basesha", "goldsha")

    assert client.calls == [("repos/o/r", "vec.bin", "goldsha")]


def test_repairs_deleted_binary_file() -> None:
    client = _FakeClient({("vec.bin", "basesha"): b"\x00\x01\xfeold content"})
    repaired = repair_binary_diffs(_DELETED_FILE_STUB, client, "repos/o/r", "basesha", "goldsha")

    assert "GIT binary patch" in repaired
    assert "deleted file mode" in repaired
    assert client.calls == [("repos/o/r", "vec.bin", "basesha")]
    added = repair_binary_diffs(_NEW_FILE_STUB, client, "repos/o/r", "basesha", "basesha")
    assert _apply_in_sequence(added, repaired) is None


@pytest.mark.parametrize("path", ["vec.bin", "kem/testdata/vec.bin", "test data/vector file.bin"])
def test_binary_round_trip_preserves_repository_paths(path: str) -> None:
    client = _FakeClient({(path, "base"): b"\x00old", (path, "gold"): b"\x00new"})
    added = repair_binary_diffs(
        _NEW_FILE_STUB.replace("vec.bin", path), client, "repos/o/r", "base", "base"
    )
    modified = repair_binary_diffs(
        _MODIFIED_FILE_STUB.replace("vec.bin", path), client, "repos/o/r", "base", "gold"
    )
    deleted = repair_binary_diffs(
        _DELETED_FILE_STUB.replace("vec.bin", path), client, "repos/o/r", "gold", "gold"
    )
    assert _apply_in_sequence(added, modified, file_path=path) == b"\x00new"
    assert _apply_in_sequence(added, modified, deleted, file_path=path) is None


def test_repairs_modified_binary_file_across_both_patches() -> None:
    client = _FakeClient(
        {
            ("vec.bin", "basesha"): b"\x00\x01\xfeold bytes",
            ("vec.bin", "goldsha"): b"\x00\x01\xfenew bytes",
        }
    )
    repaired = repair_binary_diffs(_MODIFIED_FILE_STUB, client, "repos/o/r", "basesha", "goldsha")

    assert "GIT binary patch" in repaired
    added = repair_binary_diffs(_NEW_FILE_STUB, client, "repos/o/r", "basesha", "basesha")
    assert _apply_in_sequence(added, repaired) == b"\x00\x01\xfenew bytes"
    assert set(client.calls) == {
        ("repos/o/r", "vec.bin", "basesha"),
        ("repos/o/r", "vec.bin", "goldsha"),
    }


def test_text_fixture_contents_are_not_rewritten() -> None:
    content = b"old new a/old b/new\n"
    client = _FakeClient({("vec.bin", "goldsha"): content})
    repaired = repair_binary_diffs(_NEW_FILE_STUB, client, "repos/o/r", "basesha", "goldsha")
    assert _apply_in_sequence(repaired) == content


def test_leaves_stub_when_content_fetch_fails() -> None:
    client = _FakeClient({})  # get_file_content returns None for every call

    repaired = repair_binary_diffs(_NEW_FILE_STUB, client, "repos/o/r", "basesha", "goldsha")

    assert repaired == _NEW_FILE_STUB


def test_leaves_non_binary_blocks_untouched() -> None:
    client = _FakeClient({})

    repaired = repair_binary_diffs(_TEXT_FILE_BLOCK, client, "repos/o/r", "basesha", "goldsha")

    assert repaired == _TEXT_FILE_BLOCK
    assert not client.calls


def test_multi_file_diff_only_repairs_the_binary_block() -> None:
    client = _FakeClient({("vec.bin", "goldsha"): b"\x00\x01\xfebinary content"})
    diff_text = _TEXT_FILE_BLOCK + _NEW_FILE_STUB

    repaired = repair_binary_diffs(diff_text, client, "repos/o/r", "basesha", "goldsha")

    assert "// ML-KEM" in repaired
    assert "GIT binary patch" in repaired
