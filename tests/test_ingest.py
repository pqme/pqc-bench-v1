"""Unit tests for id derivation, language guessing, and offline resplitting in the ingest
orchestration."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TypeVar, cast

import pytest
from pydantic import BaseModel

from pqcbench.authoring.draft import (
    DRAFT_FILENAME,
    ENVIRONMENT_FILENAME,
    RAW_DIFF_FILENAME,
    InstanceDraft,
)
from pqcbench.authoring.ingest import derive_id, guess_languages, ingest_url, resplit_instance

_SHA_A = "a" * 40
_SHA_B = "b" * 40
_M = TypeVar("_M", bound=BaseModel)

_DIFF_V1 = """\
diff --git a/src/main/Algo.java b/src/main/Algo.java
index 1111111..2222222 100644
--- a/src/main/Algo.java
+++ b/src/main/Algo.java
@@ -1,2 +1,3 @@
 class Algo {
+    // ML-KEM
 }
diff --git a/src/tests/AlgoTest.java b/src/tests/AlgoTest.java
new file mode 100644
index 0000000..3333333
--- /dev/null
+++ b/src/tests/AlgoTest.java
@@ -0,0 +1,1 @@
+class AlgoTest {}
"""


def test_derive_id_combines_repo_and_short_sha() -> None:
    assert derive_id("keycloak", "df76eea12e700415e89") == "keycloak-df76eea1"


def test_derive_id_sanitizes_repo_name() -> None:
    assert derive_id("My_Repo.Name", "a" * 40) == "my-repo-name-aaaaaaaa"


def test_guess_languages_most_common_first() -> None:
    paths = ["a/Foo.java", "a/Bar.java", "a/baz.py"]
    assert guess_languages(paths) == ["java", "python"]


def test_guess_languages_returns_every_language_present() -> None:
    paths = ["a/mlkem.rs", "a/mlkem.py", "a/mlkem.pyi", "a/glue.rs"]
    assert guess_languages(paths) == ["rust", "python"]


def test_guess_languages_excludes_markup_and_data_formats() -> None:
    paths = ["a/Algo.java", "docs/notes.md", "README.md", "config.yaml", "data.json"]
    assert guess_languages(paths) == ["java"]


def test_guess_languages_no_match_returns_empty_list() -> None:
    assert guess_languages(["README.md", "LICENSE"]) == []


def test_guess_languages_empty_paths_returns_empty_list() -> None:
    assert guess_languages([]) == []


class _FakeGhClient:
    """Minimal fake GhClient returning one commit and its diff, for ingest_url tests."""

    def __init__(self, diff_text: str):
        self._diff_text = diff_text

    def get_json(self, path: str, model: type[_M]) -> _M:
        del path
        return cast(
            _M,
            model.model_validate(
                {
                    "sha": _SHA_B,
                    "commit": {"message": "Migrate to ML-KEM"},
                    "parents": [{"sha": _SHA_A}],
                }
            ),
        )

    def get_diff(self, path: str) -> str:
        del path
        return self._diff_text

    def get_file_content(self, repo_path: str, file_path: str, ref: str) -> bytes | None:
        del repo_path, file_path, ref
        return None


def _write_draft(instance_dir: Path, **overrides: object) -> None:
    instance_dir.mkdir(parents=True, exist_ok=True)
    fields: dict[str, object] = {
        "id": "some-id",
        "repo_url": "https://github.com/o/r",
        "languages": ["java"],
        "base_commit": _SHA_A,
        "gold_commit": _SHA_B,
        "gold_patch_path": "gold.patch",
        "test_patch_path": "test.patch",
        "problem_statement": "Migrate to ML-KEM.",
        "bucket": "assisted",
        "source_url": "https://github.com/o/r/commit/" + _SHA_B,
        "_todo": [],
        "_gold_paths": [],
        "_test_paths": [],
    }
    fields.update(overrides)
    InstanceDraft.model_validate(fields).write(instance_dir)
    (instance_dir / "gold.patch").write_text("")
    (instance_dir / "test.patch").write_text("")


def test_ingest_url_caches_raw_diff(tmp_path: Path) -> None:
    result = ingest_url(
        "https://github.com/o/r/commit/" + _SHA_B, tmp_path, gh=_FakeGhClient(_DIFF_V1)
    )
    assert (result.instance_dir / RAW_DIFF_FILENAME).read_text() == _DIFF_V1


def test_ingest_url_auto_fills_detected_crypto_change(tmp_path: Path) -> None:
    result = ingest_url(
        "https://github.com/o/r/commit/" + _SHA_B, tmp_path, gh=_FakeGhClient(_DIFF_V1)
    )
    instance = json.loads((result.instance_dir / DRAFT_FILENAME).read_text())
    assert instance["crypto_change"] == {"before": [], "after": ["ML-KEM"]}
    assert "crypto_change" not in result.todo_fields
    # fail_to_pass can only come from actually running tests (the harness), never from
    # ingest alone, regardless of what crypto_detect found.
    assert "fail_to_pass" in result.todo_fields
    # environment.yaml is always a required judgment call, written as a TODO scaffold.
    assert "environment" in result.todo_fields
    assert (result.instance_dir / ENVIRONMENT_FILENAME).is_file()
    assert "TODO" in (result.instance_dir / ENVIRONMENT_FILENAME).read_text()


def test_ingest_url_leaves_crypto_change_as_todo_when_nothing_detected(tmp_path: Path) -> None:
    plain_diff = (
        "diff --git a/README.md b/README.md\n"
        "index 111..222 100644\n"
        "--- a/README.md\n"
        "+++ b/README.md\n"
        "@@ -1 +1,2 @@\n"
        " hello\n"
        "+world\n"
    )
    result = ingest_url(
        "https://github.com/o/r/commit/" + _SHA_B, tmp_path, gh=_FakeGhClient(plain_diff)
    )
    assert "crypto_change" in result.todo_fields


def test_ingest_url_records_upstream_url_of_a_mirrored_source(tmp_path: Path) -> None:
    upstream = "git://git.tartarus.org/simon/putty.git"
    result = ingest_url(
        "https://github.com/pqme/simon___putty/commit/" + _SHA_B,
        tmp_path,
        gh=_FakeGhClient(_DIFF_V1),
        upstream_url=upstream,
    )
    instance = json.loads((result.instance_dir / DRAFT_FILENAME).read_text())
    assert instance["upstream_url"] == upstream
    assert result.id == "simon-putty-" + _SHA_B[:8]


def test_ingest_url_leaves_upstream_url_unset_by_default(tmp_path: Path) -> None:
    result = ingest_url(
        "https://github.com/o/r/commit/" + _SHA_B, tmp_path, gh=_FakeGhClient(_DIFF_V1)
    )
    assert json.loads((result.instance_dir / DRAFT_FILENAME).read_text())["upstream_url"] is None


def test_resplit_instance_rewrites_patches_and_paths(tmp_path: Path) -> None:
    instance_dir = tmp_path / "some-id"
    _write_draft(instance_dir, bucket="assisted")
    (instance_dir / RAW_DIFF_FILENAME).write_text(_DIFF_V1)

    result = resplit_instance(instance_dir)

    assert result.gold_paths == ("src/main/Algo.java",)
    assert result.test_paths == ("src/tests/AlgoTest.java",)
    assert "ML-KEM" in (instance_dir / "gold.patch").read_text()
    assert "AlgoTest" in (instance_dir / "test.patch").read_text()

    updated = json.loads((instance_dir / DRAFT_FILENAME).read_text())
    assert updated["_gold_paths"] == ["src/main/Algo.java"]
    assert updated["_test_paths"] == ["src/tests/AlgoTest.java"]
    # Human-filled-in fields are untouched by a resplit.
    assert updated["bucket"] == "assisted"


def test_resplit_instance_respects_extra_test_patterns(tmp_path: Path) -> None:
    instance_dir = tmp_path / "some-id"
    _write_draft(instance_dir)
    (instance_dir / RAW_DIFF_FILENAME).write_text(_DIFF_V1)

    result = resplit_instance(instance_dir, extra_test_patterns=[r"^src/main/"])

    assert result.gold_paths == ()
    assert set(result.test_paths) == {"src/main/Algo.java", "src/tests/AlgoTest.java"}


def test_ingest_url_records_the_split_patterns(tmp_path: Path) -> None:
    result = ingest_url(
        "https://github.com/o/r/commit/" + _SHA_B,
        tmp_path,
        gh=_FakeGhClient(_DIFF_V1),
        extra_test_patterns=[r"^src/main/"],
        extra_ignore_patterns=[r"^docs/"],
    )

    recorded = json.loads((result.instance_dir / DRAFT_FILENAME).read_text())
    assert recorded["_test_patterns"] == [r"^src/main/"]
    assert recorded["_ignore_patterns"] == [r"^docs/"]


def test_resplit_instance_reuses_the_patterns_recorded_at_ingest(tmp_path: Path) -> None:
    # pdfsign's held-out internal/testpki/ helper is a --test-pattern at ingest; a later
    # resplit without the flag must not move it back into gold.
    instance_dir = tmp_path / "some-id"
    _write_draft(instance_dir, _test_patterns=[r"^src/main/"])
    (instance_dir / RAW_DIFF_FILENAME).write_text(_DIFF_V1)

    result = resplit_instance(instance_dir)

    assert result.gold_paths == ()
    assert set(result.test_paths) == {"src/main/Algo.java", "src/tests/AlgoTest.java"}


def test_resplit_instance_records_the_union_of_recorded_and_new_patterns(tmp_path: Path) -> None:
    instance_dir = tmp_path / "some-id"
    _write_draft(instance_dir, _test_patterns=[r"^one/"], _ignore_patterns=[r"^docs/"])
    (instance_dir / RAW_DIFF_FILENAME).write_text(_DIFF_V1)

    resplit_instance(
        instance_dir,
        extra_test_patterns=[r"^one/", r"^two/"],
        extra_ignore_patterns=[r"^more/"],
    )

    updated = json.loads((instance_dir / DRAFT_FILENAME).read_text())
    assert updated["_test_patterns"] == [r"^one/", r"^two/"]
    assert updated["_ignore_patterns"] == [r"^docs/", r"^more/"]


def test_resplit_instance_without_recorded_patterns_behaves_as_before(tmp_path: Path) -> None:
    # Instances ingested before the patterns were recorded have no such keys.
    instance_dir = tmp_path / "some-id"
    _write_draft(instance_dir)
    raw = json.loads((instance_dir / DRAFT_FILENAME).read_text())
    del raw["_test_patterns"], raw["_ignore_patterns"]
    (instance_dir / DRAFT_FILENAME).write_text(json.dumps(raw))
    (instance_dir / RAW_DIFF_FILENAME).write_text(_DIFF_V1)

    result = resplit_instance(instance_dir)

    assert result.gold_paths == ("src/main/Algo.java",)


def test_resplit_instance_requires_cached_raw_diff(tmp_path: Path) -> None:
    instance_dir = tmp_path / "some-id"
    _write_draft(instance_dir)

    with pytest.raises(FileNotFoundError, match="raw.diff"):
        resplit_instance(instance_dir)
