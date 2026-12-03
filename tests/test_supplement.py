"""Unit tests for the supplement.yaml scaffold and its merge into instance.json."""

from __future__ import annotations

import json
from pathlib import Path

from pqcbench.authoring.draft import DRAFT_FILENAME, InstanceDraft
from pqcbench.authoring.supplement import SUPPLEMENT_FILENAME, Supplement, merge_supplement
from pqcbench.schema import CryptoChange, SplitProvenance

_SHA_A = "a" * 40
_SHA_B = "b" * 40

_VALID_ENVIRONMENT_YAML = (
    "id: java17-maven\n"
    "description: Java 17 + Maven\n"
    "base_image: maven:3.9-eclipse-temurin-17\n"
    "test_command: mvn -q test\n"
)
_TODO_ENVIRONMENT_YAML = "id: TODO\ndescription: TODO\nbase_image: TODO\ntest_command: TODO\n"


def _write_draft(instance_dir: Path, todo: list[str]) -> None:
    instance_dir.mkdir(parents=True, exist_ok=True)
    InstanceDraft(
        id="some-id",
        repo_url="https://github.com/o/r",
        languages=[],
        base_commit=_SHA_A,
        gold_commit=_SHA_B,
        gold_patch_path="gold.patch",
        test_patch_path="test.patch",
        problem_statement="Migrate to ML-KEM.",
        bucket="TODO",
        source_url="https://github.com/o/r/commit/" + _SHA_B,
        _todo=todo,
        _gold_paths=[],
        _test_paths=[],
    ).write(instance_dir)


def test_supplement_defaults_all_empty() -> None:
    supplement = Supplement()
    assert supplement.languages == []
    assert supplement.bucket == ""
    assert supplement.crypto_change.before == []
    assert supplement.fail_to_pass == []
    assert not supplement.is_filled("bucket")


def test_supplement_write_read_round_trip(tmp_path: Path) -> None:
    Supplement(bucket="assisted").write(tmp_path)
    assert (tmp_path / SUPPLEMENT_FILENAME).is_file()

    read_back = Supplement.read(tmp_path)
    assert read_back.bucket == "assisted"
    assert read_back.is_filled("bucket")
    assert not read_back.is_filled("languages")


def test_merge_supplement_overlays_filled_fields_and_clears_todo(tmp_path: Path) -> None:
    instance_dir = tmp_path / "some-id"
    _write_draft(instance_dir, todo=["languages", "bucket", "fail_to_pass", "crypto_change"])
    Supplement(
        languages=["java"],
        bucket="assisted",
        fail_to_pass=["org.example.FooTest#bar"],
    ).write(instance_dir)

    filled = merge_supplement(instance_dir)

    assert set(filled) == {"languages", "bucket", "fail_to_pass"}
    updated = json.loads((instance_dir / DRAFT_FILENAME).read_text())
    assert updated["languages"] == ["java"]
    assert updated["bucket"] == "assisted"
    assert updated["fail_to_pass"] == ["org.example.FooTest#bar"]
    # crypto_change was never filled in the supplement, so it stays in _todo.
    assert updated["_todo"] == ["crypto_change"]


def test_merge_supplement_dependency_paths(tmp_path: Path) -> None:
    instance_dir = tmp_path / "some-id"
    _write_draft(instance_dir, todo=["bucket", "dependency_paths"])
    Supplement(dependency_paths=["third_party/liboqs", "lib/hpke/CMakeLists.txt"]).write(
        instance_dir
    )

    filled = merge_supplement(instance_dir)

    assert filled == ["dependency_paths"]
    updated = json.loads((instance_dir / DRAFT_FILENAME).read_text())
    assert updated["dependency_paths"] == ["third_party/liboqs", "lib/hpke/CMakeLists.txt"]
    assert updated["_todo"] == ["bucket"]


def test_merge_supplement_with_nothing_filled_is_a_no_op(tmp_path: Path) -> None:
    instance_dir = tmp_path / "some-id"
    _write_draft(instance_dir, todo=["bucket"])
    Supplement().write(instance_dir)

    filled = merge_supplement(instance_dir)

    assert filled == []
    updated = json.loads((instance_dir / DRAFT_FILENAME).read_text())
    assert updated["_todo"] == ["bucket"]
    assert updated["bucket"] == "TODO"


def test_merge_supplement_picks_up_contract_patch_file(tmp_path: Path) -> None:
    instance_dir = tmp_path / "some-id"
    _write_draft(instance_dir, todo=[])
    Supplement().write(instance_dir)
    (instance_dir / "contract.patch").write_text("diff --git a/X.java b/X.java\n")

    filled = merge_supplement(instance_dir)

    assert filled == ["contract_test_path"]
    updated = json.loads((instance_dir / DRAFT_FILENAME).read_text())
    assert updated["contract_test_path"] == "contract.patch"


def test_merge_supplement_leaves_explicit_contract_test_path_alone(tmp_path: Path) -> None:
    instance_dir = tmp_path / "some-id"
    _write_draft(instance_dir, todo=[])
    Supplement().write(instance_dir)
    (instance_dir / DRAFT_FILENAME).write_text(
        json.dumps(
            {
                **json.loads((instance_dir / DRAFT_FILENAME).read_text()),
                "contract_test_path": "custom/contract.patch",
            }
        )
    )
    (instance_dir / "contract.patch").write_text("diff --git a/X.java b/X.java\n")

    filled = merge_supplement(instance_dir)

    assert filled == []
    updated = json.loads((instance_dir / DRAFT_FILENAME).read_text())
    assert updated["contract_test_path"] == "custom/contract.patch"


def test_merge_supplement_without_contract_patch_file_is_a_no_op(tmp_path: Path) -> None:
    instance_dir = tmp_path / "some-id"
    _write_draft(instance_dir, todo=[])
    Supplement().write(instance_dir)

    filled = merge_supplement(instance_dir)

    assert filled == []


def test_merge_supplement_picks_up_enrichment_patch_file(tmp_path: Path) -> None:
    instance_dir = tmp_path / "some-id"
    _write_draft(instance_dir, todo=[])
    Supplement().write(instance_dir)
    (instance_dir / "enrichment.patch").write_text("diff --git a/X.java b/X.java\n")

    filled = merge_supplement(instance_dir)

    assert filled == ["enrichment_patch_path"]
    updated = json.loads((instance_dir / DRAFT_FILENAME).read_text())
    assert updated["enrichment_patch_path"] == "enrichment.patch"


def test_merge_supplement_leaves_explicit_enrichment_patch_path_alone(tmp_path: Path) -> None:
    instance_dir = tmp_path / "some-id"
    _write_draft(instance_dir, todo=[])
    Supplement().write(instance_dir)
    (instance_dir / DRAFT_FILENAME).write_text(
        json.dumps(
            {
                **json.loads((instance_dir / DRAFT_FILENAME).read_text()),
                "enrichment_patch_path": "custom/enrichment.patch",
            }
        )
    )
    (instance_dir / "enrichment.patch").write_text("diff --git a/X.java b/X.java\n")

    filled = merge_supplement(instance_dir)

    assert filled == []
    updated = json.loads((instance_dir / DRAFT_FILENAME).read_text())
    assert updated["enrichment_patch_path"] == "custom/enrichment.patch"


def test_merge_supplement_without_enrichment_patch_file_is_a_no_op(tmp_path: Path) -> None:
    instance_dir = tmp_path / "some-id"
    _write_draft(instance_dir, todo=[])
    Supplement().write(instance_dir)

    filled = merge_supplement(instance_dir)

    assert filled == []


def test_merge_supplement_crypto_change(tmp_path: Path) -> None:
    instance_dir = tmp_path / "some-id"
    _write_draft(instance_dir, todo=["crypto_change"])
    Supplement(crypto_change=CryptoChange(before=["RSA-2048"], after=["ML-KEM-768"])).write(
        instance_dir
    )

    filled = merge_supplement(instance_dir)

    assert filled == ["crypto_change"]
    updated = json.loads((instance_dir / DRAFT_FILENAME).read_text())
    assert updated["crypto_change"] == {"before": ["RSA-2048"], "after": ["ML-KEM-768"]}
    assert updated["_todo"] == []


def test_merge_supplement_clears_environment_todo_once_valid(tmp_path: Path) -> None:
    instance_dir = tmp_path / "some-id"
    _write_draft(instance_dir, todo=["environment", "bucket"])
    Supplement().write(instance_dir)
    (instance_dir / "environment.yaml").write_text(_VALID_ENVIRONMENT_YAML)

    filled = merge_supplement(instance_dir)

    assert filled == ["environment"]
    updated = json.loads((instance_dir / DRAFT_FILENAME).read_text())
    assert updated["_todo"] == ["bucket"]


def test_merge_supplement_leaves_environment_todo_while_still_a_todo_scaffold(
    tmp_path: Path,
) -> None:
    instance_dir = tmp_path / "some-id"
    _write_draft(instance_dir, todo=["environment", "bucket"])
    Supplement().write(instance_dir)
    (instance_dir / "environment.yaml").write_text(_TODO_ENVIRONMENT_YAML)

    filled = merge_supplement(instance_dir)

    assert "environment" not in filled
    updated = json.loads((instance_dir / DRAFT_FILENAME).read_text())
    assert "environment" in updated["_todo"]


def test_merge_supplement_split_provenance(tmp_path: Path) -> None:
    instance_dir = tmp_path / "some-id"
    _write_draft(instance_dir, todo=["bucket"])
    split = SplitProvenance(
        upstream_base_commit=_SHA_A,
        upstream_gold_commit="c" * 40,
        included=["ML-KEM"],
        excluded=["ML-DSA"],
    )
    upstream = "https://github.com/openwallet-foundation/multipaz"
    Supplement(upstream_url=upstream, split_provenance=split).write(instance_dir)

    filled = merge_supplement(instance_dir)

    assert filled == ["upstream_url", "split_provenance"]
    updated = json.loads((instance_dir / DRAFT_FILENAME).read_text())
    assert SplitProvenance.model_validate(updated["split_provenance"]) == split
    assert updated["upstream_url"] == upstream
    assert updated["_todo"] == ["bucket"]


def test_merge_supplement_problem_statement_overrides_ingest_draft(tmp_path: Path) -> None:
    instance_dir = tmp_path / "some-id"
    _write_draft(instance_dir, todo=["bucket"])
    statement = "feat: add ML-KEM-768 key exchange to some-lib\n\nSupport the new KEX."
    Supplement(problem_statement=statement).write(instance_dir)

    filled = merge_supplement(instance_dir)

    assert filled == ["problem_statement"]
    updated = json.loads((instance_dir / DRAFT_FILENAME).read_text())
    assert updated["problem_statement"] == statement
    assert updated["_todo"] == ["bucket"]


def test_merge_supplement_empty_problem_statement_keeps_ingest_draft(tmp_path: Path) -> None:
    instance_dir = tmp_path / "some-id"
    _write_draft(instance_dir, todo=["bucket"])
    Supplement(bucket="assisted").write(instance_dir)

    merge_supplement(instance_dir)

    assert json.loads((instance_dir / DRAFT_FILENAME).read_text())["problem_statement"] == (
        "Migrate to ML-KEM."
    )
