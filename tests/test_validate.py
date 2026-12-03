"""Unit tests for `pqcbench validate`'s draft-instance checking."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from pqcbench.authoring.discover import compute_discovery_fingerprint
from pqcbench.authoring.validate import (
    check_freshness,
    load_instance,
    load_instance_for_discovery,
    read_test_patch_text,
    validate_instance_dir,
)
from pqcbench.schema import Environment

_SHA_A = "a" * 40
_SHA_B = "b" * 40

_ENVIRONMENT_YAML = (
    "id: java17-maven\n"
    "description: Java 17 + Maven\n"
    "base_image: maven:3.9-eclipse-temurin-17\n"
    "build_command: mvn -q install\n"
    "test_command: mvn -q test\n"
)


def _write_instance(instance_dir: Path, **overrides: object) -> None:
    instance_dir.mkdir(parents=True, exist_ok=True)
    fields: dict[str, object] = {
        "id": "keycloak-df76eea1",
        "repo_url": "https://github.com/keycloak/keycloak",
        "languages": ["java"],
        "base_commit": _SHA_A,
        "gold_commit": _SHA_B,
        "gold_patch_path": "gold.patch",
        "test_patch_path": "test.patch",
        "problem_statement": "Add ML-KEM support.",
        "bucket": "assisted",
        "expect_declined": False,
        "fail_to_pass": ["org.keycloak.jose.jwk.AKPJWKTest#testParse"],
        "pass_to_pass": [],
        "crypto_change": {"before": [], "after": []},
        "source_url": "https://github.com/keycloak/keycloak/commit/" + _SHA_B,
        "_todo": [],
        "_gold_paths": [],
        "_test_paths": [],
    }
    fields.update(overrides)
    (instance_dir / "instance.json").write_text(json.dumps(fields))
    (instance_dir / "raw.diff").write_text("diff --git a/x b/x\n")
    (instance_dir / "gold.patch").write_text("diff --git a/x b/x\n")
    (instance_dir / "test.patch").write_text("diff --git a/y b/y\n")
    (instance_dir / "environment.yaml").write_text(_ENVIRONMENT_YAML)


def test_valid_instance_passes(tmp_path: Path) -> None:
    instance_dir = tmp_path / "keycloak-df76eea1"
    _write_instance(instance_dir)

    result = validate_instance_dir(instance_dir)

    assert result.ok is True
    assert result.errors == ()


def test_remaining_todo_fails(tmp_path: Path) -> None:
    instance_dir = tmp_path / "keycloak-df76eea1"
    _write_instance(instance_dir, _todo=["environment", "bucket"])

    result = validate_instance_dir(instance_dir)

    assert result.ok is False
    assert any("_todo" in error or "environment" in error for error in result.errors)


def test_placeholder_bucket_fails_schema_validation(tmp_path: Path) -> None:
    instance_dir = tmp_path / "keycloak-df76eea1"
    _write_instance(instance_dir, bucket="TODO")

    result = validate_instance_dir(instance_dir)

    assert result.ok is False
    assert any("bucket" in error for error in result.errors)


def test_missing_patch_file_fails(tmp_path: Path) -> None:
    instance_dir = tmp_path / "keycloak-df76eea1"
    _write_instance(instance_dir)
    (instance_dir / "gold.patch").unlink()

    result = validate_instance_dir(instance_dir)

    assert result.ok is False
    assert any("gold_patch_path" in error for error in result.errors)


def test_read_test_patch_text_is_test_patch_alone_without_enrichment(tmp_path: Path) -> None:
    instance_dir = tmp_path / "keycloak-df76eea1"
    _write_instance(instance_dir)
    instance = load_instance(instance_dir)

    assert read_test_patch_text(instance, instance_dir) == "diff --git a/y b/y\n"


def test_read_test_patch_text_appends_enrichment_patch(tmp_path: Path) -> None:
    instance_dir = tmp_path / "keycloak-df76eea1"
    _write_instance(instance_dir, enrichment_patch_path="enrichment.patch")
    (instance_dir / "enrichment.patch").write_text("diff --git a/z b/z\n")
    instance = load_instance(instance_dir)

    assert read_test_patch_text(instance, instance_dir) == (
        "diff --git a/y b/y\ndiff --git a/z b/z\n"
    )


def test_missing_enrichment_patch_file_fails(tmp_path: Path) -> None:
    instance_dir = tmp_path / "keycloak-df76eea1"
    _write_instance(instance_dir, enrichment_patch_path="enrichment.patch")

    result = validate_instance_dir(instance_dir)

    assert result.ok is False
    assert any("enrichment_patch_path" in error for error in result.errors)


def test_load_instance_returns_real_instance(tmp_path: Path) -> None:
    instance_dir = tmp_path / "keycloak-df76eea1"
    _write_instance(instance_dir)

    instance = load_instance(instance_dir)

    assert instance.id == "keycloak-df76eea1"


def test_load_instance_for_discovery_allows_empty_fail_to_pass(tmp_path: Path) -> None:
    instance_dir = tmp_path / "keycloak-df76eea1"
    _write_instance(instance_dir, fail_to_pass=[])

    instance = load_instance_for_discovery(instance_dir)

    assert instance.fail_to_pass == ["__pending_discovery__"]


def test_load_instance_for_discovery_still_validates_other_fields(tmp_path: Path) -> None:
    instance_dir = tmp_path / "keycloak-df76eea1"
    _write_instance(instance_dir, fail_to_pass=[], bucket="TODO")

    with pytest.raises(ValidationError, match="bucket"):
        load_instance_for_discovery(instance_dir)


def _env() -> Environment:
    return Environment(
        id="java17-maven",
        description="Java 17 + Maven",
        base_image="maven:3.9-eclipse-temurin-17",
        build_command="mvn -q install",
        test_command="mvn -q test",
    )


def test_check_freshness_none_when_fingerprint_unset(tmp_path: Path) -> None:
    instance_dir = tmp_path / "keycloak-df76eea1"
    _write_instance(instance_dir)
    instance = load_instance(instance_dir)

    assert instance.discovery_fingerprint is None
    assert check_freshness(instance, instance_dir) is None


def test_check_freshness_none_when_fingerprint_matches(tmp_path: Path) -> None:
    fingerprint = compute_discovery_fingerprint(
        "diff --git a/x b/x\n", "diff --git a/x b/x\n", "diff --git a/y b/y\n", _env()
    )
    instance_dir = tmp_path / "keycloak-df76eea1"
    _write_instance(instance_dir, discovery_fingerprint=fingerprint)
    instance = load_instance(instance_dir)

    assert check_freshness(instance, instance_dir) is None


def test_check_freshness_flags_a_changed_gold_patch(tmp_path: Path) -> None:
    fingerprint = compute_discovery_fingerprint(
        "diff --git a/x b/x\n", "diff --git a/x b/x\n", "diff --git a/y b/y\n", _env()
    )
    instance_dir = tmp_path / "keycloak-df76eea1"
    _write_instance(instance_dir, discovery_fingerprint=fingerprint)
    (instance_dir / "gold.patch").write_text("diff --git a/x b/x\n+changed\n")
    instance = load_instance(instance_dir)

    staleness = check_freshness(instance, instance_dir)

    assert staleness is not None
    assert "stale" in staleness
    assert "discover-tests" in staleness


def test_check_freshness_flags_a_changed_raw_diff(tmp_path: Path) -> None:
    fingerprint = compute_discovery_fingerprint(
        "diff --git a/x b/x\n", "diff --git a/x b/x\n", "diff --git a/y b/y\n", _env()
    )
    instance_dir = tmp_path / "keycloak-df76eea1"
    _write_instance(instance_dir, discovery_fingerprint=fingerprint)
    (instance_dir / "raw.diff").write_text("diff --git a/x b/x\n+something new upstream\n")
    instance = load_instance(instance_dir)

    staleness = check_freshness(instance, instance_dir)

    assert staleness is not None
    assert "stale" in staleness


def test_check_freshness_ignores_a_changed_contract_patch(tmp_path: Path) -> None:
    # contract.patch never contributes to fail_to_pass/none_to_pass/pass_to_pass (see
    # CONTRACT_PATCH_GUIDE.md), so changing it must not flag discovery_fingerprint stale.
    fingerprint = compute_discovery_fingerprint(
        "diff --git a/x b/x\n", "diff --git a/x b/x\n", "diff --git a/y b/y\n", _env()
    )
    instance_dir = tmp_path / "keycloak-df76eea1"
    _write_instance(
        instance_dir, discovery_fingerprint=fingerprint, contract_test_path="contract.patch"
    )
    (instance_dir / "contract.patch").write_text("diff --git a/z b/z\n")
    instance = load_instance(instance_dir)

    assert check_freshness(instance, instance_dir) is None


def test_check_freshness_flags_an_unresolvable_env(tmp_path: Path) -> None:
    fingerprint = compute_discovery_fingerprint(
        "diff --git a/x b/x\n", "diff --git a/x b/x\n", "diff --git a/y b/y\n", _env()
    )
    instance_dir = tmp_path / "keycloak-df76eea1"
    _write_instance(instance_dir, discovery_fingerprint=fingerprint)
    (instance_dir / "environment.yaml").unlink()
    instance = load_instance(instance_dir)

    staleness = check_freshness(instance, instance_dir)

    assert staleness is not None
    assert "cannot check discovery freshness" in staleness


def test_validate_instance_dir_skips_freshness_by_default(tmp_path: Path) -> None:
    fingerprint = compute_discovery_fingerprint("STALE-RAW", "STALE-GOLD", "STALE-TEST", _env())
    instance_dir = tmp_path / "keycloak-df76eea1"
    _write_instance(instance_dir, discovery_fingerprint=fingerprint)

    result = validate_instance_dir(instance_dir)

    assert result.ok is True


def test_validate_instance_dir_reports_staleness_with_check_staleness(tmp_path: Path) -> None:
    fingerprint = compute_discovery_fingerprint("STALE-RAW", "STALE-GOLD", "STALE-TEST", _env())
    instance_dir = tmp_path / "keycloak-df76eea1"
    _write_instance(instance_dir, discovery_fingerprint=fingerprint)

    result = validate_instance_dir(instance_dir, check_staleness=True)

    assert result.ok is False
    assert any("stale" in error for error in result.errors)


def test_missing_environment_yaml_fails(tmp_path: Path) -> None:
    instance_dir = tmp_path / "keycloak-df76eea1"
    _write_instance(instance_dir)
    (instance_dir / "environment.yaml").unlink()

    result = validate_instance_dir(instance_dir)

    assert result.ok is False
    assert any("environment.yaml" in error for error in result.errors)


def test_invalid_environment_yaml_fails(tmp_path: Path) -> None:
    instance_dir = tmp_path / "keycloak-df76eea1"
    _write_instance(instance_dir)
    (instance_dir / "environment.yaml").write_text(
        "id: TODO\ndescription: TODO\nbase_image: TODO\ntest_command: TODO\n"
    )

    result = validate_instance_dir(instance_dir)

    assert result.ok is False
    assert any("environment.yaml" in error for error in result.errors)


def test_graded_rust_doc_tests_are_a_validation_error() -> None:
    from pqcbench.authoring.validate import embedded_test_problems
    from tests.test_components import _instance

    doc_test = "src/sha3/mod.rs - hazardous::hash::sha3#sha3_224 (line 34)"
    instance = _instance("lib", ["kem::mlkem#roundtrip"]).model_copy(
        update={"pass_to_pass": [doc_test]}
    )
    assert "doc test" in embedded_test_problems(instance)[0]
    clean = instance.model_copy(update={"pass_to_pass": ["hazardous::hash::sha3#test_full_round"]})
    assert embedded_test_problems(clean) == []
