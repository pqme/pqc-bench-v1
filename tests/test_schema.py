"""Unit tests for the Instance/Environment data model."""

import json

import pytest
from pydantic import HttpUrl, ValidationError

from pqcbench.schema import (
    Component,
    ComponentRole,
    ComponentSpec,
    CryptoChange,
    Environment,
    Instance,
    MigrationBucket,
    SplitProvenance,
    component_variant_id,
    functional_environment_json,
)

VALID_BASE_SHA = "a" * 40
VALID_GOLD_SHA = "b" * 40
REPO_URL = HttpUrl("https://github.com/keycloak/keycloak")


def _instance(
    *,
    id: str = "keycloak-akp-jwk",  # pylint: disable=redefined-builtin
    base_commit: str = VALID_BASE_SHA,
    bucket: MigrationBucket = MigrationBucket.ASSISTED,
    expect_declined: bool = False,
    fail_to_pass: list[str] | None = None,
    none_to_pass: list[str] | None = None,
) -> Instance:
    return Instance(
        id=id,
        repo_url=REPO_URL,
        languages=["java"],
        base_commit=base_commit,
        gold_commit=VALID_GOLD_SHA,
        gold_patch_path="gold.patch",
        test_patch_path="test.patch",
        problem_statement="Add ML-KEM support alongside the existing RSA/EC JWK types.",
        bucket=bucket,
        expect_declined=expect_declined,
        fail_to_pass=(
            fail_to_pass
            if fail_to_pass is not None
            else ["org.keycloak.jose.jwk.AKPJWKTest#testParse"]
        ),
        none_to_pass=none_to_pass if none_to_pass is not None else [],
    )


def test_valid_instance_round_trips_through_json() -> None:
    instance = _instance()
    restored = Instance.model_validate_json(instance.model_dump_json())
    assert restored == instance


def test_rejects_non_hex_sha() -> None:
    with pytest.raises(ValidationError, match="base_commit"):
        _instance(base_commit="not-a-sha")


def test_rejects_uppercase_id() -> None:
    with pytest.raises(ValidationError, match="id"):
        _instance(id="Keycloak-AKP-JWK")


def test_requires_fail_to_pass_unless_declined() -> None:
    with pytest.raises(ValidationError, match="fail_to_pass"):
        _instance(fail_to_pass=[])


def test_expect_declined_forbids_fail_to_pass() -> None:
    with pytest.raises(ValidationError, match="expect_declined"):
        _instance(
            bucket=MigrationBucket.REDESIGN,
            expect_declined=True,
            fail_to_pass=["some.Test#method"],
        )


def test_expect_declined_without_fail_to_pass_is_valid() -> None:
    instance = _instance(bucket=MigrationBucket.REDESIGN, expect_declined=True, fail_to_pass=[])
    assert instance.expect_declined is True


def test_bucket_values() -> None:
    assert [bucket.value for bucket in MigrationBucket] == [
        "mechanical",
        "assisted",
        "redesign",
        "native",
    ]


def test_native_bucket_is_a_valid_instance_bucket() -> None:
    instance = _instance(bucket=MigrationBucket.NATIVE)
    assert instance.bucket is MigrationBucket.NATIVE
    assert Instance.model_validate_json(instance.model_dump_json()).bucket == "native"


def test_none_to_pass_must_be_subset_of_fail_to_pass() -> None:
    with pytest.raises(ValidationError, match="none_to_pass"):
        _instance(
            fail_to_pass=["org.keycloak.jose.jwk.AKPJWKTest#testParse"],
            none_to_pass=["org.keycloak.jose.jwk.AKPJWKTest#testOther"],
        )


def test_none_to_pass_subset_of_fail_to_pass_is_valid() -> None:
    instance = _instance(
        fail_to_pass=["a.B#c", "a.B#d"],
        none_to_pass=["a.B#c"],
    )
    assert instance.none_to_pass == ["a.B#c"]


def test_contract_test_path_defaults_none() -> None:
    assert _instance().contract_test_path is None


def test_contract_test_path_round_trips() -> None:
    instance = Instance(
        **{
            **_instance().model_dump(),
            "contract_test_path": "contract.patch",
        }
    )
    restored = Instance.model_validate_json(instance.model_dump_json())
    assert restored.contract_test_path == "contract.patch"


def test_enrichment_patch_path_defaults_none() -> None:
    assert _instance().enrichment_patch_path is None


def test_enrichment_patch_path_round_trips() -> None:
    instance = Instance(
        **{
            **_instance().model_dump(),
            "enrichment_patch_path": "enrichment.patch",
        }
    )
    restored = Instance.model_validate_json(instance.model_dump_json())
    assert restored.enrichment_patch_path == "enrichment.patch"


def test_dependency_paths_defaults_empty() -> None:
    assert _instance().dependency_paths == ()


def test_dependency_paths_round_trips() -> None:
    instance = Instance(
        **{
            **_instance().model_dump(),
            "dependency_paths": ["third_party/liboqs", "lib/hpke/CMakeLists.txt"],
        }
    )
    restored = Instance.model_validate_json(instance.model_dump_json())
    assert restored.dependency_paths == ("third_party/liboqs", "lib/hpke/CMakeLists.txt")


def test_crypto_change_defaults_empty() -> None:
    instance = _instance()
    assert instance.crypto_change == CryptoChange(before=[], after=[])


def test_environment_requires_kebab_case_id() -> None:
    with pytest.raises(ValidationError, match="id"):
        Environment(
            id="Java17_Maven",
            description="Java 17 with Maven",
            base_image="eclipse-temurin:17-jdk",
            test_command="mvn test",
        )


def test_environment_valid() -> None:
    env = Environment(
        id="java17-maven",
        description="Java 17 with Maven",
        base_image="eclipse-temurin:17-jdk",
        test_command="mvn -pl {module} test -Dtest={test_ids}",
        tags=["java", "maven"],
    )
    assert env.id == "java17-maven"


def test_upstream_url_defaults_to_none_and_accepts_an_scp_style_remote() -> None:
    assert _instance().upstream_url is None
    remote = "git@git.example.org:simon/putty.git"
    instance = _instance().model_copy(update={"upstream_url": remote})
    assert Instance.model_validate_json(instance.model_dump_json()).upstream_url == remote


def _split(**overrides: object) -> SplitProvenance:
    fields: dict[str, object] = {
        "upstream_base_commit": VALID_BASE_SHA,
        "upstream_gold_commit": "c" * 40,
        "included": ["ML-DSA"],
        "excluded": ["ML-KEM"],
    }
    fields.update(overrides)
    return SplitProvenance.model_validate(fields)


def test_split_provenance_defaults_to_none_and_round_trips() -> None:
    assert _instance().split_provenance is None
    instance = Instance.model_validate(
        _instance().model_dump() | {"split_provenance": _split().model_dump()}
    )
    assert Instance.model_validate_json(instance.model_dump_json()) == instance
    assert instance.split_provenance is not None
    assert instance.split_provenance.included == ["ML-DSA"]


def test_split_provenance_rejects_short_upstream_sha() -> None:
    with pytest.raises(ValidationError, match="upstream_gold_commit"):
        _split(upstream_gold_commit="3379096")


def test_split_provenance_requires_included() -> None:
    with pytest.raises(ValidationError, match="included"):
        _split(included=[])


def test_split_provenance_rejects_unsplit_upstream_commits() -> None:
    unsplit = _split(upstream_gold_commit=VALID_GOLD_SHA).model_dump()
    with pytest.raises(ValidationError, match="nothing was split"):
        Instance.model_validate(_instance().model_dump() | {"split_provenance": unsplit})


def test_functional_environment_json_ignores_an_unset_warmup_command() -> None:
    # An environment without one keeps the image tag and discovery fingerprint it had
    # before the field existed.
    env = Environment(
        id="java17-maven",
        description="Java 17 + Maven",
        base_image="maven:3.9-eclipse-temurin-17",
        test_command="mvn -q test",
    )
    assert "warmup_command" not in json.loads(functional_environment_json(env))
    with_warmup = env.model_copy(update={"warmup_command": "mvn -q test -Dtest=NoSuchTest"})
    assert functional_environment_json(with_warmup) != functional_environment_json(env)


def _variant(**overrides: object) -> Instance:
    """A valid component variant of `keycloak-akp-jwk`, with `overrides` applied."""
    fields: dict[str, object] = {
        "id": "keycloak-akp-jwk-x-keygen",
        "parent_id": "keycloak-akp-jwk",
        "component": "keygen",
        "component_role": ComponentRole.KEYGEN,
        "hole_patch_path": "../keycloak-akp-jwk/holes/keygen.patch",
    }
    fields.update(overrides)
    return Instance.model_validate(_instance().model_dump() | fields)


def test_component_fields_default_to_none_on_a_whole_migration_instance() -> None:
    instance = _instance()
    assert instance.parent_id is None
    assert instance.component is None
    assert instance.component_role is None
    assert instance.hole_patch_path is None


def test_component_variant_round_trips_through_json() -> None:
    variant = _variant()
    assert Instance.model_validate_json(variant.model_dump_json()) == variant
    assert variant.component_role is ComponentRole.KEYGEN


def test_component_variant_role_is_optional() -> None:
    assert _variant(component_role=None).component_role is None


def test_component_variant_id_helper() -> None:
    assert component_variant_id("keycloak-akp-jwk", "keygen") == "keycloak-akp-jwk-x-keygen"


@pytest.mark.parametrize("missing", ["component", "hole_patch_path"])
def test_component_variant_requires_component_and_hole(missing: str) -> None:
    with pytest.raises(ValidationError, match=f"{missing} must be set too"):
        _variant(**{missing: None})


@pytest.mark.parametrize(
    "stray",
    [
        {"component": "keygen"},
        {"component_role": ComponentRole.SIGN},
        {"hole_patch_path": "holes/keygen.patch"},
    ],
)
def test_component_fields_require_a_parent(stray: dict[str, object]) -> None:
    with pytest.raises(ValidationError, match="set without parent_id"):
        Instance.model_validate(_instance().model_dump() | stray)


def test_component_variant_id_must_be_parent_plus_component() -> None:
    with pytest.raises(ValidationError, match="keycloak-akp-jwk-x-keygen"):
        _variant(id="keycloak-akp-jwk-keygen")
    with pytest.raises(ValidationError, match="keycloak-akp-jwk-x-keygen"):
        _variant(id="keycloak-akp-jwk")


@pytest.mark.parametrize("field", ["parent_id", "component"])
def test_component_variant_ids_must_be_kebab_case(field: str) -> None:
    with pytest.raises(ValidationError, match=f"{field} .* must be lowercase kebab-case"):
        _variant(**{field: "Not_Kebab"})


def test_component_variant_cannot_be_expect_declined() -> None:
    with pytest.raises(ValidationError, match="must not be expect_declined"):
        _variant(expect_declined=True, fail_to_pass=[])


def test_component_variant_still_requires_fail_to_pass() -> None:
    with pytest.raises(ValidationError, match="fail_to_pass must be non-empty"):
        _variant(fail_to_pass=[])


def test_component_role_values() -> None:
    assert {role.value for role in ComponentRole} == {
        "keygen",
        "encaps",
        "decaps",
        "sign",
        "verify",
        "primitives",
        "kdf",
        "key-encoding",
        "signature-encoding",
        "params",
        "api",
        "integration",
    }


def _component(**overrides: object) -> dict[str, object]:
    fields: dict[str, object] = {
        "id": "keygen",
        "role": "keygen",
        "description": "Key pair generation.",
        "hole_patch_path": "holes/keygen.patch",
    }
    fields.update(overrides)
    return fields


def test_component_spec_accepts_any_number_of_components_with_or_without_roles() -> None:
    components = [_component(id=f"part-{n}", hole_patch_path=f"holes/{n}.patch") for n in range(7)]
    components[0]["role"] = None
    spec = ComponentSpec.model_validate({"components": components})
    assert len(spec.components) == 7
    assert spec.components[0].role is None
    assert spec.components[1].role is ComponentRole.KEYGEN


def test_component_spec_round_trips_through_json() -> None:
    spec = ComponentSpec.model_validate({"components": [_component()]})
    assert ComponentSpec.model_validate_json(spec.model_dump_json()) == spec


def test_component_spec_requires_at_least_one_component() -> None:
    with pytest.raises(ValidationError):
        ComponentSpec.model_validate({"components": []})


def test_component_spec_rejects_duplicate_ids() -> None:
    components = [_component(), _component(hole_patch_path="holes/other.patch")]
    with pytest.raises(ValidationError, match=r"duplicate component id: \['keygen'\]"):
        ComponentSpec.model_validate({"components": components})


def test_component_spec_rejects_a_shared_hole_patch() -> None:
    components = [_component(), _component(id="encaps", role="encaps")]
    with pytest.raises(ValidationError, match="duplicate component hole_patch_path"):
        ComponentSpec.model_validate({"components": components})


def test_component_rejects_bad_id_unknown_role_and_unknown_field() -> None:
    with pytest.raises(ValidationError, match="lowercase kebab-case"):
        Component.model_validate(_component(id="Key_Gen"))
    with pytest.raises(ValidationError, match="role"):
        Component.model_validate(_component(role="decrypt"))
    with pytest.raises(ValidationError, match="tests"):
        Component.model_validate(_component(tests=["a"]))
