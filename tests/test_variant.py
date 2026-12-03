"""Unit tests for deriving a component variant from a parent instance, and for the
variant-aware loading/validation/freshness that follows from it."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from pqcbench.authoring.components import reverse_patch
from pqcbench.authoring.discover import compute_discovery_fingerprint
from pqcbench.authoring.draft import DRAFT_FILENAME, InstanceDraft
from pqcbench.authoring.environments import load_environment
from pqcbench.authoring.patch_stats import instance_stats_row
from pqcbench.authoring.supplement import SUPPLEMENT_FILENAME
from pqcbench.authoring.validate import (
    check_freshness,
    check_variant_consistency,
    instance_dependency_patch,
    load_instance,
    load_instance_for_discovery,
    read_provided_patch_texts,
    read_raw_diff_text,
    read_test_patch_text,
    validate_instance_dir,
)
from pqcbench.authoring.variant import (
    derive_variant,
    own_test_check_inputs,
    reusable_gold_passing,
)
from pqcbench.schema import ComponentRole, Instance
from tests.variant_fixtures import (
    COMPONENTS,
    ENVIRONMENT_YAML,
    GOLD,
    HOLE,
    SHA_A,
    SHA_B,
    TESTS,
    finish_variant,
    write_parent,
)

SHA_A = "a" * 40
SHA_B = "b" * 40


def test_derive_variant_writes_a_variant_that_links_back_to_its_parent(tmp_path: Path) -> None:
    parent_dir = write_parent(tmp_path)

    variant_dir = derive_variant(tmp_path, parent_dir.name, "keygen")

    assert variant_dir == tmp_path / "instances" / "lib-1234abcd-x-keygen"
    draft = InstanceDraft.model_validate_json((variant_dir / DRAFT_FILENAME).read_text())
    assert draft.id == "lib-1234abcd-x-keygen"
    assert draft.parent_id == "lib-1234abcd"
    assert draft.component == "keygen"
    assert draft.component_role is ComponentRole.KEYGEN
    assert draft.hole_patch_path == "../lib-1234abcd/holes/keygen.patch"
    assert draft.test_patch_path == "../lib-1234abcd/test.patch"
    assert draft.gold_patch_path == "gold.patch"
    assert draft.todo == ["fail_to_pass"]
    # Carried over from the parent.
    assert (draft.repo_url, draft.base_commit, draft.gold_commit) == (
        "https://github.com/o/r",
        SHA_A,
        SHA_B,
    )
    assert draft.bucket == "native"
    assert draft.crypto_change.after == ["ML-KEM"]
    assert draft.upstream_url == "https://example.org/o/r.git"
    assert draft.dependency_paths == ["vendor/pin.lock"]
    # Measured later, never copied.
    assert (draft.fail_to_pass, draft.none_to_pass, draft.pass_to_pass) == ([], [], [])
    assert draft.discovery_fingerprint is None
    assert draft.contract_test_path is None
    assert "`keygen` part. Generating a key pair." in draft.problem_statement
    assert draft.problem_statement.startswith("Add ML-KEM-768.")


def test_derive_variant_gold_patch_is_the_reverse_of_the_hole(tmp_path: Path) -> None:
    write_parent(tmp_path)
    variant_dir = derive_variant(tmp_path, "lib-1234abcd", "keygen")
    assert (variant_dir / "gold.patch").read_text() == reverse_patch(HOLE)


def test_derive_variant_inherits_the_parents_environment_and_scaffolds_a_supplement(
    tmp_path: Path,
) -> None:
    write_parent(tmp_path)
    variant_dir = derive_variant(tmp_path, "lib-1234abcd", "keygen")
    # No copy to drift: the variant reads the parent's file.
    assert not (variant_dir / "environment.yaml").exists()
    assert load_environment(variant_dir) == load_environment(tmp_path / "instances/lib-1234abcd")
    assert (variant_dir / SUPPLEMENT_FILENAME).is_file()


def test_a_variant_follows_a_change_to_the_parents_environment(tmp_path: Path) -> None:
    parent_dir = write_parent(tmp_path)
    variant_dir = derive_variant(tmp_path, "lib-1234abcd", "keygen")
    finish_variant(variant_dir, discovery_fingerprint=_variant_fingerprint(variant_dir))
    variant = load_instance_for_discovery(variant_dir)
    assert check_freshness(variant, variant_dir) is None

    (parent_dir / "environment.yaml").write_text(
        ENVIRONMENT_YAML.replace("rust:1.90-slim", "rust:1.91-slim")
    )

    assert load_environment(variant_dir).base_image == "rust:1.91-slim"
    assert check_freshness(variant, variant_dir) is not None


def test_load_environment_for_a_variant_whose_parent_has_none_names_the_parents_path(
    tmp_path: Path,
) -> None:
    parent_dir = write_parent(tmp_path)
    variant_dir = derive_variant(tmp_path, "lib-1234abcd", "keygen")
    (parent_dir / "environment.yaml").unlink()
    with pytest.raises(FileNotFoundError, match="lib-1234abcd/environment.yaml"):
        load_environment(variant_dir)
    with pytest.raises(FileNotFoundError):
        load_environment(tmp_path / "instances" / "nowhere")


def test_a_variant_environment_may_only_change_how_tests_run(tmp_path: Path) -> None:
    write_parent(tmp_path)
    variant_dir = derive_variant(tmp_path, "lib-1234abcd", "keygen")
    env_file = variant_dir / "environment.yaml"

    env_file.write_text(
        ENVIRONMENT_YAML.replace("cargo test", "cargo test keygen") + "timeout_seconds: 60\n"
    )
    assert not _consistency(variant_dir)

    env_file.write_text(
        ENVIRONMENT_YAML.replace("rust:1.90-slim", "rust:1.91-slim").replace(
            "cargo build", "cargo build --release"
        )
    )
    (error,) = _consistency(variant_dir)
    assert "base_image, build_command" in error
    assert "only change how tests run" in error


def test_derive_variant_leaves_the_parent_untouched(tmp_path: Path) -> None:
    parent_dir = write_parent(tmp_path)
    before = {p.name: p.read_text() for p in parent_dir.iterdir() if p.is_file()}
    derive_variant(tmp_path, "lib-1234abcd", "keygen")
    assert {p.name: p.read_text() for p in parent_dir.iterdir() if p.is_file()} == before


def test_derive_variant_refuses_to_overwrite_without_force(tmp_path: Path) -> None:
    write_parent(tmp_path)
    derive_variant(tmp_path, "lib-1234abcd", "keygen")
    with pytest.raises(FileExistsError, match="--force"):
        derive_variant(tmp_path, "lib-1234abcd", "keygen")


def test_derive_variant_force_keeps_hand_authored_files_and_drops_measurements(
    tmp_path: Path,
) -> None:
    write_parent(tmp_path)
    variant_dir = derive_variant(tmp_path, "lib-1234abcd", "keygen")
    (variant_dir / "environment.yaml").write_text(ENVIRONMENT_YAML + "timeout_seconds: 60\n")
    (variant_dir / "enrichment.patch").write_text("ENRICH")
    finish_variant(variant_dir)

    derive_variant(tmp_path, "lib-1234abcd", "keygen", force=True)

    assert load_environment(variant_dir).timeout_seconds == 60
    draft = InstanceDraft.model_validate_json((variant_dir / DRAFT_FILENAME).read_text())
    assert draft.fail_to_pass == []
    assert draft.todo == ["fail_to_pass"]
    assert draft.enrichment_patch_path == "enrichment.patch"


def test_derive_variant_rejects_what_cannot_have_variants(tmp_path: Path) -> None:
    write_parent(tmp_path)
    variant_dir = derive_variant(tmp_path, "lib-1234abcd", "keygen")
    with pytest.raises(ValueError, match="itself a component variant"):
        derive_variant(tmp_path, variant_dir.name, "keygen")
    with pytest.raises(ValueError, match="no component 'decaps'"):
        derive_variant(tmp_path, "lib-1234abcd", "decaps")

    write_parent(tmp_path, "declined-1", expect_declined=True, fail_to_pass=[])
    with pytest.raises(ValueError, match="expect_declined"):
        derive_variant(tmp_path, "declined-1", "keygen")


def test_derive_variant_needs_the_hole_file_and_a_reversible_hole(tmp_path: Path) -> None:
    parent_dir = write_parent(tmp_path)
    (parent_dir / "holes" / "keygen.patch").unlink()
    with pytest.raises(FileNotFoundError, match="hole patch"):
        derive_variant(tmp_path, "lib-1234abcd", "keygen")

    (parent_dir / "holes" / "keygen.patch").write_text("diff --git a/x b/x\nGIT binary patch\n")
    with pytest.raises(ValueError, match="binary"):
        derive_variant(tmp_path, "lib-1234abcd", "keygen")
    assert not (tmp_path / "instances" / "lib-1234abcd-x-keygen").exists()


def test_variant_reads_its_shared_files_from_the_parent(tmp_path: Path) -> None:
    parent_dir = write_parent(tmp_path, enrichment_patch_path="enrichment.patch")
    (parent_dir / "enrichment.patch").write_text("PARENT-ENRICH")
    variant_dir = derive_variant(tmp_path, "lib-1234abcd", "keygen")
    (variant_dir / "enrichment.patch").write_text("OWN-ENRICH")
    variant = load_instance_for_discovery(variant_dir)

    assert read_raw_diff_text(variant, variant_dir) == "RAW"
    assert read_provided_patch_texts(variant, variant_dir) == (GOLD, HOLE)
    # parent's test.patch, parent's enrichment, then the variant's own.
    assert read_test_patch_text(variant, variant_dir) == TESTS + "PARENT-ENRICH"
    own = variant.model_copy(update={"enrichment_patch_path": "enrichment.patch"})
    assert read_test_patch_text(own, variant_dir) == TESTS + "PARENT-ENRICH" + "OWN-ENRICH"


def test_a_whole_migration_instance_reads_as_before(tmp_path: Path) -> None:
    parent_dir = write_parent(tmp_path)
    parent = load_instance(parent_dir)
    assert read_provided_patch_texts(parent, parent_dir) == ()
    assert read_raw_diff_text(parent, parent_dir) == "RAW"
    assert read_test_patch_text(parent, parent_dir) == TESTS


def test_variant_gets_no_separate_dependency_patch(tmp_path: Path) -> None:
    parent_dir = write_parent(tmp_path)
    variant_dir = derive_variant(tmp_path, "lib-1234abcd", "keygen")
    finish_variant(variant_dir)
    manifest = "diff --git a/Cargo.toml b/Cargo.toml\n--- a/Cargo.toml\n+++ b/Cargo.toml\n"
    assert instance_dependency_patch(load_instance(parent_dir), manifest) != ""
    assert instance_dependency_patch(load_instance(variant_dir), manifest) == ""


def test_a_finished_variant_validates(tmp_path: Path) -> None:
    write_parent(tmp_path)
    variant_dir = derive_variant(tmp_path, "lib-1234abcd", "keygen")

    pending = validate_instance_dir(variant_dir)
    assert not pending.ok
    assert any("_todo" in error for error in pending.errors)

    finish_variant(variant_dir)
    assert validate_instance_dir(variant_dir).errors == ()


def test_variant_with_a_missing_hole_file_is_reported(tmp_path: Path) -> None:
    parent_dir = write_parent(tmp_path)
    variant_dir = derive_variant(tmp_path, "lib-1234abcd", "keygen")
    finish_variant(variant_dir)
    (parent_dir / "holes" / "keygen.patch").unlink()
    result = validate_instance_dir(variant_dir)
    assert any("hole_patch_path" in error and "does not exist" in error for error in result.errors)


def _consistency(variant_dir: Path) -> list[str]:
    return check_variant_consistency(load_instance_for_discovery(variant_dir), variant_dir)


def test_consistency_flags_a_gold_patch_that_no_longer_matches_the_hole(tmp_path: Path) -> None:
    parent_dir = write_parent(tmp_path)
    variant_dir = derive_variant(tmp_path, "lib-1234abcd", "keygen")
    assert not _consistency(variant_dir)
    (parent_dir / "holes" / "keygen.patch").write_text(HOLE.replace("todo!()", "panic!()"))
    (error,) = _consistency(variant_dir)
    assert "not the reverse of" in error and "derive-variant --force" in error


def test_consistency_flags_a_role_or_hole_that_the_parent_changed(tmp_path: Path) -> None:
    parent_dir = write_parent(tmp_path)
    variant_dir = derive_variant(tmp_path, "lib-1234abcd", "keygen")

    (parent_dir / "components.yaml").write_text(COMPONENTS.replace("    role: keygen\n", ""))
    assert any("component_role" in error for error in _consistency(variant_dir))

    (parent_dir / "components.yaml").write_text(
        COMPONENTS.replace("holes/keygen.patch", "holes/other.patch")
    )
    assert any("is not the parent's" in error for error in _consistency(variant_dir))

    (parent_dir / "components.yaml").write_text(
        "components:\n  - id: other\n    description: x\n    hole_patch_path: h.patch\n"
    )
    assert any("no component 'keygen'" in error for error in _consistency(variant_dir))

    (parent_dir / "components.yaml").write_text("components: [unclosed\n")
    assert any("components.yaml" in error for error in _consistency(variant_dir))


def test_consistency_flags_a_missing_parent(tmp_path: Path) -> None:
    parent_dir = write_parent(tmp_path)
    variant_dir = derive_variant(tmp_path, "lib-1234abcd", "keygen")
    (parent_dir / DRAFT_FILENAME).unlink()
    (error,) = _consistency(variant_dir)
    assert "cannot be loaded" in error


def _variant_fingerprint(variant_dir: Path) -> str:
    variant = load_instance_for_discovery(variant_dir)
    return compute_discovery_fingerprint(
        read_raw_diff_text(variant, variant_dir),
        (variant_dir / variant.gold_patch_path).read_text(),
        read_test_patch_text(variant, variant_dir),
        load_environment(variant_dir),
        provided_patch_texts=read_provided_patch_texts(variant, variant_dir),
    )


def test_variant_freshness_covers_the_hole_and_the_parents_gold(tmp_path: Path) -> None:
    parent_dir = write_parent(tmp_path)
    variant_dir = derive_variant(tmp_path, "lib-1234abcd", "keygen")
    finish_variant(variant_dir, discovery_fingerprint=_variant_fingerprint(variant_dir))
    variant = load_instance_for_discovery(variant_dir)
    assert check_freshness(variant, variant_dir) is None

    # The hole changes without the reversed gold.patch being regenerated.
    (parent_dir / "holes" / "keygen.patch").write_text(HOLE + "\n")
    assert check_freshness(variant, variant_dir) is not None
    (parent_dir / "holes" / "keygen.patch").write_text(HOLE)
    assert check_freshness(variant, variant_dir) is None

    (parent_dir / "gold.patch").write_text(GOLD + "\n")
    assert check_freshness(variant, variant_dir) is not None


def test_provided_patches_change_the_fingerprint_only_when_present(tmp_path: Path) -> None:
    parent_dir = write_parent(tmp_path)
    env = load_environment(parent_dir)
    plain = compute_discovery_fingerprint("r", "g", "t", env)
    assert compute_discovery_fingerprint("r", "g", "t", env, provided_patch_texts=()) == plain
    assert compute_discovery_fingerprint("r", "g", "t", env, provided_patch_texts=("p",)) != plain
    assert compute_discovery_fingerprint(
        "r", "g", "t", env, provided_patch_texts=("p", "q")
    ) != compute_discovery_fingerprint("r", "g", "t", env, provided_patch_texts=("q", "p"))


def _discovered_parent(parent_dir: Path) -> None:
    parent = load_instance_for_discovery(parent_dir)
    fingerprint = compute_discovery_fingerprint(
        read_raw_diff_text(parent, parent_dir),
        (parent_dir / parent.gold_patch_path).read_text(),
        read_test_patch_text(parent, parent_dir),
        load_environment(parent_dir),
        instance_dependency_patch(parent, (parent_dir / parent.gold_patch_path).read_text()),
    )
    draft = InstanceDraft.model_validate_json((parent_dir / DRAFT_FILENAME).read_text())
    draft.model_copy(update={"discovery_fingerprint": fingerprint}).write(parent_dir)


def test_reusable_gold_passing_is_the_parents_measured_gold_results(tmp_path: Path) -> None:
    parent_dir = write_parent(tmp_path)
    _discovered_parent(parent_dir)
    variant_dir = derive_variant(tmp_path, "lib-1234abcd", "keygen")
    variant = load_instance_for_discovery(variant_dir)

    assert reusable_gold_passing(variant, variant_dir) == {
        "t_keygen",
        "t_encaps",
        "t_both",
        "t_other",
    }


def test_reusable_gold_passing_is_none_when_the_parent_was_never_measured(
    tmp_path: Path,
) -> None:
    write_parent(tmp_path)
    variant_dir = derive_variant(tmp_path, "lib-1234abcd", "keygen")
    assert reusable_gold_passing(load_instance_for_discovery(variant_dir), variant_dir) is None


def test_reusable_gold_passing_is_none_when_the_parent_is_stale(tmp_path: Path) -> None:
    parent_dir = write_parent(tmp_path)
    _discovered_parent(parent_dir)
    variant_dir = derive_variant(tmp_path, "lib-1234abcd", "keygen")
    (parent_dir / "gold.patch").write_text(GOLD + "\n")
    assert reusable_gold_passing(load_instance_for_discovery(variant_dir), variant_dir) is None


def test_reusable_gold_passing_is_none_for_a_different_functional_environment(
    tmp_path: Path,
) -> None:
    parent_dir = write_parent(tmp_path)
    _discovered_parent(parent_dir)
    variant_dir = derive_variant(tmp_path, "lib-1234abcd", "keygen")
    (variant_dir / "environment.yaml").write_text(
        ENVIRONMENT_YAML.replace("cargo test", "cargo test keygen")
    )
    assert reusable_gold_passing(load_instance_for_discovery(variant_dir), variant_dir) is None


def test_reusable_gold_passing_ignores_a_reworded_environment_description(
    tmp_path: Path,
) -> None:
    parent_dir = write_parent(tmp_path)
    _discovered_parent(parent_dir)
    variant_dir = derive_variant(tmp_path, "lib-1234abcd", "keygen")
    (variant_dir / "environment.yaml").write_text(
        ENVIRONMENT_YAML.replace("description: Rust", "description: Rust, scoped")
    )
    assert reusable_gold_passing(load_instance_for_discovery(variant_dir), variant_dir)


def test_reusable_gold_passing_is_none_when_the_variant_adds_its_own_tests(
    tmp_path: Path,
) -> None:
    parent_dir = write_parent(tmp_path)
    _discovered_parent(parent_dir)
    variant_dir = derive_variant(tmp_path, "lib-1234abcd", "keygen")
    variant = load_instance_for_discovery(variant_dir)
    own = variant.model_copy(update={"enrichment_patch_path": "enrichment.patch"})
    assert reusable_gold_passing(own, variant_dir) is None


def test_reusable_gold_passing_is_none_for_a_whole_migration_instance(tmp_path: Path) -> None:
    parent_dir = write_parent(tmp_path)
    assert reusable_gold_passing(load_instance_for_discovery(parent_dir), parent_dir) is None


def test_instance_draft_has_every_instance_field() -> None:
    """`merge` and `discover-tests` read instance.json as an `InstanceDraft` (extra fields
    forbidden), so a field added to `Instance` but not to the draft makes every instance
    that sets it unloadable."""
    assert set(Instance.model_fields) <= set(InstanceDraft.model_fields)


def test_instance_stats_rows_separate_whole_migrations_from_component_variants(
    tmp_path: Path,
) -> None:
    parent_dir = write_parent(tmp_path)
    variant_dir = derive_variant(tmp_path, "lib-1234abcd", "keygen")
    finish_variant(variant_dir)

    parent_row = instance_stats_row(parent_dir)
    variant_row = instance_stats_row(variant_dir)

    assert (parent_row["parent_id"], parent_row["component"], parent_row["component_role"]) == (
        "",
        "",
        "",
    )
    assert variant_row["parent_id"] == "lib-1234abcd"
    assert variant_row["component"] == "keygen"
    assert variant_row["component_role"] == "keygen"
    # The variant's gold patch is just the component: the reversed hole, one changed line.
    assert (variant_row["gold_lines_added"], variant_row["gold_lines_removed"]) == (1, 1)
    assert parent_row["gold_lines_added"] == 2


def test_own_test_check_inputs_reports_new_test_files_and_the_parents_tests(
    tmp_path: Path,
) -> None:
    parent_dir = write_parent(tmp_path)
    _discovered_parent(parent_dir)
    variant_dir = derive_variant(tmp_path, "lib-1234abcd", "keygen")
    variant = load_instance_for_discovery(variant_dir)
    own = variant.model_copy(update={"enrichment_patch_path": "enrichment.patch"})

    (variant_dir / "enrichment.patch").write_text(
        "diff --git a/t.rs b/t.rs\nnew file mode 100644\n--- /dev/null\n+++ b/t.rs\n@@ -0,0 +1 @@\n+x\n"
    )
    adds, parent_tests = own_test_check_inputs(own, variant_dir)
    assert adds
    assert parent_tests == {"t_keygen", "t_encaps", "t_both", "t_other"}

    (variant_dir / "enrichment.patch").write_text(
        "diff --git a/t.rs b/t.rs\n--- a/t.rs\n+++ b/t.rs\n@@ -1 +1 @@\n-x\n+y\n"
    )
    assert own_test_check_inputs(own, variant_dir)[0] is False


def test_own_test_check_inputs_is_off_without_own_tests_or_a_measured_parent(
    tmp_path: Path,
) -> None:
    write_parent(tmp_path)
    variant_dir = derive_variant(tmp_path, "lib-1234abcd", "keygen")
    variant = load_instance_for_discovery(variant_dir)
    assert own_test_check_inputs(variant, variant_dir) == (False, None)
    own = variant.model_copy(update={"enrichment_patch_path": "enrichment.patch"})
    (variant_dir / "enrichment.patch").write_text("diff --git a/t b/t\nnew file mode 100644\n")
    assert own_test_check_inputs(own, variant_dir) == (True, None)
