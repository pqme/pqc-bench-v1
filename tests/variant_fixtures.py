"""Shared builders for the component-variant tests: a temporary bench holding one
whole-migration parent instance with a `components.yaml` and two holes."""

from __future__ import annotations

import json
from pathlib import Path

from pqcbench.authoring.draft import DRAFT_FILENAME, InstanceDraft

SHA_A = "a" * 40
SHA_B = "b" * 40

ENVIRONMENT_YAML = (
    "id: rust-cargo\n"
    "description: Rust\n"
    "base_image: rust:1.90-slim\n"
    "build_command: cargo build\n"
    "test_command: cargo test\n"
)

GOLD = (
    "diff --git a/src/kem.rs b/src/kem.rs\n"
    "--- a/src/kem.rs\n"
    "+++ b/src/kem.rs\n"
    "@@ -1,2 +1,4 @@\n"
    " fn old() {}\n"
    "+fn keygen() { real() }\n"
    "+fn encaps() { real() }\n"
    " fn end() {}\n"
)
# On top of the gold patch: stubs keygen out.
HOLE = (
    "diff --git a/src/kem.rs b/src/kem.rs\n"
    "--- a/src/kem.rs\n"
    "+++ b/src/kem.rs\n"
    "@@ -1,4 +1,4 @@\n"
    " fn old() {}\n"
    "-fn keygen() { real() }\n"
    "+fn keygen() { todo!() }\n"
    " fn encaps() { real() }\n"
    " fn end() {}\n"
)
TESTS = "diff --git a/tests/kem.rs b/tests/kem.rs\n--- /dev/null\n+++ b/tests/kem.rs\n"
COMPONENTS = (
    "components:\n"
    "  - id: keygen\n"
    "    role: keygen\n"
    "    description: Generating a key pair.\n"
    "    hole_patch_path: holes/keygen.patch\n"
    "  - id: encaps\n"
    "    description: Encapsulation.\n"
    "    hole_patch_path: holes/encaps.patch\n"
)


def write_parent(bench: Path, parent_id: str = "lib-1234abcd", **overrides: object) -> Path:
    parent_dir = bench / "instances" / parent_id
    (parent_dir / "holes").mkdir(parents=True)
    fields: dict[str, object] = {
        "id": parent_id,
        "repo_url": "https://github.com/o/r",
        "languages": ["rust"],
        "base_commit": SHA_A,
        "gold_commit": SHA_B,
        "gold_patch_path": "gold.patch",
        "test_patch_path": "test.patch",
        "dependency_paths": ["vendor/pin.lock"],
        "problem_statement": "Add ML-KEM-768.",
        "bucket": "native",
        "crypto_change": {"before": [], "after": ["ML-KEM"]},
        "source_url": "https://github.com/o/r/commit/" + SHA_B,
        "upstream_url": "https://example.org/o/r.git",
        "fail_to_pass": ["t_keygen", "t_encaps", "t_both"],
        "pass_to_pass": ["t_other"],
        "_todo": [],
    }
    fields.update(overrides)
    (parent_dir / DRAFT_FILENAME).write_text(json.dumps(fields))
    (parent_dir / "raw.diff").write_text("RAW")
    (parent_dir / "gold.patch").write_text(GOLD)
    (parent_dir / "test.patch").write_text(TESTS)
    (parent_dir / "environment.yaml").write_text(ENVIRONMENT_YAML)
    (parent_dir / "components.yaml").write_text(COMPONENTS)
    (parent_dir / "holes" / "keygen.patch").write_text(HOLE)
    (parent_dir / "holes" / "encaps.patch").write_text(HOLE.replace("keygen", "encaps"))
    return parent_dir


def finish_variant(variant_dir: Path, **updates: object) -> None:
    """Pretend `discover-tests` ran: give the variant measured lists and clear `_todo`."""
    draft = InstanceDraft.model_validate_json((variant_dir / DRAFT_FILENAME).read_text())
    fields: dict[str, object] = {
        "fail_to_pass": ["t_keygen", "t_both"],
        "pass_to_pass": ["t_encaps", "t_other"],
        "todo": [],
    }
    fields.update(updates)
    draft.model_copy(update=fields).write(variant_dir)
