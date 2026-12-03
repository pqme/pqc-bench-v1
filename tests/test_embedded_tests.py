"""`embedded_tests`: restoring the starting test items of a Rust source file."""

from __future__ import annotations

import pytest

from pqcbench.embedded_tests import (
    RestoreError,
    restore_rust_test_items,
    restorer_for,
    rust_test_items,
)

ORIGINAL = b"""\
pub fn kem() -> u8 {
    let brace = "}";
    1
}

/// Unit tests.
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn returns_one() {
        assert_eq!(kem(), 1);
    }
}

pub mod inner {
    pub fn helper() -> u8 {
        2
    }

    #[cfg(all(test, feature = "safe_api"))]
    mod inner_tests {
        #[test]
        fn helper_is_two() {
            assert_eq!(super::helper(), 2);
        }
    }
}

#[cfg(not(test))]
pub fn only_outside_tests() {}
"""


def _names(source: bytes) -> list[str]:
    return ["::".join((*item.module, item.name)) for item in rust_test_items(source)]


def test_finds_test_items_at_every_module_level_and_ignores_not_test() -> None:
    assert _names(ORIGINAL) == ["tests", "inner::inner_tests"]


def test_an_unchanged_file_is_left_exactly_as_submitted() -> None:
    submitted = ORIGINAL.replace(b"    1\n}", b"    1 // same\n}")
    result = restore_rust_test_items(ORIGINAL, submitted)
    assert result.text == submitted
    assert not result.changed


def test_a_weakened_test_is_restored_and_the_code_change_kept() -> None:
    submitted = ORIGINAL.replace(b"assert_eq!(kem(), 1);", b"").replace(b"    1\n}", b"    2\n}")
    result = restore_rust_test_items(ORIGINAL, submitted)
    assert result.restored == ["tests"]
    assert b"assert_eq!(kem(), 1);" in result.text
    assert b"    2\n}" in result.text  # the submission's code change stays
    assert rust_test_items(result.text) == rust_test_items(ORIGINAL)


def test_a_deleted_nested_test_module_comes_back_inside_its_module() -> None:
    start = ORIGINAL.index(b'    #[cfg(all(test, feature = "safe_api"))]')
    end = ORIGINAL.index(b"    }\n}\n", start) + len(b"    }\n")
    submitted = ORIGINAL[:start] + ORIGINAL[end:]
    result = restore_rust_test_items(ORIGINAL, submitted)
    assert result.restored == ["inner::inner_tests"]
    assert sorted(_names(result.text)) == sorted(_names(ORIGINAL))
    assert result.text.index(b"mod inner_tests") < result.text.rindex(b"pub fn only_outside")


def test_added_tests_and_test_only_code_are_dropped() -> None:
    submitted = ORIGINAL + b"\n#[cfg(test)]\nfn fake_kem() -> u8 { 1 }\n\n#[test]\nfn mine() {}\n"
    result = restore_rust_test_items(ORIGINAL, submitted)
    assert result.dropped == ["fake_kem", "mine"]
    assert b"fake_kem" not in result.text and b"fn mine" not in result.text
    assert rust_test_items(result.text) == rust_test_items(ORIGINAL)


def test_doc_comment_above_a_removed_test_module_goes_with_it() -> None:
    submitted = ORIGINAL.replace(b"fn returns_one", b"fn renamed")
    result = restore_rust_test_items(ORIGINAL, submitted)
    assert result.text.count(b"/// Unit tests.") == 1
    assert rust_test_items(result.text) == rust_test_items(ORIGINAL)


def test_tests_in_a_module_the_submission_removed_are_unrestorable() -> None:
    start = ORIGINAL.index(b"pub mod inner {")
    end = ORIGINAL.index(b"#[cfg(not(test))]")
    result = restore_rust_test_items(ORIGINAL, ORIGINAL[:start] + ORIGINAL[end:])
    assert result.unrestorable == ["inner::inner_tests"]
    assert _names(result.text) == ["tests"]


def test_a_test_only_file_comes_back_whole() -> None:
    original = b"#![cfg(test)]\n\nfn helper() {}\n"
    result = restore_rust_test_items(original, b"#![cfg(test)]\n\nfn helper() { panic!() }\n")
    assert result.text == original and result.restored == ["<whole file>"]


def test_a_bodiless_test_module_declaration_is_restored_like_any_item() -> None:
    original = b"pub mod a;\n\n#[cfg(test)]\nmod tests;\n"
    result = restore_rust_test_items(original, b"pub mod a;\n")
    assert result.restored == ["tests"]
    assert rust_test_items(result.text) == rust_test_items(original)


def test_test_module_files_resolve_the_way_rustc_does() -> None:
    from pqcbench.embedded_tests import rust_test_module_files

    source = (
        b'pub mod a;\n#[cfg(all(test, feature = "safe_api"))]\npub mod hpke;\n'
        b"mod inner {\n    #[cfg(test)]\n    mod deep;\n}\n"
        b'#[cfg(test)]\n#[path = "t/x.rs"]\nmod px;\n'
    )
    found = {m.directory: m.candidates for m in rust_test_module_files("src/tf/mod.rs", source)}
    assert found == {
        "src/tf/hpke": ("src/tf/hpke.rs", "src/tf/hpke/mod.rs"),
        "src/tf/inner/deep": ("src/tf/inner/deep.rs", "src/tf/inner/deep/mod.rs"),
        "src/tf/t/x": ("src/tf/t/x.rs",),
    }
    # A non-mod.rs file declares under a directory named after itself.
    (only,) = rust_test_module_files("src/foo.rs", b"#[cfg(test)]\nmod tests;\n")
    assert only.candidates == ("src/foo/tests.rs", "src/foo/tests/mod.rs")


def test_a_syntax_error_elsewhere_does_not_stop_the_restore() -> None:
    """A parse error must not let the submission keep its test changes."""
    submitted = ORIGINAL.replace(b"assert_eq!(kem(), 1);", b"").replace(
        b"pub fn only_outside_tests() {}", b"pub fn only_outside_tests( {}"
    )
    result = restore_rust_test_items(ORIGINAL, submitted)
    assert b"assert_eq!(kem(), 1);" in result.text
    assert b"only_outside_tests( {}" in result.text  # the broken code stays, to fail its build


def test_restorers_are_chosen_by_extension() -> None:
    assert restorer_for("src/lib.rs") is restore_rust_test_items
    assert restorer_for("src/kem.go") is None
    assert restorer_for("kem.py") is None


def test_a_comment_between_the_attribute_and_the_module_is_still_one_test_item() -> None:
    submitted = ORIGINAL.replace(b"#[cfg(test)]\nmod tests", b"#[cfg(test)] // note\nmod tests")
    result = restore_rust_test_items(ORIGINAL, submitted)
    assert result.restored == ["tests"]
    assert rust_test_items(result.text) == rust_test_items(ORIGINAL)


def test_a_test_module_turned_into_a_plain_module_is_replaced_not_duplicated() -> None:
    submitted = ORIGINAL.replace(b"#[cfg(test)]\nmod tests {", b"mod tests {")
    result = restore_rust_test_items(ORIGINAL, submitted)
    assert result.text.count(b"mod tests {") == 1
    assert rust_test_items(result.text) == rust_test_items(ORIGINAL)
