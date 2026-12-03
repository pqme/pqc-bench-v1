"""Unit tests for splitting a unified diff into gold vs. test-file patches."""

import pytest

from pqcbench.authoring.diff_split import (
    extract_dependency_manifest_patch,
    extract_dependency_patch,
    file_path_of_block,
    is_dependency_path,
    is_ignored_path,
    is_test_path,
    split_diff,
    split_diff_files,
)

_DIFF_WITH_CI_FILE = """\
diff --git a/src/main/Algo.java b/src/main/Algo.java
index 1111111..2222222 100644
--- a/src/main/Algo.java
+++ b/src/main/Algo.java
@@ -1,2 +1,3 @@
 class Algo {
+    // ML-KEM
 }
diff --git a/.github/workflows/ci.yml b/.github/workflows/ci.yml
deleted file mode 100644
index 3333333..0000000
--- a/.github/workflows/ci.yml
+++ /dev/null
@@ -1,3 +0,0 @@
-name: CI
-on: [push]
-jobs: {}
"""

_SAMPLE_DIFF = """\
diff --git a/core/src/main/java/org/keycloak/crypto/Algorithm.java b/core/src/main/java/org/keycloak/crypto/Algorithm.java
index 1111111..2222222 100644
--- a/core/src/main/java/org/keycloak/crypto/Algorithm.java
+++ b/core/src/main/java/org/keycloak/crypto/Algorithm.java
@@ -1,3 +1,4 @@
 public class Algorithm {
+    public static final String ML_DSA_65 = "ML-DSA-65";
 }
diff --git a/core/src/test/java/org/keycloak/jose/jwk/AKPJWKTest.java b/core/src/test/java/org/keycloak/jose/jwk/AKPJWKTest.java
new file mode 100644
index 0000000..3333333
--- /dev/null
+++ b/core/src/test/java/org/keycloak/jose/jwk/AKPJWKTest.java
@@ -0,0 +1,5 @@
+public class AKPJWKTest {
+    // ...
+}
"""


def test_split_diff_files_returns_one_block_per_file() -> None:
    blocks = split_diff_files(_SAMPLE_DIFF)
    assert len(blocks) == 2
    assert blocks[0].startswith("diff --git a/core/src/main")
    assert blocks[1].startswith("diff --git a/core/src/test")


def test_split_diff_files_empty_input() -> None:
    assert split_diff_files("") == []
    assert split_diff_files("   \n") == []


def test_split_diff_files_rejects_non_diff_text() -> None:
    with pytest.raises(ValueError, match="no 'diff --git' headers"):
        split_diff_files("not a diff")


def test_file_path_of_block() -> None:
    blocks = split_diff_files(_SAMPLE_DIFF)
    assert file_path_of_block(blocks[0]) == "core/src/main/java/org/keycloak/crypto/Algorithm.java"
    assert (
        file_path_of_block(blocks[1]) == "core/src/test/java/org/keycloak/jose/jwk/AKPJWKTest.java"
    )


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("core/src/test/java/org/keycloak/jose/jwk/AKPJWKTest.java", True),
        ("kem/mlkem/testdata/ML-KEM-keyGen-FIPS203/prompt.json.gz", True),
        ("kem/mlkem/testdata/README.md", True),
        ("kem/mlkem/testdatabase.go", False),
        ("core/src/main/java/org/keycloak/crypto/Algorithm.java", False),
        ("pkg/crypto/mlkem_test.go", True),
        ("pkg/crypto/mlkem.go", False),
        ("src/mlkem/test_migration.py", True),
        ("src/mlkem/migration.py", False),
        ("src/components/Foo.test.tsx", True),
        ("src/components/Foo.tsx", False),
        # "latest" contains "test" as a substring but not as a path segment/suffix.
        ("src/latest/Config.java", False),
        # standalone Node test scripts, no framework/directory convention involved.
        ("packages/sdk/test-pq.mjs", True),
        ("test_runner.cjs", True),
        ("src/latestTest.ts", False),
        # test fixtures: Go's testdata/ convention and test-vector directories.
        ("ssh/testdata/Client-KEX-mlkem768x25519-sha256", True),
        ("vectors/cryptography_vectors/asymmetric/MLKEM/mlkem768.pem", True),
        ("src/mytestdata.go", False),
    ],
)
def test_is_test_path(path: str, expected: bool) -> None:
    assert is_test_path(path) is expected


def test_is_test_path_with_extra_pattern() -> None:
    assert is_test_path("e2e/smoke.feature") is False
    assert is_test_path("e2e/smoke.feature", extra_patterns=[r"^e2e/"]) is True


def test_split_diff_partitions_gold_and_test() -> None:
    result = split_diff(_SAMPLE_DIFF)
    assert result.gold_paths == ("core/src/main/java/org/keycloak/crypto/Algorithm.java",)
    assert result.test_paths == ("core/src/test/java/org/keycloak/jose/jwk/AKPJWKTest.java",)
    assert "ML_DSA_65" in result.gold_patch
    assert "AKPJWKTest" in result.test_patch
    assert "AKPJWKTest" not in result.gold_patch
    assert "ML_DSA_65" not in result.test_patch


def test_split_diff_empty_text() -> None:
    result = split_diff("")
    assert result.gold_patch == ""
    assert result.test_patch == ""
    assert result.gold_paths == ()
    assert result.test_paths == ()


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        (".github/workflows/ci.yml", True),
        (".travis.yml", True),
        ("src/main/Algo.java", False),
        ("Jenkinsfile", True),
        ("app/Jenkinsfile", True),
    ],
)
def test_is_ignored_path(path: str, expected: bool) -> None:
    assert is_ignored_path(path) is expected


def test_is_ignored_path_with_extra_pattern() -> None:
    assert is_ignored_path("vendor/generated.go") is False
    assert is_ignored_path("vendor/generated.go", extra_patterns=[r"^vendor/"]) is True


def test_split_diff_drops_ignored_files_from_both_gold_and_test() -> None:
    result = split_diff(_DIFF_WITH_CI_FILE)
    assert result.gold_paths == ("src/main/Algo.java",)
    assert result.test_paths == ()
    assert result.ignored_paths == (".github/workflows/ci.yml",)
    assert "CI" not in result.gold_patch
    assert "CI" not in result.test_patch


def test_split_diff_extra_ignore_patterns() -> None:
    result = split_diff(_SAMPLE_DIFF, extra_ignore_patterns=[r"AKPJWKTest"])
    assert result.test_paths == ()
    assert result.ignored_paths == ("core/src/test/java/org/keycloak/jose/jwk/AKPJWKTest.java",)


_RUST_NEW_FILE_WITH_INLINE_TEST = """\
diff --git a/src/rust/mlkem.rs b/src/rust/mlkem.rs
new file mode 100644
index 000000000..b366fc1d0
--- /dev/null
+++ b/src/rust/mlkem.rs
@@ -0,0 +1,10 @@
+pub fn encapsulate() -> Vec<u8> {
+    vec![]
+}
+
+#[cfg(test)]
+mod tests {
+    #[test]
+    fn test_encapsulate() {
+        assert!(encapsulate().is_empty());
+    }
+}
"""

_RUST_MODIFIED_FILE_WITH_INLINE_TEST = """\
diff --git a/src/rust/mlkem.rs b/src/rust/mlkem.rs
index 1111111..2222222 100644
--- a/src/rust/mlkem.rs
+++ b/src/rust/mlkem.rs
@@ -1,3 +1,13 @@
 pub fn encapsulate() -> Vec<u8> {
     vec![]
 }
+
+#[cfg(test)]
+mod tests {
+    #[test]
+    fn test_encapsulate() {
+        assert!(encapsulate().is_empty());
+    }
+}
"""

_RUST_NO_INLINE_TEST = """\
diff --git a/src/rust/lib.rs b/src/rust/lib.rs
index 1111111..2222222 100644
--- a/src/rust/lib.rs
+++ b/src/rust/lib.rs
@@ -1,2 +1,3 @@
 pub mod mlkem;
+pub mod mldsa;
"""


_RUST_EDITED_EXISTING_TEST_MODULE = """\
diff --git a/src/rust/mlkem.rs b/src/rust/mlkem.rs
index 1111111..2222222 100644
--- a/src/rust/mlkem.rs
+++ b/src/rust/mlkem.rs
@@ -3,6 +3,10 @@
 #[cfg(test)]
 mod tests {
     #[test]
     fn test_encapsulate() {
         assert!(encapsulate().is_empty());
     }
+    #[test]
+    fn test_decapsulate() {
+        assert!(decapsulate().is_empty());
+    }
 }
"""


def test_split_diff_drops_inline_rust_test_module_from_new_file() -> None:
    # Kept in gold, its tests would land in fail_to_pass although no agent's own version of
    # the file contains them; held out, the hunk can't apply at the base checkpoint (and
    # `git apply` failing atomically took every other test down with it on pyca).
    result = split_diff(_RUST_NEW_FILE_WITH_INLINE_TEST)
    assert result.gold_paths == ("src/rust/mlkem.rs",)
    assert result.test_paths == ()
    assert result.dropped_test_module_paths == ("src/rust/mlkem.rs",)
    assert "mod tests" not in result.gold_patch
    assert "encapsulate() -> Vec<u8>" in result.gold_patch
    assert "@@ -0,0 +1,3 @@" in result.gold_patch
    assert result.test_patch == ""


def test_split_diff_drops_inline_rust_test_module_added_to_existing_file() -> None:
    # Held out, its hunk's line numbers would be relative to gold's version of the file and
    # land at an arbitrary line of the agent's.
    result = split_diff(_RUST_MODIFIED_FILE_WITH_INLINE_TEST)
    assert result.gold_paths == ("src/rust/mlkem.rs",)
    assert result.test_paths == ()
    assert result.dropped_test_module_paths == ("src/rust/mlkem.rs",)
    assert "mod tests" not in result.gold_patch
    assert result.test_patch == ""


_RUST_NEW_FILE_WITH_TWO_ATTRIBUTED_TEST_MODULES = """\
diff --git a/src/rust/mldsa.rs b/src/rust/mldsa.rs
new file mode 100644
index 0000000..1111111
--- /dev/null
+++ b/src/rust/mldsa.rs
@@ -0,0 +1,17 @@
+pub fn sign() -> Vec<u8> {
+    vec![]
+}
+
+#[cfg(test)]
+#[cfg(feature = "safe_api")]
+mod test_hint {
+    #[test]
+    fn hint() {}
+}
+
+#[cfg(test)]
+mod tests {
+    #[test]
+    fn test_sign() {
+    }
+}
"""


def test_split_diff_drops_every_attributed_rust_test_module() -> None:
    # orion's ML-DSA has `#[cfg(test)] #[cfg(feature = "safe_api")] mod test_hint` and a
    # plain `mod tests` in the same new file; both are cut, not just the first.
    result = split_diff(_RUST_NEW_FILE_WITH_TWO_ATTRIBUTED_TEST_MODULES)
    assert result.dropped_test_module_paths == ("src/rust/mldsa.rs",)
    assert "mod test_hint" not in result.gold_patch
    assert "mod tests" not in result.gold_patch
    assert "cfg(test)" not in result.gold_patch
    assert "@@ -0,0 +1,3 @@" in result.gold_patch


def test_split_diff_keeps_a_cfg_test_item_that_is_not_a_module() -> None:
    diff = _RUST_NEW_FILE_WITH_TWO_ATTRIBUTED_TEST_MODULES.replace(
        "+mod test_hint {\n+    #[test]\n+    fn hint() {}\n+}\n",
        "+pub(crate) const INV: u32 = 16382;\n",
    ).replace("@@ -0,0 +1,17 @@", "@@ -0,0 +1,14 @@")
    result = split_diff(diff)
    assert "pub(crate) const INV" in result.gold_patch
    assert "mod tests" not in result.gold_patch


def test_split_diff_keeps_edits_to_an_existing_rust_test_module_in_gold() -> None:
    result = split_diff(_RUST_EDITED_EXISTING_TEST_MODULE)
    assert result.dropped_test_module_paths == ()
    assert "test_decapsulate" in result.gold_patch


def test_split_diff_leaves_rust_file_without_inline_test_alone() -> None:
    result = split_diff(_RUST_NO_INLINE_TEST)
    assert result.gold_paths == ("src/rust/lib.rs",)
    assert result.test_paths == ()
    assert "pub mod mldsa" in result.gold_patch


_CARGO_TOML_BLOCK = (
    "diff --git a/Cargo.toml b/Cargo.toml\n"
    "index 1111111..2222222 100644\n"
    "--- a/Cargo.toml\n"
    "+++ b/Cargo.toml\n"
    "@@ -1 +1,2 @@\n"
    " [dependencies]\n"
    '+aws-lc-rs = "1.6"\n'
)
_CARGO_LOCK_BLOCK = (
    "diff --git a/Cargo.lock b/Cargo.lock\n"
    "index 1111111..2222222 100644\n"
    "--- a/Cargo.lock\n"
    "+++ b/Cargo.lock\n"
    "@@ -1 +1,2 @@\n"
    " version = 3\n"
    '+checksum = "deadbeef"\n'
)
_LIB_RS_BLOCK = (
    "diff --git a/src/lib.rs b/src/lib.rs\n"
    "index 1111111..2222222 100644\n"
    "--- a/src/lib.rs\n"
    "+++ b/src/lib.rs\n"
    "@@ -1 +1,2 @@\n"
    " pub fn f() {}\n"
    "+pub fn g() {}\n"
)


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("Cargo.toml", True),
        ("rustls-post-quantum/Cargo.toml", True),
        ("Cargo.lock", True),
        ("go.mod", True),
        ("go.sum", True),
        ("pom.xml", True),
        ("package.json", True),
        ("package-lock.json", True),
        ("requirements.txt", True),
        ("pyproject.toml", True),
        ("src/lib.rs", False),
        ("ssh/mlkem.go", False),
        (".gitmodules", True),
        ("vendor/github.com/flynn/noise/noise.go", True),
        ("pkg/vendor/foo/bar.go", True),
        ("node_modules/left-pad/index.js", True),
        ("src/node_modules_helper.js", False),
        ("web/node_modules/react/index.js", True),
        ("bower_components/jquery/jquery.js", True),
        ("third_party/liboqs", True),
        ("third_party/CMakeLists.txt", True),
        ("lib/hpke/CMakeLists.txt", False),
        ("external/googletest/CMakeLists.txt", True),
        ("Godeps/Godeps.json", True),
        ("Pods/Manifest.lock", True),
        ("ios/Pods/Alamofire/Alamofire.swift", True),
        ("packages/mylib/src/main.rs", False),
        ("deps/mylib/src/main.rs", False),
    ],
)
def test_is_dependency_path(path: str, expected: bool) -> None:
    assert is_dependency_path(path) is expected


def test_is_dependency_path_extra_paths_is_exact_match_not_basename() -> None:
    extra = ("third_party/liboqs", "lib/hpke/CMakeLists.txt")
    assert is_dependency_path("third_party/liboqs", extra) is True
    assert is_dependency_path("lib/hpke/CMakeLists.txt", extra) is True
    # CMakeLists.txt is too generic a basename to blanket-match: only the exact
    # instance-listed path counts, not every file with that basename.
    assert is_dependency_path("CMakeLists.txt", extra) is False


def test_extract_dependency_patch_includes_manifest_and_lock_files() -> None:
    diff_text = _LIB_RS_BLOCK + _CARGO_TOML_BLOCK + _CARGO_LOCK_BLOCK
    extracted = extract_dependency_patch(diff_text)
    assert "aws-lc-rs" in extracted
    assert "checksum" in extracted
    assert "pub fn g" not in extracted


def test_extract_dependency_patch_empty_when_no_manifest_touched() -> None:
    assert extract_dependency_patch(_LIB_RS_BLOCK) == ""


def test_extract_dependency_manifest_patch_excludes_lock_files() -> None:
    diff_text = _LIB_RS_BLOCK + _CARGO_TOML_BLOCK + _CARGO_LOCK_BLOCK
    extracted = extract_dependency_manifest_patch(diff_text)
    assert "aws-lc-rs" in extracted
    assert "checksum" not in extracted


_CMAKELISTS_BLOCK = (
    "diff --git a/lib/hpke/CMakeLists.txt b/lib/hpke/CMakeLists.txt\n"
    "index 1111111..2222222 100644\n"
    "--- a/lib/hpke/CMakeLists.txt\n"
    "+++ b/lib/hpke/CMakeLists.txt\n"
    "@@ -1 +1,2 @@\n"
    " target_link_libraries(hpke PUBLIC bytes)\n"
    "+target_link_libraries(hpke PRIVATE oqs)\n"
)


def test_extract_dependency_patch_extra_paths_included() -> None:
    diff_text = _LIB_RS_BLOCK + _CMAKELISTS_BLOCK
    extracted = extract_dependency_patch(diff_text, extra_paths=("lib/hpke/CMakeLists.txt",))
    assert "oqs" in extracted
    assert "pub fn g" not in extracted


def test_extract_dependency_patch_extra_paths_does_not_match_other_files() -> None:
    diff_text = _LIB_RS_BLOCK + _CMAKELISTS_BLOCK
    extracted = extract_dependency_patch(diff_text, extra_paths=("some/other/CMakeLists.txt",))
    assert extracted == ""


def test_extract_dependency_manifest_patch_includes_extra_paths() -> None:
    diff_text = _CMAKELISTS_BLOCK
    extracted = extract_dependency_manifest_patch(
        diff_text, extra_paths=("lib/hpke/CMakeLists.txt",)
    )
    assert "oqs" in extracted


def test_file_change_of_block_names_each_kind_of_change() -> None:
    from pqcbench.authoring.diff_split import file_change_of_block

    header = "diff --git a/{0} b/{1}\n"
    added = header.format("t/a_test.go", "t/a_test.go") + "new file mode 100644\n"
    deleted = header.format("t/b_test.go", "t/b_test.go") + "deleted file mode 100644\n"
    renamed = header.format("t/c_test.go", "t/d_test.go") + "rename from t/c_test.go\n"
    modified = header.format("t/e_test.go", "t/e_test.go") + "index 1..2 100644\n"
    assert [file_change_of_block(b).change for b in (added, deleted, renamed, modified)] == [
        "added",
        "deleted",
        "renamed",
        "modified",
    ]
    assert file_change_of_block(renamed).old_path == "t/c_test.go"
    assert file_change_of_block(deleted).path == "t/b_test.go"
