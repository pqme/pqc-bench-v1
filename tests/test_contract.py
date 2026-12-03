"""Unit tests for public contract test parsing and checking."""

from __future__ import annotations

from pydantic import HttpUrl

from pqcbench.authoring.contract import (
    check_contract,
    contract_test_class_names,
    extract_new_file_contents,
    format_contract_reference,
)
from pqcbench.docker.client import ExecResult
from pqcbench.schema import Environment, Instance, MigrationBucket


def _repositories(tags: list[str]) -> list[str]:
    """Image tags without their per-call random tag (`runner.unique_image_tag`)."""
    return [tag.rpartition(":")[0] for tag in tags]


_SHA_A = "a" * 40
_SHA_B = "b" * 40

_CONTRACT_PATCH = """\
diff --git a/core/src/test/java/org/keycloak/jose/jwk/PublicPQCContractTest.java b/core/src/test/java/org/keycloak/jose/jwk/PublicPQCContractTest.java
new file mode 100644
index 0000000..1111111
--- /dev/null
+++ b/core/src/test/java/org/keycloak/jose/jwk/PublicPQCContractTest.java
@@ -0,0 +1,3 @@
+public class PublicPQCContractTest {
+    // ...
+}
"""

# A patch that also touches an existing (non-new) file alongside the new test class, to
# confirm extraction only picks up the added file.
_CONTRACT_PATCH_WITH_EXISTING_FILE = _CONTRACT_PATCH + """\
diff --git a/README.md b/README.md
index 2222222..3333333 100644
--- a/README.md
+++ b/README.md
@@ -1 +1,2 @@
 hello
+world
"""

_CONTRACT_XML = """<?xml version="1.0"?>
<testsuite>
  <testcase classname="org.keycloak.jose.jwk.PublicPQCContractTest" name="testAlgorithmConstantsExist"/>
  <testcase classname="org.keycloak.jose.jwk.PublicPQCContractTest" name="testKeyTypeAKPExists"/>
  <testcase classname="org.example.UnrelatedTest" name="testSomethingElse">
    <failure message="unrelated"/>
  </testcase>
</testsuite>
"""

_CONTRACT_XML_WITH_FAILURE = """<?xml version="1.0"?>
<testsuite>
  <testcase classname="org.keycloak.jose.jwk.PublicPQCContractTest" name="testAlgorithmConstantsExist">
    <failure message="boom"/>
  </testcase>
</testsuite>
"""

_COLLECT_CMD = (
    "sh",
    "-c",
    "find . \\( -path '*surefire-reports*/TEST-*.xml' -o -path '*failsafe-reports*/TEST-*.xml' "
    "-o -name 'pqcbench-junit-report.xml' \\) -exec cat {} \\;",
)


class _FakeDockerClient:
    """Structurally a `DockerClient`; the report-collection command always returns `xml`."""

    def __init__(self, xml: str):
        self._xml = xml
        self.removed_images: list[str] = []
        self.files: dict[str, str] = {}

    def image_exists(self, tag: str) -> bool:
        del tag
        return False

    def build_image(self, dockerfile: str, tag: str) -> None:
        del dockerfile, tag

    def run_container(
        self,
        image: str,
        *,
        network_disabled: bool = False,
        privileged: bool = False,
        volumes: dict[str, str] | None = None,
    ) -> str:
        del image, network_disabled, privileged, volumes
        return "container-1"

    def volume_exists(self, name: str) -> bool:
        del name
        return False

    def create_volume(self, name: str) -> None:
        del name

    def tag_image(self, source_tag: str, target_tag: str) -> None:
        del source_tag, target_tag

    def push_image(self, tag: str) -> None:
        del tag

    def pull_image(self, tag: str) -> None:
        del tag

    def remote_image_exists(self, tag: str) -> bool:
        del tag
        return False

    def put_text_file(self, container_id: str, dest_dir: str, filename: str, content: str) -> None:
        del container_id, dest_dir
        self.files[filename] = content

    def exec_run(self, container_id: str, cmd: list[str], workdir: str | None = None) -> ExecResult:
        del container_id, workdir
        if tuple(cmd) == _COLLECT_CMD:
            return ExecResult(0, self._xml)
        return ExecResult(0, "")

    def commit(self, container_id: str, tag: str) -> None:
        del container_id, tag

    def remove_container(self, container_id: str) -> None:
        del container_id

    def remove_image(self, tag: str) -> None:
        self.removed_images.append(tag)


def _env() -> Environment:
    return Environment(
        id="java17-maven",
        description="Java 17 + Maven",
        base_image="maven:3.9-eclipse-temurin-17",
        build_command="mvn -q install",
        test_command="mvn -q test",
    )


def _instance() -> Instance:
    return Instance(
        id="some-id",
        repo_url=HttpUrl("https://github.com/o/r"),
        languages=["java"],
        base_commit=_SHA_A,
        gold_commit=_SHA_B,
        gold_patch_path="gold.patch",
        test_patch_path="test.patch",
        contract_test_path="contract.patch",
        problem_statement="Add ML-KEM support.",
        bucket=MigrationBucket.ASSISTED,
        fail_to_pass=["x"],
    )


def test_extract_new_file_contents_only_new_files() -> None:
    contents = extract_new_file_contents(_CONTRACT_PATCH_WITH_EXISTING_FILE)
    assert list(contents) == ["core/src/test/java/org/keycloak/jose/jwk/PublicPQCContractTest.java"]
    assert (
        contents["core/src/test/java/org/keycloak/jose/jwk/PublicPQCContractTest.java"]
        == "public class PublicPQCContractTest {\n    // ...\n}\n"
    )


def test_contract_test_class_names_derives_fqcn() -> None:
    assert contract_test_class_names(_CONTRACT_PATCH) == (
        "org.keycloak.jose.jwk.PublicPQCContractTest",
    )


_PYTHON_CONTRACT_PATCH = """\
diff --git a/tests/test_pqc_contract.py b/tests/test_pqc_contract.py
new file mode 100644
index 0000000..1111111
--- /dev/null
+++ b/tests/test_pqc_contract.py
@@ -0,0 +1,5 @@
+class TestSNTRUP761Contract:
+    def test_available(self):
+        assert True
+
+
+class TestSNTRUP761RoundTrip:
+    def test_roundtrip(self):
+        assert True
"""


def test_contract_test_class_names_derives_python_dotted_names() -> None:
    assert contract_test_class_names(_PYTHON_CONTRACT_PATCH) == (
        "tests.test_pqc_contract.TestSNTRUP761Contract",
        "tests.test_pqc_contract.TestSNTRUP761RoundTrip",
    )


_RUST_CONTRACT_PATCH = """\
diff --git a/rustls-post-quantum/tests/contract.rs b/rustls-post-quantum/tests/contract.rs
new file mode 100644
index 0000000..1111111
--- /dev/null
+++ b/rustls-post-quantum/tests/contract.rs
@@ -0,0 +1,5 @@
+mod contract {
+    #[test]
+    fn group_name_is_pinned() {
+        assert!(true);
+    }
+}
"""


def test_contract_test_class_names_derives_rust_mod_names() -> None:
    assert contract_test_class_names(_RUST_CONTRACT_PATCH) == ("contract",)


def test_contract_test_class_names_ignores_rust_file_outside_tests_dir() -> None:
    # A `.rs` file that isn't a `tests/*.rs` integration test (e.g. src/lib.rs) shouldn't be
    # scanned for `mod` names at all -- it's not something cargo2junit would ever report a
    # standalone classname for the way it does for an integration test binary.
    patch = _RUST_CONTRACT_PATCH.replace(
        "rustls-post-quantum/tests/contract.rs", "rustls-post-quantum/src/contract.rs"
    )
    assert not contract_test_class_names(patch)


_GO_CONTRACT_PATCH = """\
diff --git a/ssh/contract_test.go b/ssh/contract_test.go
new file mode 100644
index 0000000..1111111
--- /dev/null
+++ b/ssh/contract_test.go
@@ -0,0 +1,5 @@
+package ssh_test
+
+func TestMLKEM768X25519SHA256Contract(t *testing.T) {
+}
"""


def test_contract_test_class_names_derives_go_directory() -> None:
    assert contract_test_class_names(_GO_CONTRACT_PATCH) == ("go:ssh",)


def test_contract_test_class_names_ignores_go_file_at_module_root() -> None:
    # No directory component to key off (see _GO_TEST_FILE_RE's comment) -- unsupported.
    patch = _GO_CONTRACT_PATCH.replace("ssh/contract_test.go", "contract_test.go")
    assert not contract_test_class_names(patch)


def test_check_contract_matches_go_classname_by_directory_suffix() -> None:
    # gotestsum's real classname is the full package import path
    # (golang.org/x/crypto/ssh), which the isolated contract patch can't reproduce exactly
    # -- it should still match by directory suffix.
    xml = """<?xml version="1.0"?>
<testsuite>
  <testcase classname="golang.org/x/crypto/ssh" name="TestMLKEM768X25519SHA256Contract"/>
  <testcase classname="golang.org/x/crypto/ssh/agent" name="TestUnrelated"/>
</testsuite>
"""
    client = _FakeDockerClient(xml)

    result = check_contract(
        _instance(), _env(), client, gold_patch_text="GOLD", contract_patch_text=_GO_CONTRACT_PATCH
    )

    assert result.passed is True
    assert result.test_ids == ("golang.org/x/crypto/ssh#TestMLKEM768X25519SHA256Contract",)


_CPP_CONTRACT_PATCH = """\
diff --git a/lib/hpke/test/mlkem_contract.cpp b/lib/hpke/test/mlkem_contract.cpp
new file mode 100644
index 0000000..1111111
--- /dev/null
+++ b/lib/hpke/test/mlkem_contract.cpp
@@ -0,0 +1,7 @@
+#include <catch2/catch_all.hpp>
+#include "../src/mlkem.h"
+
+TEST_CASE("MLKEM768 sizes")
+{
+  const KEM& kem = MLKEM::get<KEM::ID::MLKEM768>();
+  REQUIRE(kem.pk_size == 1184);
+}
"""


def test_contract_test_class_names_derives_cpp_basename() -> None:
    # Catch2's own `--filenames-as-tags` classname convention -- see _CPP_TEST_FILE_RE's
    # comment for why a literal "[#tag]" string in the TEST_CASE macro itself doesn't work
    # (Catch2 hard-rejects it as a reserved tag name at test-discovery time).
    assert contract_test_class_names(_CPP_CONTRACT_PATCH) == ("cpp:mlkem_contract",)


def test_contract_test_class_names_ignores_cpp_file_without_test_dir() -> None:
    # A `.cpp` file outside a test(s)/ directory isn't Catch2 test source by this repo's
    # convention (mlspp's own test CMakeLists.txt globs `test/*.cpp` non-recursively).
    patch = _CPP_CONTRACT_PATCH.replace(
        "lib/hpke/test/mlkem_contract.cpp", "lib/hpke/src/mlkem.cpp"
    )
    assert not contract_test_class_names(patch)


def test_contract_test_class_names_derives_c_basename() -> None:
    # CTest reports a testcase's classname as its own test name, which the environment
    # registers as the contract file's basename -- same suffix-matched "cpp:" convention.
    patch = _CPP_CONTRACT_PATCH.replace(
        "lib/hpke/test/mlkem_contract.cpp", "tests/pqcbench_contract.c"
    )
    assert contract_test_class_names(patch) == ("cpp:pqcbench_contract",)


def test_check_contract_matches_cpp_classname_by_binary_name_suffix() -> None:
    # Catch2's JUnit reporter always prefixes classname with the *test binary's own name*
    # ("hpke_test.mlkem_contract", confirmed against a real build) -- environment
    # configuration an isolated contract patch can't reproduce exactly, so this must match
    # by suffix, exactly like the Go directory case above.
    xml = """<?xml version="1.0"?>
<testsuite>
  <testcase classname="hpke_test.mlkem_contract" name="MLKEM768 sizes"/>
  <testcase classname="hpke_test.aead" name="unrelated aead test"/>
</testsuite>
"""
    client = _FakeDockerClient(xml)

    result = check_contract(
        _instance(), _env(), client, gold_patch_text="GOLD", contract_patch_text=_CPP_CONTRACT_PATCH
    )

    assert result.passed is True
    assert result.test_ids == ("hpke_test.mlkem_contract#MLKEM768 sizes",)


_NODE_CONTRACT_PATCH = """\
diff --git a/packages/sdk/test/pq-contract.test.mjs b/packages/sdk/test/pq-contract.test.mjs
new file mode 100644
index 0000000..1111111
--- /dev/null
+++ b/packages/sdk/test/pq-contract.test.mjs
@@ -0,0 +1,10 @@
+import assert from 'node:assert/strict';
+import { describe, test } from 'node:test';
+import { KeyPair, buildEnvelope, SigScheme } from '../dist/index.js';
+
+describe('PQWalletContract', () => {
+  test('fromSeed derives a key from a 32-byte seed', () => {
+    const kp = KeyPair.fromSeed(SigScheme.MLDSA44, new Uint8Array(32).fill(7));
+    assert.ok(kp.publicKey instanceof Uint8Array);
+  });
+});
"""


def test_contract_test_class_names_derives_node_describe_name() -> None:
    assert contract_test_class_names(_NODE_CONTRACT_PATCH) == ("PQWalletContract",)


def test_contract_test_class_names_derives_node_suite_alias_name() -> None:
    # node:test exports `suite` as the exact same function object as `describe` (confirmed
    # via `node -e "require('node:test').describe === require('node:test').suite"`), so a
    # contract file using the alias must be recognized identically.
    patch = _NODE_CONTRACT_PATCH.replace("describe(", "suite(")
    assert contract_test_class_names(patch) == ("PQWalletContract",)


def test_contract_test_class_names_ignores_node_file_without_describe() -> None:
    patch = _NODE_CONTRACT_PATCH.replace("describe('PQWalletContract', () => {", "{").replace(
        "});\n", "}\n", 1
    )
    assert not contract_test_class_names(patch)


def test_contract_test_class_names_ignores_node_file_outside_test_dir() -> None:
    patch = _NODE_CONTRACT_PATCH.replace(
        "packages/sdk/test/pq-contract.test.mjs", "packages/sdk/src/pq-contract.test.mjs"
    )
    assert not contract_test_class_names(patch)


def test_contract_test_class_names_derives_typescript_describe_name() -> None:
    patch = _NODE_CONTRACT_PATCH.replace("pq-contract.test.mjs", "pq-contract.test.ts")
    assert contract_test_class_names(patch) == ("PQWalletContract",)


def test_contract_test_class_names_ignores_typescript_file_without_test_suffix() -> None:
    patch = _NODE_CONTRACT_PATCH.replace("pq-contract.test.mjs", "pq-contract.ts")
    assert not contract_test_class_names(patch)


def test_check_contract_matches_node_describe_classname_exactly() -> None:
    # docker/surefire.py's _walk substitutes the enclosing <testsuite name="..."> in for
    # Node's own generic "test" classname -- a contract test's describe() name lands there.
    xml = """<?xml version="1.0"?>
<testsuites>
  <testsuite name="PQWalletContract">
    <testcase classname="test" name="fromSeed derives a key from a 32-byte seed"/>
  </testsuite>
  <testsuite name="Unrelated">
    <testcase classname="test" name="something else"/>
  </testsuite>
</testsuites>
"""
    client = _FakeDockerClient(xml)

    result = check_contract(
        _instance(),
        _env(),
        client,
        gold_patch_text="GOLD",
        contract_patch_text=_NODE_CONTRACT_PATCH,
    )

    assert result.passed is True
    assert result.test_ids == ("PQWalletContract#fromSeed derives a key from a 32-byte seed",)


def test_format_contract_reference_includes_path_and_content() -> None:
    reference = format_contract_reference(_CONTRACT_PATCH)
    assert "reference only" in reference
    assert "core/src/test/java/org/keycloak/jose/jwk/PublicPQCContractTest.java" in reference
    assert "public class PublicPQCContractTest" in reference


def test_format_contract_reference_warns_against_scope_creep() -> None:
    # A live-observed failure mode: an agent treating the reference's full file contents as
    # a template to rewrite/replace unrelated existing code, not just a description of the
    # new API surface the task actually needs.
    reference = format_contract_reference(_CONTRACT_PATCH)
    assert "ONLY the new API surface" in reference
    assert "does not " in reference and "describe or require any other change" in reference


def test_format_contract_reference_empty_patch_is_empty() -> None:
    assert format_contract_reference("") == ""


def test_check_contract_passes_when_all_contract_tests_pass() -> None:
    client = _FakeDockerClient(_CONTRACT_XML)

    result = check_contract(
        _instance(), _env(), client, gold_patch_text="GOLD", contract_patch_text=_CONTRACT_PATCH
    )

    assert result.passed is True
    assert result.test_ids == (
        "org.keycloak.jose.jwk.PublicPQCContractTest#testAlgorithmConstantsExist",
        "org.keycloak.jose.jwk.PublicPQCContractTest#testKeyTypeAKPExists",
    )
    # The unrelated failing test elsewhere in the suite must not affect the verdict.
    assert "org.example.UnrelatedTest#testSomethingElse" not in result.results


def test_check_contract_fails_when_a_contract_test_fails() -> None:
    client = _FakeDockerClient(_CONTRACT_XML_WITH_FAILURE)

    result = check_contract(
        _instance(), _env(), client, gold_patch_text="GOLD", contract_patch_text=_CONTRACT_PATCH
    )

    assert result.passed is False


def test_check_contract_removes_temporary_image() -> None:
    client = _FakeDockerClient(_CONTRACT_XML)

    check_contract(
        _instance(), _env(), client, gold_patch_text="GOLD", contract_patch_text=_CONTRACT_PATCH
    )

    assert _repositories(client.removed_images) == ["pqcbench-contract-some-id"]


def test_check_contract_raises_when_no_recognizable_class_added() -> None:
    try:
        check_contract(
            _instance(),
            _env(),
            _FakeDockerClient(""),
            gold_patch_text="GOLD",
            contract_patch_text="",
        )
    except ValueError as exc:
        assert "no recognizable" in str(exc)
    else:
        raise AssertionError("expected ValueError")


_CSHARP_CONTRACT_PATCH = """\
diff --git a/test/Proj.Tests/Classes/KexContract.cs b/test/Proj.Tests/Classes/KexContract.cs
new file mode 100644
index 0000000..1111111
--- /dev/null
+++ b/test/Proj.Tests/Classes/KexContract.cs
@@ -0,0 +1,9 @@
+namespace Proj.Tests.Classes
+{
+    [TestClass]
+    public class KexContract
+    {
+        [TestMethod]
+        public void Registered() { }
+    }
+}
"""


def test_contract_test_class_names_derives_csharp_namespace_and_class() -> None:
    # JunitXml.TestLogger reports an MSTest classname as `<namespace>.<Class>`.
    assert contract_test_class_names(_CSHARP_CONTRACT_PATCH) == ("Proj.Tests.Classes.KexContract",)


def test_contract_test_class_names_ignores_csharp_file_outside_test_dir() -> None:
    patch = _CSHARP_CONTRACT_PATCH.replace(
        "test/Proj.Tests/Classes/KexContract.cs", "src/Proj/KexContract.cs"
    )
    assert not contract_test_class_names(patch)


_KOTLIN_CONTRACT_PATCH = """\
diff --git a/src/test/kotlin/kage/crypto/mlkem/MlKemContractTest.kt b/src/test/kotlin/kage/crypto/mlkem/MlKemContractTest.kt
new file mode 100644
--- /dev/null
+++ b/src/test/kotlin/kage/crypto/mlkem/MlKemContractTest.kt
@@ -0,0 +1,7 @@
+package kage.kage.crypto.mlkem
+
+import org.junit.jupiter.api.Test
+
+class MlKemContractTest {
+  @Test fun shape() {}
+}
"""


def test_contract_test_class_names_derives_kotlin_package_and_class() -> None:
    # Gradle reports `<package>.<Class>` from the file's `package` declaration, which needn't
    # match its path (kage declares some tests in `kage.kage.*` under src/test/kotlin/kage/).
    assert contract_test_class_names(_KOTLIN_CONTRACT_PATCH) == (
        "kage.kage.crypto.mlkem.MlKemContractTest",
    )


def test_contract_test_class_names_ignores_kotlin_file_outside_test_source_set() -> None:
    patch = _KOTLIN_CONTRACT_PATCH.replace("src/test/kotlin/", "src/main/kotlin/")
    assert not contract_test_class_names(patch)


_RUBY_CONTRACT_PATCH = """\
diff --git a/spec/kem_contract_spec.rb b/spec/kem_contract_spec.rb
new file mode 100644
--- /dev/null
+++ b/spec/kem_contract_spec.rb
@@ -0,0 +1,3 @@
+RSpec.describe Iodine::Base::Crypto::X25519MLKEM768 do
+  it('exposes keypair') { described_class.keypair }
+end
"""


def test_contract_test_class_names_derives_ruby_spec_path() -> None:
    # rspec_junit_formatter's classname is the spec file's path, not its describe() names.
    assert contract_test_class_names(_RUBY_CONTRACT_PATCH) == ("spec.kem_contract_spec",)


def test_contract_test_class_names_ignores_ruby_file_outside_spec_dir() -> None:
    patch = _RUBY_CONTRACT_PATCH.replace("spec/kem_contract_spec.rb", "lib/kem_contract_spec.rb")
    assert not contract_test_class_names(patch)


def test_check_contract_applies_the_test_patch_with_the_contract() -> None:
    # A Go contract lives in a package whose base test files call signatures gold changes;
    # only the held-out test patch updates them, so it has to be applied too.
    xml = """<?xml version="1.0"?>
<testsuite>
  <testcase classname="golang.org/x/crypto/ssh" name="TestMLKEM768X25519SHA256Contract"/>
</testsuite>
"""
    client = _FakeDockerClient(xml)

    check_contract(
        _instance(),
        _env(),
        client,
        gold_patch_text="GOLD",
        contract_patch_text=_GO_CONTRACT_PATCH,
        test_patch_text="TEST-PATCH",
    )

    applied = [content for content in client.files.values() if _GO_CONTRACT_PATCH in content]
    assert applied == ["TEST-PATCH\n" + _GO_CONTRACT_PATCH]
