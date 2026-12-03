"""Unit tests for best-effort classical/PQC algorithm detection in a gold patch."""

from pqcbench.authoring.crypto_detect import detect_crypto_change

_KEYCLOAK_LIKE_DIFF = """\
diff --git a/core/src/main/java/org/keycloak/crypto/Algorithm.java b/core/src/main/java/org/keycloak/crypto/Algorithm.java
index ab6efb6e2a05..1c7f6aac0129 100755
--- a/core/src/main/java/org/keycloak/crypto/Algorithm.java
+++ b/core/src/main/java/org/keycloak/crypto/Algorithm.java
@@ -54,4 +54,8 @@ public interface Algorithm {
     String ECDH_ES_A128KW = CryptoConstants.ECDH_ES_A128KW;
     String ECDH_ES_A192KW = CryptoConstants.ECDH_ES_A192KW;
     String ECDH_ES_A256KW = CryptoConstants.ECDH_ES_A256KW;
+
+    String ML_DSA_44 =  "ML-DSA-44";
+    String ML_DSA_65 =  "ML-DSA-65";
+    String ML_DSA_87 =  "ML-DSA-87";
 }
diff --git a/core/src/main/java/org/keycloak/crypto/KeyType.java b/core/src/main/java/org/keycloak/crypto/KeyType.java
index 0de5e376b264..8991d9fd808d 100644
--- a/core/src/main/java/org/keycloak/crypto/KeyType.java
+++ b/core/src/main/java/org/keycloak/crypto/KeyType.java
@@ -22,5 +22,6 @@ public interface KeyType {
     String RSA = "RSA";
     String OCT = "OCT";
+    String AKP = "AKP";
 }
"""


def test_detects_pqc_in_added_lines() -> None:
    result = detect_crypto_change(_KEYCLOAK_LIKE_DIFF)
    assert result.after == ["ML-DSA"]


def test_detects_classical_in_context_lines() -> None:
    result = detect_crypto_change(_KEYCLOAK_LIKE_DIFF)
    assert "RSA" in result.before
    assert "ECDH" in result.before


def test_no_matches_returns_empty() -> None:
    diff = (
        "diff --git a/README.md b/README.md\n"
        "index 111..222 100644\n"
        "--- a/README.md\n"
        "+++ b/README.md\n"
        "@@ -1 +1,2 @@\n"
        " hello\n"
        "+world\n"
    )
    result = detect_crypto_change(diff)
    assert result.before == []
    assert result.after == []


def test_classical_only_in_removed_lines_still_detected() -> None:
    diff = (
        "diff --git a/x.go b/x.go\n"
        "index 111..222 100644\n"
        "--- a/x.go\n"
        "+++ b/x.go\n"
        "@@ -1,2 +1,2 @@\n"
        "-key := rsa.GenerateKey()\n"
        "+key := mlkem.GenerateKey()\n"
        " return key\n"
    )
    result = detect_crypto_change(diff)
    assert result.before == ["RSA"]
    assert result.after == ["ML-KEM"]


def test_header_lines_are_not_scanned_for_false_positives() -> None:
    # A file path containing "RSA" shouldn't trigger a match from the diff --git/index/
    # ---/+++ header lines — only real content lines should be scanned.
    diff = (
        "diff --git a/pkg/RSA_legacy/util.go b/pkg/RSA_legacy/util.go\n"
        "index 111..222 100644\n"
        "--- a/pkg/RSA_legacy/util.go\n"
        "+++ b/pkg/RSA_legacy/util.go\n"
        "@@ -1 +1,2 @@\n"
        " package legacy\n"
        "+// no crypto code touched here\n"
    )
    result = detect_crypto_change(diff)
    assert result.before == []
