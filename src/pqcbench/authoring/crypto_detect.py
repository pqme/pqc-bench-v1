"""Best-effort detection of classical/PQC algorithm mentions in a gold patch, used to
auto-fill `Instance.crypto_change` at ingest time.

A keyword scan over diff text, not semantic analysis — a strong candidate, not a
certainty. `supplement.yaml`'s `crypto_change` field remains available to override or
fill in what this misses (e.g. an algorithm identified only by a library-specific name not
in these lists).
"""

from __future__ import annotations

import re

from pqcbench.schema import CryptoChange

# (canonical name, bare regex fragment — boundary-wrapped and case-folded by `_matches`),
# checked against the classical algorithms PQC migrations actually replace/complement
# (asymmetric key exchange and signatures).
_CLASSICAL_PATTERNS: tuple[tuple[str, str], ...] = (
    ("RSA", r"RSA"),
    ("DSA", r"DSA"),
    ("ECDSA", r"ECDSA"),
    ("ECDH", r"ECDH"),
    ("DH", r"Diffie-Hellman|DHE?"),
    ("Ed25519", r"Ed25519"),
    ("Ed448", r"Ed448"),
    ("X25519", r"X25519"),
    ("X448", r"X448"),
    ("ElGamal", r"ElGamal"),
)

_PQC_PATTERNS: tuple[tuple[str, str], ...] = (
    ("ML-KEM", r"ML-?KEM"),
    ("ML-DSA", r"ML-?DSA"),
    ("SLH-DSA", r"SLH-?DSA"),
    ("FN-DSA", r"FN-?DSA"),
    ("Kyber", r"Kyber"),
    ("Dilithium", r"Dilithium"),
    ("SPHINCS+", r"SPHINCS\+?"),
    ("Falcon", r"Falcon"),
    ("FrodoKEM", r"FrodoKEM"),
    ("NTRU", r"NTRU"),
    ("NTRU Prime", r"sntrup\d*|NTRU ?Prime"),
    ("BIKE", r"BIKE"),
    ("HQC", r"HQC"),
    ("Classic McEliece", r"Classic ?McEliece"),
)

# Unified-diff lines that are structural noise, not patch content — excluded from scanning
# so a file path or hash happening to contain a matching substring can't false-positive.
_HEADER_PREFIXES = ("diff --git ", "index ", "--- ", "+++ ")


def _added_lines(diff_text: str) -> str:
    return "\n".join(
        line
        for line in diff_text.splitlines()
        if line.startswith("+") and not line.startswith("+++")
    )


def _non_header_lines(diff_text: str) -> str:
    return "\n".join(
        line for line in diff_text.splitlines() if not line.startswith(_HEADER_PREFIXES)
    )


def _matches(text: str, patterns: tuple[tuple[str, str], ...]) -> list[str]:
    """Names whose pattern appears in `text` as a standalone token: case-insensitive (so
    idiomatic lowercase code like Go's `rsa.GenerateKey` is caught), and bounded by
    "not another letter/digit" rather than regex `\\b` — `\\b` treats `_` as a word
    character, so it wouldn't match e.g. `ECDH` inside the Java constant `ECDH_ES_A128KW`.
    """
    found: set[str] = set()
    for name, pattern in patterns:
        regex = re.compile(rf"(?<![A-Za-z0-9])(?:{pattern})(?![A-Za-z0-9])", re.IGNORECASE)
        if regex.search(text):
            found.add(name)
    return sorted(found)


def detect_crypto_change(gold_patch: str) -> CryptoChange:
    """PQC names mentioned in added lines -> `after`. Classical names mentioned anywhere
    in the patch (added, removed, or surrounding context) -> `before`, since a hybrid
    migration commonly keeps the classical algorithm visible right next to the new one."""
    added = _added_lines(gold_patch)
    everything = _non_header_lines(gold_patch)

    after = _matches(added, _PQC_PATTERNS)
    before = _matches(everything, _CLASSICAL_PATTERNS)
    return CryptoChange(before=before, after=after)
