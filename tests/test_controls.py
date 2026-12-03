"""`controls`: what the reference and starting-code controls submit and expect."""

from __future__ import annotations

from pqcbench.controls import control_ok, reference_submission
from pqcbench.scorer.patch_scorer import ScoreResult
from tests.test_patch_scorer import _instance


def _diff(path: str) -> str:
    return f"diff --git a/{path} b/{path}\n--- a/{path}\n+++ b/{path}\n@@ -1 +1 @@\n-x\n+y\n"


def test_the_reference_submission_leaves_out_dependency_files_like_an_agent_must() -> None:
    gold = _diff("pom.xml") + _diff("src/Kem.java") + _diff("build/extra.cmake")
    kept = reference_submission(_instance(dependency_paths=("build/extra.cmake",)), gold)
    assert kept == _diff("src/Kem.java")


def _result(**fields: object) -> ScoreResult:
    return ScoreResult(correct=False, explanation="", **fields)  # type: ignore[arg-type]


def test_the_reference_control_must_be_correct() -> None:
    assert control_ok("reference", ScoreResult(correct=True, explanation=""))
    assert not control_ok("reference", _result(rejection_reason="tests_missing"))


def test_the_starting_code_must_pass_no_fail_to_pass_test() -> None:
    measured = {"fail_to_pass_failed": 3, "fail_to_pass_absent": 0, "fail_to_pass_total": 3}
    assert control_ok("starting_code", _result(rejection_reason="tests_failed", **measured))
    one_passes = {**measured, "fail_to_pass_passed": 1, "fail_to_pass_failed": 2}
    assert not control_ok("starting_code", _result(rejection_reason="tests_failed", **one_passes))
    # The held-out tests can't apply without the migration: also a negative result.
    assert control_ok("starting_code", _result(rejection_reason="test_patch_apply_failed"))
    # Held-out tests that don't compile without the migration: a negative result too.
    assert control_ok("starting_code", _result(rejection_reason="build_failed"))
    assert not control_ok("starting_code", ScoreResult(correct=True, explanation=""))
