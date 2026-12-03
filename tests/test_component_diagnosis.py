"""`diagnose_components`: failed graded tests attributed to components via the matrix."""

from pqcbench.authoring.components import component_matrix, diagnose_components
from pqcbench.schema import component_variant_id
from tests.test_components import _instance


def _parent_and_variants():
    parent = _instance("lib", ["t_keygen", "t_encaps", "t_roundtrip", "t_glue"])
    variants = [
        _instance(component_variant_id("lib", name), tests, parent="lib", component=name)
        for name, tests in (
            ("keygen", ["t_keygen", "t_roundtrip"]),
            ("encaps", ["t_encaps", "t_roundtrip"]),
        )
    ]
    return parent, component_matrix(parent, variants)


def test_names_the_components_whose_isolating_tests_failed() -> None:
    parent, matrix = _parent_and_variants()
    results = {"t_keygen": False, "t_encaps": True, "t_roundtrip": True, "t_glue": True}
    diagnosis = diagnose_components(matrix, parent, results)
    assert diagnosis.failing_components == ("keygen",)
    assert diagnosis.components["keygen"].isolating_failed == ("t_keygen",)
    assert diagnosis.components["encaps"].failing is False


def test_a_shared_failure_alone_does_not_blame_a_component() -> None:
    parent, matrix = _parent_and_variants()
    results = {"t_keygen": True, "t_encaps": True, "t_roundtrip": False, "t_glue": True}
    diagnosis = diagnose_components(matrix, parent, results)
    assert diagnosis.failing_components == ()
    assert diagnosis.components["keygen"].shared_failed == ("t_roundtrip",)
    assert diagnosis.components["encaps"].shared_failed == ("t_roundtrip",)
    # ...but the verdict still names who is implicated, so a failed run is never "none".
    assert diagnosis.verdict == ("encaps+keygen",)


def test_verdict_skips_a_shared_group_already_failing_on_its_own() -> None:
    parent, matrix = _parent_and_variants()
    results = {"t_keygen": False, "t_encaps": True, "t_roundtrip": False, "t_glue": True}
    assert diagnose_components(matrix, parent, results).verdict == ("keygen",)


def test_verdict_names_uncovered_and_regressed_failures() -> None:
    parent, matrix = _parent_and_variants()
    parent = parent.model_copy(update={"pass_to_pass": ["t_old"]})
    results = {"t_keygen": True, "t_encaps": True, "t_roundtrip": True, "t_glue": False}
    diagnosis = diagnose_components(matrix, parent, results)
    assert diagnosis.verdict == ("uncovered", "pass-to-pass")
    assert diagnosis.regressed_failed == ("t_old",)
    passing = dict(results, t_glue=True, t_old=True)
    assert diagnose_components(matrix, parent, passing).verdict == ()


def test_unreported_tests_count_as_failed_and_uncovered_failures_are_listed() -> None:
    parent, matrix = _parent_and_variants()
    diagnosis = diagnose_components(matrix, parent, {"t_keygen": True, "t_roundtrip": True})
    assert diagnosis.failing_components == ("encaps",)
    assert diagnosis.uncovered_failed == ("t_glue",)
    assert diagnosis.summary()["failing_components"] == ["encaps"]


def _measured(instance, *, f2p, p2p):
    return instance.model_copy(
        update={"fail_to_pass": f2p, "pass_to_pass": p2p, "discovery_fingerprint": "x"}
    )


def test_set_problems_accepts_the_parents_suite() -> None:
    from pqcbench.authoring.components import variant_test_set_problems

    parent = _measured(_instance("lib", ["x"]), f2p=["a"], p2p=["b", "c"])
    variant = _measured(
        _instance(component_variant_id("lib", "k"), ["x"], parent="lib", component="k"),
        f2p=["a", "b"],
        p2p=["c"],
    )
    assert variant_test_set_problems(parent, variant) == []


def test_set_problems_flags_a_missing_parent_test_and_unowned_extras() -> None:
    from pqcbench.authoring.components import variant_test_set_problems

    parent = _measured(_instance("lib", ["x"]), f2p=["a"], p2p=["b"])
    variant = _measured(
        _instance(component_variant_id("lib", "k"), ["x"], parent="lib", component="k"),
        f2p=["a"],
        p2p=["z"],
    )
    problems = variant_test_set_problems(parent, variant)
    assert len(problems) == 2
    own = variant.model_copy(update={"enrichment_patch_path": "enrichment.patch"})
    assert len(variant_test_set_problems(parent, own)) == 1


def test_set_problems_waits_for_a_measurement() -> None:
    from pqcbench.authoring.components import variant_test_set_problems

    parent = _instance("lib", ["x"])
    variant = _instance(component_variant_id("lib", "k"), ["x"], parent="lib", component="k")
    assert variant_test_set_problems(parent, variant) == []
