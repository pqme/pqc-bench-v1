"""`campaign_components`: per-component and per-role counts of what results fell short on."""

from __future__ import annotations

from pqcbench.campaign_components import component_by_role, component_summary
from pqcbench.report import ComponentDiagnosisResult, ComponentResult
from tests.test_campaign_paired import _row


def test_components_are_counted_per_result_and_pooled_by_role() -> None:
    row = _row("p1", "m", "I", "tests_failed").model_copy(
        update={
            "component_diagnosis": ComponentDiagnosisResult(
                failing_components=["keygen"],
                components={
                    "keygen": ComponentResult(isolating_failed=["t1"], isolating_total=3),
                    "encaps": ComponentResult(shared_failed=["t2"]),
                    "decaps": ComponentResult(isolating_total=2),
                },
            )
        }
    )
    roles = {("p1", "keygen"): "keygen", ("p1", "encaps"): "encaps", ("p1", "decaps"): "decaps"}
    summary = component_summary([row], roles)
    keygen = next(r for r in summary if r["component"] == "keygen")
    assert (keygen["implicated"], keygen["isolating_failed"], keygen["isolating_total"]) == (
        True,
        1,
        3,
    )
    by_role = {r["role"]: r for r in component_by_role(summary)}
    assert by_role["keygen"]["implicated"] == 1
    assert by_role["encaps"]["implicated_shared_only"] == 1
    assert by_role["decaps"]["not_implicated"] == 1
