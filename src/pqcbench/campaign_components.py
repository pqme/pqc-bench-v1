"""Which components whole-migration results fell short on, summarized (`campaign analyze`).

`results.json` keeps each result's `component_diagnosis` (built from the parent's measured
component variants; `authoring.components`), and `component_failures.csv` lists every
failed test. These two views count them instead:

- `component_summary.csv`: one row per (result, component) of every result with a
  diagnosis: the component's role, its isolating tests failed and in total, its shared tests
  failed, and whether it is implicated (an isolating test failed).
- `component_by_role.csv`: per agent, model and role (`keygen`, `encaps`, ...): over the
  results whose parent has a component in that role, how many implicate it alone, how many
  only together with other components, and the isolating tests failed out of all.

A component no test isolates can only ever be implicated together with others (shared), so
read `implicated_shared` next to `implicated`. Results of one parent are the same tasks
under different models, not independent samples of a role.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pqcbench.report import MergedResult

# Components whose variant names no shared role (`Instance.component_role` is set only when
# a general crypto term fits): pooled in `component_by_role.csv` under this label, listed by
# name in `component_summary.csv`.
NO_ROLE = "(no shared role)"

COMPONENT_SUMMARY_FIELDS = [
    "instance_id",
    "agent",
    "model",
    "source_run",
    "resolved",
    "component",
    "role",
    "implicated",
    "isolating_failed",
    "isolating_total",
    "shared_failed",
]
BY_ROLE_FIELDS = [
    "agent",
    "model",
    "role",
    "results",
    "implicated",
    "implicated_shared_only",
    "not_implicated",
    "isolating_failed",
    "isolating_total",
]


def component_summary(
    rows: Iterable[MergedResult], roles: Mapping[tuple[str, str], str]
) -> list[dict[str, Any]]:
    """One row per (result, component) of `rows` with a component diagnosis. `roles` maps
    `(parent id, component)` to the variant's role."""
    out: list[dict[str, Any]] = []
    for row in rows:
        diagnosis = row.component_diagnosis
        if diagnosis is None:
            continue
        for component, result in sorted(diagnosis.components.items()):
            out.append(
                {
                    "instance_id": row.instance_id,
                    "agent": row.agent,
                    "model": row.model.removeprefix("openrouter/"),
                    "source_run": row.source_run,
                    "resolved": row.score == "C",
                    "component": component,
                    "role": roles.get((row.instance_id, component), ""),
                    "implicated": bool(result.isolating_failed),
                    "isolating_failed": len(result.isolating_failed),
                    "isolating_total": result.isolating_total,
                    "shared_failed": len(result.shared_failed),
                }
            )
    return out


def component_by_role(summary: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """`component_by_role.csv` from `component_summary`'s rows (see the module docstring)."""
    groups: dict[tuple[Any, Any, str], list[dict[str, Any]]] = {}
    for row in summary:
        groups.setdefault((row["agent"], row["model"], row["role"] or NO_ROLE), []).append(row)
    out: list[dict[str, Any]] = []
    for (agent, model, role), group in sorted(groups.items(), key=lambda g: str(g[0])):
        implicated = sum(r["implicated"] for r in group)
        shared_only = sum(not r["implicated"] and r["shared_failed"] > 0 for r in group)
        out.append(
            {
                "agent": agent,
                "model": model,
                "role": role,
                "results": len(group),
                "implicated": implicated,
                "implicated_shared_only": shared_only,
                "not_implicated": len(group) - implicated - shared_only,
                "isolating_failed": sum(r["isolating_failed"] for r in group),
                "isolating_total": sum(r["isolating_total"] for r in group),
            }
        )
    return out
