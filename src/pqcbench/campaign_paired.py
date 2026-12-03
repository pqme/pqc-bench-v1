"""Paired, per-task views of a campaign with several models (`campaign analyze`).

Every model ran on the same tasks, so the comparison is paired: `paired.csv` puts each
task's outcome under every model side by side, and `paired_summary.csv` counts, for each
pair of models, the tasks both resolved, only one resolved, and neither. Tasks from the
same repository (or the same upstream change split into several tasks, `split_provenance`)
are not independent, so each row names its `repository`, and the summary counts the
distinct repositories behind each cell too. With one trial per task the counts are
descriptive; no test of significance is implied.
"""

from __future__ import annotations

from collections.abc import Mapping
from itertools import combinations
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pqcbench.report import MergedResult
    from pqcbench.schema import Instance

PAIRED_SUMMARY_FIELDS = [
    "agent",
    "model_a",
    "model_b",
    "tasks",
    "both_resolved",
    "only_a_resolved",
    "only_b_resolved",
    "neither_resolved",
    "repositories",
    "repositories_only_a",
    "repositories_only_b",
]


def repository(instance: Instance | None, instance_id: str) -> str:
    """`owner/name` of the instance's upstream repository (the mirror's, if it has none)."""
    if instance is None:
        return instance_id
    url = str(instance.upstream_url or instance.repo_url).rstrip("/").removesuffix(".git")
    return "/".join(url.split("/")[-2:])


def _resolved(rows: list[MergedResult]) -> float:
    return sum(row.score == "C" for row in rows) / len(rows)


def _by_cell(rows: list[MergedResult]) -> dict[tuple[str, str | None, str], list[MergedResult]]:
    grouped: dict[tuple[str, str | None, str], list[MergedResult]] = {}
    for row in rows:
        # Run files name the model `openrouter/<id>`; campaign.yaml lists it as `<id>`.
        model = row.model.removeprefix("openrouter/")
        grouped.setdefault((row.instance_id, row.agent, model), []).append(row)
    return grouped


def paired_rows(
    rows: list[MergedResult], models: list[str], instances: Mapping[str, Instance]
) -> tuple[list[str], list[dict[str, Any]]]:
    """`(fieldnames, rows)` for `paired.csv`: one row per (task, agent). For each model,
    `<model>:resolved` (the share of its trials that resolved the task: 1 or 0 with one
    trial; empty when it has none) and `<model>:outcome` (the rejection reason, or
    `resolved`)."""
    grouped = _by_cell(rows)
    keys = sorted({(instance_id, agent) for instance_id, agent, _ in grouped})
    fields = ["instance_id", "agent", "repository", "split_provenance"]
    for model in models:
        fields += [f"{model}:resolved", f"{model}:outcome"]
    out: list[dict[str, Any]] = []
    for instance_id, agent in keys:
        instance = instances.get(instance_id)
        row: dict[str, Any] = {
            "instance_id": instance_id,
            "agent": agent,
            "repository": repository(instance, instance_id),
            "split_provenance": bool(instance and instance.split_provenance),
        }
        for model in models:
            trials = grouped.get((instance_id, agent, model), [])
            row[f"{model}:resolved"] = _resolved(trials) if trials else ""
            row[f"{model}:outcome"] = (
                "; ".join(
                    t.rejection_reason or ("resolved" if t.score == "C" else "?") for t in trials
                )
                if trials
                else ""
            )
        out.append(row)
    return fields, out


def _agreement(
    grouped: dict[tuple[str, str | None, str], list[MergedResult]],
    tasks: list[str],
    agent: str | None,
    model_a: str,
    model_b: str,
) -> dict[str, list[str]]:
    """The tasks both models resolved, only one did, or neither (a model resolves a task
    when most of its trials did)."""
    counts: dict[str, list[str]] = {"both": [], "only_a": [], "only_b": [], "neither": []}
    for instance_id in tasks:
        a = _resolved(grouped[(instance_id, agent, model_a)]) > 0.5
        b = _resolved(grouped[(instance_id, agent, model_b)]) > 0.5
        key = "both" if a and b else "only_a" if a else "only_b" if b else "neither"
        counts[key].append(instance_id)
    return counts


def paired_summary(
    rows: list[MergedResult], models: list[str], instances: Mapping[str, Instance]
) -> list[dict[str, Any]]:
    """`paired_summary.csv`: per agent and pair of models, over the tasks both have a result
    for, how many each resolved alone, both or neither (a task counts as resolved by a model
    when most of its trials resolved it), and the distinct repositories behind them."""
    grouped = _by_cell(rows)
    agents = sorted({agent for _, agent, _ in grouped}, key=str)
    summary: list[dict[str, Any]] = []
    for agent in agents:
        for model_a, model_b in combinations(models, 2):
            tasks = sorted(
                instance_id
                for instance_id, a, model in grouped
                if a == agent and model == model_a and (instance_id, agent, model_b) in grouped
            )
            counts = _agreement(grouped, tasks, agent, model_a, model_b)

            def repos(ids: list[str]) -> int:
                return len({repository(instances.get(i), i) for i in ids})

            summary.append(
                {
                    "agent": agent,
                    "model_a": model_a,
                    "model_b": model_b,
                    "tasks": len(tasks),
                    "both_resolved": len(counts["both"]),
                    "only_a_resolved": len(counts["only_a"]),
                    "only_b_resolved": len(counts["only_b"]),
                    "neither_resolved": len(counts["neither"]),
                    "repositories": repos(tasks),
                    "repositories_only_a": repos(counts["only_a"]),
                    "repositories_only_b": repos(counts["only_b"]),
                }
            )
    return summary
