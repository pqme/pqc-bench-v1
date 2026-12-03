"""Analysis that keeps a campaign's two tracks apart: whole-migration instances and component
variants (see `COMPONENT_VARIANTS_GUIDE.md`).

A variant of a parent shares its repo, commits and most of its tests with it, so variants are
not independent samples and their pass rate is not comparable to a whole migration's. Nothing
here pools the two: the campaign summary is split by `track`, and the views below relate a
parent's results to its components' (`profile_rows`, `compositional_rows`) or compare components
across parents by shared role (`role_rows`).

Pure functions over per-cell tallies, so they need neither the run files nor `campaign.py`
(which builds the tallies and imports this module, not the other way round). A tally is
`(results, passed)` for one `(agent, model, instance_id)`, counting only valid, non-excluded
results.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

from pydantic import BaseModel, ConfigDict

from pqcbench.schema import Instance

TRACK_WHOLE = "whole"
TRACK_COMPONENT = "component"
TRACKS = (TRACK_WHOLE, TRACK_COMPONENT)

# Columns added to every `results.csv`/`excluded.csv` row.
TRACK_COLUMNS = ("track", "parent_id", "component", "component_role")

Tallies = Mapping[tuple[str, str, str], tuple[int, int]]


def instance_track(instances: Mapping[str, Instance], instance_id: str) -> str:
    """`"component"` for a component variant, `"whole"` for everything else (including an
    id this mapping doesn't know, so analysis without instance data keeps its old shape)."""
    instance = instances.get(instance_id)
    return TRACK_COMPONENT if instance is not None and instance.parent_id else TRACK_WHOLE


def track_columns(instances: Mapping[str, Instance], instance_id: str) -> dict[str, str]:
    """`TRACK_COLUMNS` for one result row, empty strings where they don't apply."""
    instance = instances.get(instance_id)
    return {
        "track": instance_track(instances, instance_id),
        "parent_id": (instance.parent_id or "") if instance else "",
        "component": (instance.component or "") if instance else "",
        "component_role": (
            instance.component_role.value if instance and instance.component_role else ""
        ),
    }


def has_components(instances: Mapping[str, Instance], instance_ids: Iterable[str]) -> bool:
    """Whether any of `instance_ids` is a component variant."""
    return any(
        instance_track(instances, instance_id) == TRACK_COMPONENT for instance_id in instance_ids
    )


def _rate(passed: int, results: int) -> float | None:
    return passed / results if results else None


class ProfileRow(BaseModel):
    """One instance's result for one (agent, model), grouped under its parent: the parent's
    own whole-migration result (`unit="whole"`) beside each of its components'
    (`unit="component"`)."""

    model_config = ConfigDict(frozen=True)

    agent: str
    model: str
    parent_id: str
    unit: str
    component: str
    component_role: str
    instance_id: str
    results: int
    passed: int
    pass_rate: float | None


class CompositionalRow(BaseModel):
    """A parent's whole-migration result next to the sum of its components', per (agent,
    model). `all_components_passed` is true when every counted component result passed
    (`None`: there are none); `integration_gap` is true when it is, yet not every whole
    result did: the model can do each part when the rest is given but not the whole (`None`
    unless both sides have results)."""

    model_config = ConfigDict(frozen=True)

    agent: str
    model: str
    parent_id: str
    whole_results: int
    whole_passed: int
    components: int
    component_results: int
    component_passed: int
    all_components_passed: bool | None
    integration_gap: bool | None


class RoleRow(BaseModel):
    """Component variants with the same shared role (`schema.ComponentRole`) pooled across
    parents, per (agent, model): how a model does at, say, `keygen` in general. Variants
    without a role are left out. `components` and `parents` count what had results."""

    model_config = ConfigDict(frozen=True)

    agent: str
    model: str
    component_role: str
    components: int
    parents: int
    results: int
    passed: int
    pass_rate: float | None


def _parent_of(instances: Mapping[str, Instance], instance_id: str) -> str:
    instance = instances.get(instance_id)
    return (instance.parent_id if instance else None) or instance_id


def _parents_in_order(instances: Mapping[str, Instance], instance_ids: list[str]) -> list[str]:
    parents: list[str] = []
    for instance_id in instance_ids:
        parent = _parent_of(instances, instance_id)
        if parent not in parents:
            parents.append(parent)
    return parents


def profile_rows(
    agents: list[str],
    models: list[str],
    instance_ids: list[str],
    tallies: Tallies,
    instances: Mapping[str, Instance],
) -> list[ProfileRow]:
    """A `ProfileRow` per (agent, model, instance), for every parent that has at least one
    component variant in `instance_ids`. A parent not in `instance_ids` simply has no `whole`
    row."""
    wanted = [
        parent
        for parent in _parents_in_order(instances, instance_ids)
        if any(
            instance_track(instances, i) == TRACK_COMPONENT and _parent_of(instances, i) == parent
            for i in instance_ids
        )
    ]
    rows: list[ProfileRow] = []
    for agent in agents:
        for model in models:
            for parent in wanted:
                for instance_id in instance_ids:
                    if _parent_of(instances, instance_id) != parent:
                        continue
                    results, passed = tallies.get((agent, model, instance_id), (0, 0))
                    columns = track_columns(instances, instance_id)
                    rows.append(
                        ProfileRow(
                            agent=agent,
                            model=model,
                            parent_id=parent,
                            unit=columns["track"],
                            component=columns["component"],
                            component_role=columns["component_role"],
                            instance_id=instance_id,
                            results=results,
                            passed=passed,
                            pass_rate=_rate(passed, results),
                        )
                    )
    return rows


def _composition(
    agent: str, model: str, parent: str, variants: list[str], tallies: Tallies
) -> CompositionalRow:
    """The `CompositionalRow` of one (agent, model, parent) and its component variants."""
    whole_results, whole_passed = tallies.get((agent, model, parent), (0, 0))
    variant_tallies = [tallies.get((agent, model, i), (0, 0)) for i in variants]
    component_results = sum(results for results, _ in variant_tallies)
    component_passed = sum(passed for _, passed in variant_tallies)
    all_passed = component_passed == component_results if component_results else None
    gap = (
        all_passed and whole_passed < whole_results
        if all_passed is not None and whole_results
        else None
    )
    return CompositionalRow(
        agent=agent,
        model=model,
        parent_id=parent,
        whole_results=whole_results,
        whole_passed=whole_passed,
        components=sum(1 for results, _ in variant_tallies if results),
        component_results=component_results,
        component_passed=component_passed,
        all_components_passed=all_passed,
        integration_gap=gap,
    )


def compositional_rows(
    agents: list[str],
    models: list[str],
    instance_ids: list[str],
    tallies: Tallies,
    instances: Mapping[str, Instance],
) -> list[CompositionalRow]:
    """A `CompositionalRow` per (agent, model, parent) for every parent with a component
    variant in `instance_ids`."""
    rows: list[CompositionalRow] = []
    for parent in _parents_in_order(instances, instance_ids):
        variants = [
            i
            for i in instance_ids
            if _parent_of(instances, i) == parent
            and instance_track(instances, i) == TRACK_COMPONENT
        ]
        if variants:
            rows.extend(
                _composition(agent, model, parent, variants, tallies)
                for agent in agents
                for model in models
            )
    return rows


def role_rows(
    agents: list[str],
    models: list[str],
    instance_ids: list[str],
    tallies: Tallies,
    instances: Mapping[str, Instance],
) -> list[RoleRow]:
    """A `RoleRow` per (agent, model, role) for every role a component variant in
    `instance_ids` has, in order of first appearance."""
    roles: list[str] = []
    for instance_id in instance_ids:
        role = track_columns(instances, instance_id)["component_role"]
        if role and role not in roles:
            roles.append(role)
    rows: list[RoleRow] = []
    for agent in agents:
        for model in models:
            for role in roles:
                members = [
                    i for i in instance_ids if track_columns(instances, i)["component_role"] == role
                ]
                with_results = [i for i in members if tallies.get((agent, model, i), (0, 0))[0] > 0]
                results = sum(tallies.get((agent, model, i), (0, 0))[0] for i in members)
                passed = sum(tallies.get((agent, model, i), (0, 0))[1] for i in members)
                rows.append(
                    RoleRow(
                        agent=agent,
                        model=model,
                        component_role=role,
                        components=len(with_results),
                        parents=len({_parent_of(instances, i) for i in with_results}),
                        results=results,
                        passed=passed,
                        pass_rate=_rate(passed, results),
                    )
                )
    return rows
