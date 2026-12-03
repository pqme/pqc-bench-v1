"""`pqcbench validate`: schema-check a drafted/edited `instance.json` against the real
`Instance` model, plus confirm its patch files exist.

This is the shallow (schema + filesystem) half of validation. Confirming that
`fail_to_pass` actually fails at `base_commit` and passes after `gold_patch` is applied is
`pqcbench discover-tests`'s job (`discover.py`), not this one.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, ValidationError
from pydantic_core import ErrorDetails

from pqcbench.authoring.diff_split import extract_dependency_patch
from pqcbench.authoring.components import (
    find_component,
    hole_file_paths,
    load_component_spec,
    reverse_patch,
    variant_test_set_problems,
)
from pqcbench.authoring.discover import compute_discovery_fingerprint
from pqcbench.authoring.draft import DRAFT_FILENAME, ENVIRONMENT_FILENAME, RAW_DIFF_FILENAME
from pqcbench.authoring.environments import load_environment
from pqcbench.schema import Environment, Instance

_BOOKKEEPING_KEYS = (
    "_todo",
    "_gold_paths",
    "_test_paths",
    "_test_patterns",
    "_ignore_patterns",
)


class ValidationResult(BaseModel):
    """The outcome of validating one instance directory."""

    model_config = ConfigDict(frozen=True)

    id: str
    ok: bool
    errors: tuple[str, ...] = ()


def _format_pydantic_error(error: ErrorDetails) -> str:
    loc = ".".join(str(part) for part in error["loc"]) if error["loc"] else "<root>"
    return f"{loc}: {error['msg']}"


def load_instance(instance_dir: Path) -> Instance:
    """Load and schema-validate `instance_dir/instance.json` as an `Instance`, dropping the
    draft's `_todo`/`_gold_paths`/`_test_paths`/`_test_patterns`/`_ignore_patterns`
    bookkeeping fields first. Raises
    `ValidationError` (e.g. an unfilled `"TODO"` field, or a remaining `_todo` isn't itself
    checked here — see `validate_instance_dir` for that) if it isn't yet a valid instance."""
    raw = json.loads((instance_dir / DRAFT_FILENAME).read_text())
    cleaned = {key: value for key, value in raw.items() if key not in _BOOKKEEPING_KEYS}
    return Instance.model_validate(cleaned)


def load_instance_for_discovery(instance_dir: Path) -> Instance:
    """Load `instance_dir/instance.json` for `pqcbench discover-tests`, which is the thing
    that *populates* `fail_to_pass` — so it can't require `fail_to_pass` already be
    non-empty the way `load_instance`/a frozen `Instance` does. Everything else (bucket,
    commit SHAs, ...) is still validated normally.

    Neither `docker/runner.py` nor `authoring/discover.py` reads `fail_to_pass`/
    `pass_to_pass`/`none_to_pass` off the `Instance` they're given (only `scorer/
    patch_scorer.py` does, at actual scoring time) — so a placeholder here is inert and
    never leaks into `discover-tests`'s output, which overwrites these fields with the real
    discovered values regardless."""
    raw = json.loads((instance_dir / DRAFT_FILENAME).read_text())
    cleaned = {key: value for key, value in raw.items() if key not in _BOOKKEEPING_KEYS}
    if not cleaned.get("fail_to_pass"):
        cleaned["fail_to_pass"] = ["__pending_discovery__"]
    return Instance.model_validate(cleaned)


def parent_instance_dir(instance: Instance, instance_dir: Path) -> Path:
    """Where a component variant's parent lives: a sibling directory named `parent_id`.
    Every file a variant shares with its parent (raw diff, gold patch, test patch, hole) is
    read from there rather than copied, so a `resplit` of the parent reaches the variant."""
    if instance.parent_id is None:
        raise ValueError(f"{instance.id} is not a component variant")
    return instance_dir.parent / instance.parent_id


def load_parent_instance(instance: Instance, instance_dir: Path) -> tuple[Instance, Path]:
    """A component variant's parent `Instance` and its directory. The parent may still be a
    draft (`load_instance_for_discovery` doesn't require `fail_to_pass`)."""
    parent_dir = parent_instance_dir(instance, instance_dir)
    return load_instance_for_discovery(parent_dir), parent_dir


def read_test_patch_text(instance: Instance, instance_dir: Path) -> str:
    """`test_patch_path`'s content, plus `enrichment_patch_path`'s if the instance has one
    (concatenated — both are unified diffs, so this reads as a single multi-file patch to
    every consumer: `discover-tests`, scoring, and the freshness check below). The one place
    these two files are combined; every other reader goes through this rather than reading
    `test_patch_path` alone, so an instance's hand-authored enrichment always contributes to
    fail_to_pass/none_to_pass/pass_to_pass wherever test_patch_text does.

    A component variant's `test_patch_path` points at its parent's `test.patch`, so the
    parent's own enrichment (if any) is added here, before the variant's: the variant is
    graded on the same suite as its parent, plus whatever tests were written for this
    component alone."""
    text = (instance_dir / instance.test_patch_path).read_text()
    if instance.parent_id is not None:
        parent, parent_dir = load_parent_instance(instance, instance_dir)
        if parent.enrichment_patch_path is not None:
            text += (parent_dir / parent.enrichment_patch_path).read_text()
    if instance.enrichment_patch_path is not None:
        text += (instance_dir / instance.enrichment_patch_path).read_text()
    return text


def read_raw_diff_text(instance: Instance, instance_dir: Path) -> str:
    """The instance's `raw.diff`: a component variant has none of its own, so its parent's
    is used (it is only read to fingerprint what the instance was derived from)."""
    if instance.parent_id is not None:
        instance_dir = parent_instance_dir(instance, instance_dir)
    return (instance_dir / RAW_DIFF_FILENAME).read_text()


def read_provided_patch_texts(instance: Instance, instance_dir: Path) -> tuple[str, ...]:
    """The patches a component variant starts from, in the order they are applied on top of
    `base_commit`: the parent's full gold patch, then the hole that stubs one component back
    out of it. Empty for a whole-migration instance, which starts from `base_commit` itself
    (plus `gold_patch`'s dependency hunks, handled separately).

    Never hand these to the agent as text: the agent's checkout is built from them, and the
    stubs they leave are all it sees (see `docker/sandbox.py`)."""
    if instance.parent_id is None:
        return ()
    parent, parent_dir = load_parent_instance(instance, instance_dir)
    assert instance.hole_patch_path is not None  # guaranteed by Instance's validator
    return (
        (parent_dir / parent.gold_patch_path).read_text(),
        (instance_dir / instance.hole_patch_path).read_text(),
    )


def read_scope_paths(instance: Instance, instance_dir: Path) -> tuple[str, ...] | None:
    """The existing files a component variant's submission may modify: the files its hole
    touches (`components.hole_file_paths`), which are exactly the files the component's real
    implementation changes. `None` for a whole-migration instance, which has no such limit.
    New files are always allowed; see `scorer.patch_scorer._out_of_scope_paths`."""
    if instance.hole_patch_path is None:
        return None
    return hole_file_paths((instance_dir / instance.hole_patch_path).read_text())


def instance_dependency_patch(instance: Instance, gold_patch_text: str) -> str:
    """The dependency-manifest/lock hunks of `gold_patch_text` that are pre-applied for the
    agent. Empty for a component variant: its provided patches already carry the parent's
    whole gold patch, dependency hunks included, and its own gold patch (the reversed hole)
    is not what the base checkpoint is built from."""
    if instance.parent_id is not None:
        return ""
    return extract_dependency_patch(gold_patch_text, instance.dependency_paths)


def check_freshness(instance: Instance, instance_dir: Path) -> str | None:
    """`None` if `instance.discovery_fingerprint` still matches this instance's current
    on-disk content (`raw.diff`, `gold.patch`, `test.patch`/`enrichment.patch`, and the
    functional slice of `environment.yaml` — see `discover.compute_discovery_fingerprint`'s
    docstring for exactly what's covered and why; deliberately not `contract.patch`, which
    never contributes to fail_to_pass/none_to_pass/pass_to_pass), or if there's nothing to
    check yet (`discovery_fingerprint` is `None` — discover-tests hasn't been run, or
    predates this field). Otherwise a human-readable staleness message: the frozen
    fail_to_pass/none_to_pass/pass_to_pass no longer necessarily reflects what's actually on
    disk for this instance, because one of its inputs changed after `discover-tests` last
    ran and nothing re-runs it automatically (this is the harness's highest-consequence
    place for a silent mistake, hence checking it in `pqcbench validate` rather than
    trusting it stays correct forever)."""
    if instance.discovery_fingerprint is None:
        return None
    try:
        env = load_environment(instance_dir)
    except FileNotFoundError as exc:
        return f"cannot check discovery freshness: {exc}"
    raw_diff_text = read_raw_diff_text(instance, instance_dir)
    gold_patch_text = (instance_dir / instance.gold_patch_path).read_text()
    test_patch_text = read_test_patch_text(instance, instance_dir)
    current = compute_discovery_fingerprint(
        raw_diff_text,
        gold_patch_text,
        test_patch_text,
        env,
        instance_dependency_patch(instance, gold_patch_text),
        provided_patch_texts=read_provided_patch_texts(instance, instance_dir),
    )
    if current != instance.discovery_fingerprint:
        return (
            "stale discovery_fingerprint: raw.diff, gold_patch, test_patch, "
            "enrichment_patch, or environment.yaml has changed since "
            f"`pqcbench discover-tests {instance.id}` last ran — recorded "
            "fail_to_pass/none_to_pass/pass_to_pass may no longer be correct; re-run "
            "discover-tests to refresh them"
        )
    return None


# A Rust doc test's ID, as cargo2junit writes it: "<file> - <item path> (line N)".
_RUST_DOC_TEST_ID = re.compile(r" - .*\(line \d+\)$")


def embedded_test_problems(instance: Instance) -> list[str]:
    """Graded tests the scorer cannot keep intact. A test in a test file is protected by
    path (`patch_scorer.strip_test_changes`), and an inline `#[cfg(test)]` item by
    `embedded_tests`. A Rust doc test is neither: it lives in a doc comment a submission may
    edit, and its ID carries a line number, so a submission that shifts the lines above it
    makes it look missing. Drop doc tests from the `test_command` (no `cargo test --doc`)."""
    doc_tests = [
        test_id
        for test_id in [*instance.fail_to_pass, *instance.pass_to_pass]
        if _RUST_DOC_TEST_ID.search(test_id)
    ]
    if not doc_tests:
        return []
    return [
        f"{len(doc_tests)} graded Rust doc test(s), which the scorer can't protect and whose "
        f"IDs move with line numbers, e.g. {doc_tests[0]!r}: leave `--doc` out of test_command"
    ]


def validate_instance_dir(instance_dir: Path, check_staleness: bool = False) -> ValidationResult:
    """Validate `instance_dir/instance.json` (and its referenced patch files and
    `environment.yaml`) against `pqcbench.schema.Instance`/`Environment`. `check_staleness`
    additionally checks `discovery_fingerprint` freshness (`check_freshness`) — off by
    default since `load_all_instances` (building the eval dataset) intentionally doesn't
    want a stale-but-otherwise-valid instance silently dropped, only `pqcbench validate`
    itself opts in."""
    raw = json.loads((instance_dir / DRAFT_FILENAME).read_text())
    instance_id = raw.get("id", instance_dir.name)
    remaining_todo = raw.get("_todo", [])

    errors: list[str] = []
    if remaining_todo:
        errors.append(f"still has _todo fields to fill in: {', '.join(remaining_todo)}")

    try:
        instance = load_instance(instance_dir)
    except ValidationError as exc:
        errors.extend(_format_pydantic_error(error) for error in exc.errors())
        return ValidationResult(id=instance_id, ok=False, errors=tuple(errors))

    patch_fields = [
        ("gold_patch_path", instance.gold_patch_path),
        ("test_patch_path", instance.test_patch_path),
    ]
    if instance.contract_test_path is not None:
        patch_fields.append(("contract_test_path", instance.contract_test_path))
    if instance.enrichment_patch_path is not None:
        patch_fields.append(("enrichment_patch_path", instance.enrichment_patch_path))
    if instance.hole_patch_path is not None:
        patch_fields.append(("hole_patch_path", instance.hole_patch_path))
    missing_patch = False
    for field_name, patch_path in patch_fields:
        if not (instance_dir / patch_path).is_file():
            errors.append(f"{field_name} {patch_path!r} does not exist under {instance_dir}")
            missing_patch = True

    if instance.parent_id is not None and not missing_patch:
        errors.extend(check_variant_consistency(instance, instance_dir))

    env: Environment | None = None
    try:
        env = load_environment(instance_dir)
    except FileNotFoundError as exc:
        errors.append(str(exc))
    except Exception as exc:  # pylint: disable=broad-exception-caught
        errors.append(f"environment.yaml: {exc}")

    errors.extend(embedded_test_problems(instance))

    if check_staleness and env is not None and not missing_patch:
        staleness = check_freshness(instance, instance_dir)
        if staleness:
            errors.append(staleness)

    return ValidationResult(id=instance.id, ok=not errors, errors=tuple(errors))


# What a variant's own environment.yaml may not change: how the repo is built. Narrowing how
# the tests run (`test_command`, `warmup_command`, `timeout_seconds`) is the only reason to have
# one, and anything else would let the variant silently differ from its parent.
_INHERITED_ENVIRONMENT_FIELDS = (
    "base_image",
    "setup_commands",
    "build_command",
    "workdir",
    "docker_in_docker",
)


def _check_environment_override(instance_dir: Path, parent_dir: Path) -> list[str]:
    """Errors for a variant `environment.yaml` that changes more than how tests are run. Empty
    when the variant has no file of its own (it inherits the parent's)."""
    if not (instance_dir / ENVIRONMENT_FILENAME).is_file():
        return []
    try:
        own = load_environment(instance_dir)
        parent_env = load_environment(parent_dir)
    except (FileNotFoundError, ValueError, yaml.YAMLError):
        return []  # reported by the environment check itself
    differing = [
        name
        for name in _INHERITED_ENVIRONMENT_FIELDS
        if getattr(own, name) != getattr(parent_env, name)
    ]
    if not differing:
        return []
    return [
        f"environment.yaml differs from the parent's in {', '.join(differing)}: a variant's own "
        "environment may only change how tests run (test_command, warmup_command, "
        "timeout_seconds), so it can't drift from the parent's build"
    ]


def check_variant_consistency(instance: Instance, instance_dir: Path) -> list[str]:
    """Problems with a component variant's link to its parent: the parent exists and is a
    whole-migration instance, its `components.yaml` lists this component with this hole
    and role, and the variant's `gold_patch_path` is the reverse of the hole (it is derived
    from it, so a hand-edit of the hole without re-running `derive-variant --force` shows
    up here). An empty list for a variant that is consistent."""
    hole_path = instance.hole_patch_path
    if instance.parent_id is None or instance.component is None or hole_path is None:
        return []
    parent_dir = parent_instance_dir(instance, instance_dir)
    try:
        parent, _ = load_parent_instance(instance, instance_dir)
    except (FileNotFoundError, ValidationError) as exc:
        return [f"parent {instance.parent_id!r} cannot be loaded from {parent_dir}: {exc}"]

    errors: list[str] = []
    if parent.parent_id is not None:
        errors.append(f"parent {parent.id!r} is itself a component variant")
    try:
        component = find_component(load_component_spec(parent_dir), instance.component)
    except (FileNotFoundError, ValueError, yaml.YAMLError) as exc:
        errors.append(f"parent's components.yaml: {exc}")
    else:
        listed = os.path.normpath(os.path.abspath(parent_dir / component.hole_patch_path))
        used = os.path.normpath(os.path.abspath(instance_dir / hole_path))
        if listed != used:
            errors.append(f"hole_patch_path {hole_path!r} is not the parent's {listed}")
        if component.role != instance.component_role:
            errors.append(
                f"component_role {instance.component_role} differs from the parent's "
                f"components.yaml ({component.role}); re-run `derive-variant --force`"
            )
    errors.extend(_check_environment_override(instance_dir, parent_dir))
    errors.extend(f"test set: {problem}" for problem in variant_test_set_problems(parent, instance))
    try:
        reversed_hole = reverse_patch((instance_dir / hole_path).read_text())
    except ValueError as exc:
        errors.append(f"hole_patch_path {hole_path!r} cannot be reversed: {exc}")
    else:
        if (instance_dir / instance.gold_patch_path).read_text() != reversed_hole:
            errors.append(
                f"gold_patch_path {instance.gold_patch_path!r} is not the reverse of "
                f"{hole_path!r}; re-run `pqcbench derive-variant --force`"
            )
    return errors


def load_all_instances(bench_root: Path, *, include_variants: bool = False) -> list[Instance]:
    """Every fully-valid (schema-checked, `_todo`-empty, patch files present) instance
    under `bench_root/instances/` — used to build the eval dataset, so a draft instance
    someone's still working on is silently excluded rather than breaking a `pqcbench run`
    that isn't even about that instance.

    Component variants (`parent_id` set) are left out unless `include_variants`: they are a
    separate track from the whole-migration instances, never pooled into a default run or an
    `--all-instances` campaign, and the agent sandbox and scorer don't build them yet (they
    need the parent's gold patch and the hole applied first), so running one as if it were
    a whole migration would silently start the agent from the wrong tree."""
    instances_dir = bench_root / "instances"
    if not instances_dir.is_dir():
        return []

    instances: list[Instance] = []
    for instance_dir in sorted(p for p in instances_dir.iterdir() if p.is_dir()):
        if not (instance_dir / DRAFT_FILENAME).is_file():
            continue
        if validate_instance_dir(instance_dir).ok:
            instance = load_instance(instance_dir)
            if instance.parent_id is None or include_variants:
                instances.append(instance)
    return instances
