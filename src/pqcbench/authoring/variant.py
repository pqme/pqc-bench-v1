"""`pqcbench derive-variant`: turn one component of a parent instance into a component
variant instance (see `schema.ComponentSpec` and `COMPONENT_VARIANTS_GUIDE.md`).

A variant is a full `Instance` in its own directory, so the dataset, scorer, campaigns and
reports treat it like any other. What is derived, never hand-written:

- `gold.patch`: the reverse of the parent's hole patch for the component, i.e. the change
  the agent has to make to get from the stubbed tree back to the parent's gold tree.
- `instance.json`: the parent's repo, commits and metadata, the paths that link the variant
  to its parent (`test_patch_path`, `hole_patch_path`), and a problem statement worded from
  the parent's and the component's description. `fail_to_pass`/`none_to_pass`/
  `pass_to_pass` stay empty: `pqcbench discover-tests` measures them.
- no `environment.yaml`: a variant uses its parent's (`environments.load_environment`), so it
  can't drift from it. One that needs a narrower `test_command` gets its own file, written by
  hand; `derive-variant` never creates or overwrites one.
- `supplement.yaml`: an empty scaffold, written only if absent, so `pqcbench merge` can pick
  up a variant's own `enrichment.patch` by filename like any other instance's.

`raw.diff`, the parent's gold/test patches and the hole stay in the parent's directory and
are read from there (`validate.read_*`), so a `resplit` of the parent reaches its variants.
"""

from __future__ import annotations

from pathlib import Path

from pqcbench.authoring.components import (
    find_component,
    load_component_spec,
    reverse_patch,
    variant_problem_statement,
)
from pqcbench.authoring.draft import (
    DRAFT_FILENAME,
    ENRICHMENT_PATCH_FILENAME,
    InstanceDraft,
)
from pqcbench.authoring.environments import load_environment
from pqcbench.authoring.supplement import SUPPLEMENT_FILENAME, Supplement
from pqcbench.authoring.validate import check_freshness, load_instance_for_discovery
from pqcbench.schema import (
    Component,
    Instance,
    component_variant_id,
    functional_environment_json,
)

VARIANT_GOLD_PATCH_FILENAME = "gold.patch"


def _variant_draft(
    parent: Instance, parent_draft: InstanceDraft, component: Component, *, own_enrichment: bool
) -> InstanceDraft:
    """The variant's `instance.json`: everything about the parent's repo and migration
    carried over, plus the links to the parent and the component. Measured fields stay
    empty."""
    return InstanceDraft(
        id=component_variant_id(parent.id, component.id),
        repo_url=parent_draft.repo_url,
        languages=parent_draft.languages,
        base_commit=parent_draft.base_commit,
        gold_commit=parent_draft.gold_commit,
        gold_patch_path=VARIANT_GOLD_PATCH_FILENAME,
        test_patch_path=f"../{parent.id}/{parent.test_patch_path}",
        enrichment_patch_path=ENRICHMENT_PATCH_FILENAME if own_enrichment else None,
        dependency_paths=parent_draft.dependency_paths,
        problem_statement=variant_problem_statement(parent.problem_statement, component),
        bucket=parent_draft.bucket,
        crypto_change=parent_draft.crypto_change,
        source_url=parent_draft.source_url,
        upstream_url=parent_draft.upstream_url,
        split_provenance=parent_draft.split_provenance,
        parent_id=parent.id,
        component=component.id,
        component_role=component.role,
        hole_patch_path=f"../{parent.id}/{component.hole_patch_path}",
        _todo=["fail_to_pass"],
    )


def derive_variant(
    bench_root: Path, parent_id: str, component_id: str, *, force: bool = False
) -> Path:
    """Write the component variant of `parent_id` for `component_id` under
    `bench_root/instances/` and return its directory.

    Refuses to overwrite an existing variant unless `force`; with `force`, `instance.json`
    and `gold.patch` are rewritten (so any measured `fail_to_pass` is dropped and has to be
    re-measured, which is right: the hole they were measured against may have changed) while
    an `environment.yaml` override, `supplement.yaml` and `enrichment.patch` are left alone.

    Raises `ValueError` for a parent that can't have variants (a variant itself, or an
    `expect_declined` instance), an unknown component, or a hole that can't be reversed, and
    `FileNotFoundError` for a missing `components.yaml` or hole file."""
    instances_dir = bench_root / "instances"
    parent_dir = instances_dir / parent_id
    parent = load_instance_for_discovery(parent_dir)
    if parent.parent_id is not None:
        raise ValueError(f"{parent_id} is itself a component variant; derive from its parent")
    if parent.expect_declined:
        raise ValueError(f"{parent_id} is expect_declined; there is no gold patch to withhold")

    component = find_component(load_component_spec(parent_dir), component_id)
    hole_file = parent_dir / component.hole_patch_path
    if not hole_file.is_file():
        raise FileNotFoundError(f"hole patch for {component_id!r} not found at {hole_file}")
    gold_patch = reverse_patch(hole_file.read_text())

    variant_id = component_variant_id(parent_id, component_id)
    variant_dir = instances_dir / variant_id
    if variant_dir.exists() and not force:
        raise FileExistsError(f"{variant_dir} already exists; pass --force to regenerate it")

    parent_draft = InstanceDraft.model_validate_json((parent_dir / DRAFT_FILENAME).read_text())
    draft = _variant_draft(
        parent,
        parent_draft,
        component,
        own_enrichment=(variant_dir / ENRICHMENT_PATCH_FILENAME).is_file(),
    )

    variant_dir.mkdir(parents=True, exist_ok=True)
    (variant_dir / VARIANT_GOLD_PATCH_FILENAME).write_text(gold_patch)
    draft.write(variant_dir)
    if not (variant_dir / SUPPLEMENT_FILENAME).exists():
        Supplement().write(variant_dir)
    return variant_dir


def reusable_gold_passing(variant: Instance, variant_dir: Path) -> frozenset[str] | None:
    """The tests that pass at the gold checkpoint, taken from the parent's own measurement
    instead of running that checkpoint again — or `None` when that would not be the same
    measurement and the variant has to run it itself.

    The gold checkpoint (parent gold + test patch, no hole) is identical for every variant
    of a parent, and discovery already measured it for the parent: its `fail_to_pass` and
    `pass_to_pass` together are exactly the tests that passed there. That holds only while:

    - the parent has been measured and is not stale (`check_freshness`),
    - the variant runs the same functional environment (a narrower `test_command` runs a
      different set of tests), and
    - the variant adds no tests of its own (`enrichment_patch_path`): those pass at gold
      and are not in the parent's lists.

    Skipping the gold checkpoint saves a build and two full test runs per variant."""
    if variant.parent_id is None or variant.enrichment_patch_path is not None:
        return None
    parent_dir = variant_dir.parent / variant.parent_id
    try:
        parent = load_instance_for_discovery(parent_dir)
        parent_env = load_environment(parent_dir)
        variant_env = load_environment(variant_dir)
    except (FileNotFoundError, ValueError):
        return None
    if parent.discovery_fingerprint is None or check_freshness(parent, parent_dir) is not None:
        return None
    if functional_environment_json(parent_env) != functional_environment_json(variant_env):
        return None
    return frozenset(parent.fail_to_pass) | frozenset(parent.pass_to_pass)


def own_test_check_inputs(
    variant: Instance, variant_dir: Path
) -> tuple[bool, frozenset[str] | None]:
    """What `discover_variant_tests` needs to notice own tests that never ran: whether the
    variant's own `enrichment.patch` creates test files, and every test the parent measured
    (`None` while the parent is unmeasured, which switches the check off)."""
    if variant.parent_id is None or variant.enrichment_patch_path is None:
        return False, None
    patch_file = variant_dir / variant.enrichment_patch_path
    adds_files = patch_file.is_file() and "\nnew file mode" in "\n" + patch_file.read_text()
    try:
        parent = load_instance_for_discovery(variant_dir.parent / variant.parent_id)
    except (FileNotFoundError, ValueError):
        return adds_files, None
    if parent.discovery_fingerprint is None:
        return adds_files, None
    return adds_files, frozenset(parent.fail_to_pass) | frozenset(parent.pass_to_pass)
