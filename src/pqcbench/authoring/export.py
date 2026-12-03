"""One instance as a dataset record (`scripts/export_dataset.py` writes one per line).

Every record carries `parent_id`, `component` and `component_role` (all `None` for a
whole-migration instance), so the two tracks separate with a filter.

A component variant can't be rebuilt from `base_commit` alone: the agent starts from the
parent's gold patch with one component stubbed out. Its record therefore carries
`starting_patch`, the single net diff `base_commit` -> that tree (`materialize.
starting_tree_patch`), in both modes. It is safe to hand to an agent: the component only
appears in it as stubs. The two patches it is made of are not, since the parent's gold patch
contains the component's implementation, so an agent-safe record never carries them, nor
the variant's gold patch (the reversed hole). The oracle export adds `hole_patch`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pqcbench.authoring.environments import load_environment
from pqcbench.authoring.git_runner import GitRunner
from pqcbench.authoring.materialize import starting_tree_patch
from pqcbench.authoring.validate import read_provided_patch_texts, read_test_patch_text
from pqcbench.schema import Instance


def variant_starting_patch(
    instance: Instance, instance_dir: Path, git: GitRunner, github_token: str | None
) -> str:
    """The net starting patch of component variant `instance` (see the module docstring)."""
    return starting_tree_patch(
        str(instance.repo_url),
        instance.base_commit,
        read_provided_patch_texts(instance, instance_dir),
        git,
        github_token=github_token,
    )


def instance_to_record(
    instance: Instance,
    instance_dir: Path,
    *,
    agent_safe: bool,
    starting_patch: str | None = None,
) -> dict[str, Any]:
    """`instance` as a JSON-ready record. `agent_safe` drops everything an agent must never
    see (gold/test/hole patches, environment, the test-id lists). A component variant needs
    its net `starting_patch` (`variant_starting_patch`); passing none raises `ValueError`
    rather than emitting a record that can't be used to rebuild the task."""
    record: dict[str, Any] = {
        "instance_id": instance.id,
        "repo": str(instance.repo_url),
        "languages": instance.languages,
        "base_commit": instance.base_commit,
        "gold_commit": instance.gold_commit,
        "problem_statement": instance.problem_statement,
        "bucket": instance.bucket.value,
        "expect_declined": instance.expect_declined,
        "crypto_change": instance.crypto_change.model_dump(),
        "dependency_paths": list(instance.dependency_paths),
        "source_url": str(instance.source_url) if instance.source_url else None,
        "upstream_url": instance.upstream_url,
        "split_provenance": (
            instance.split_provenance.model_dump() if instance.split_provenance else None
        ),
        "parent_id": instance.parent_id,
        "component": instance.component,
        "component_role": instance.component_role.value if instance.component_role else None,
    }

    if instance.parent_id is not None:
        if starting_patch is None:
            raise ValueError(f"{instance.id} is a component variant: it needs a starting_patch")
        record["starting_patch"] = starting_patch

    if instance.contract_test_path is not None:
        record["contract_patch"] = (instance_dir / instance.contract_test_path).read_text()

    if agent_safe:
        return record

    record["environment"] = load_environment(instance_dir).model_dump(mode="json")
    record["gold_patch"] = (instance_dir / instance.gold_patch_path).read_text()
    record["test_patch"] = read_test_patch_text(instance, instance_dir)
    if instance.hole_patch_path is not None:
        record["hole_patch"] = (instance_dir / instance.hole_patch_path).read_text()
    record["fail_to_pass"] = instance.fail_to_pass
    record["none_to_pass"] = instance.none_to_pass
    record["pass_to_pass"] = instance.pass_to_pass
    return record
