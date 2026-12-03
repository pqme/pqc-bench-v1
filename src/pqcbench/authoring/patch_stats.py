"""Size of an instance's gold patch, as a rough measure of how much work the migration took
(for describing instance complexity in a write-up).

Counted over the source changes an agent actually has to write: dependency manifest/lock
files (`diff_split.is_dependency_path` plus the instance's own `dependency_paths`) are
excluded, since the harness pre-applies them on the agent's behalf and a regenerated lock
file (e.g. `package-lock.json`) would otherwise dwarf the real change. Derived from
`gold.patch` on demand rather than stored on `Instance`, so it can never go stale after a
`resplit`."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from pqcbench.authoring.diff_split import file_path_of_block, is_dependency_path, split_diff_files
from pqcbench.authoring.validate import load_instance


class PatchStats(BaseModel):
    """Size of a unified diff: files touched (and how many are brand-new), hunks, and
    added/removed lines. Binary files count as files but contribute no lines or hunks."""

    model_config = ConfigDict(frozen=True)

    files: int
    new_files: int
    hunks: int
    lines_added: int
    lines_removed: int


def patch_stats(diff_text: str, dependency_paths: Sequence[str] = ()) -> PatchStats:
    """`PatchStats` for `diff_text`, skipping dependency manifest/lock files."""
    files = new_files = hunks = added = removed = 0
    for block in split_diff_files(diff_text):
        if is_dependency_path(file_path_of_block(block), dependency_paths):
            continue
        files += 1
        in_hunk = False
        for line in block.splitlines():
            if line.startswith("new file mode"):
                new_files += 1
            elif line.startswith("@@ "):
                hunks += 1
                in_hunk = True
            elif in_hunk and line.startswith("+"):
                added += 1
            elif in_hunk and line.startswith("-"):
                removed += 1
    return PatchStats(
        files=files,
        new_files=new_files,
        hunks=hunks,
        lines_added=added,
        lines_removed=removed,
    )


def instance_stats_row(instance_dir: Path) -> dict[str, Any]:
    """One `instance-stats` CSV row: the instance's gold patch size plus its test counts,
    joinable to run results on `instance_id`."""
    instance = load_instance(instance_dir)
    stats = patch_stats(
        (instance_dir / instance.gold_patch_path).read_text(), instance.dependency_paths
    )
    return {
        "instance_id": instance.id,
        "languages": " ".join(instance.languages),
        "bucket": instance.bucket.value,
        "gold_files": stats.files,
        "gold_new_files": stats.new_files,
        "gold_hunks": stats.hunks,
        "gold_lines_added": stats.lines_added,
        "gold_lines_removed": stats.lines_removed,
        "fail_to_pass": len(instance.fail_to_pass),
        "none_to_pass": len(instance.none_to_pass),
        "pass_to_pass": len(instance.pass_to_pass),
        "parent_id": instance.parent_id or "",
        "component": instance.component or "",
        "component_role": instance.component_role.value if instance.component_role else "",
        "split_from_upstream": instance.split_provenance is not None,
        "upstream_gold_commit": (
            instance.split_provenance.upstream_gold_commit
            if instance.split_provenance
            else instance.gold_commit
        ),
    }
