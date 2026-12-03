"""The draft instance record `pqcbench ingest` writes before a human fills in the fields
that can't be auto-derived from a source URL alone."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from pqcbench.schema import ComponentRole, CryptoChange, SplitProvenance

DRAFT_FILENAME = "instance.json"
RAW_DIFF_FILENAME = "raw.diff"
CONTRACT_PATCH_FILENAME = "contract.patch"
ENRICHMENT_PATCH_FILENAME = "enrichment.patch"
ENVIRONMENT_FILENAME = "environment.yaml"


class InstanceDraft(BaseModel):
    """Same shape as `pqcbench.schema.Instance`, but with the fields a human must still
    supply relaxed to plain `str` placeholders instead of their real validated types
    (`bucket`), plus `todo`/`gold_paths`/`test_paths` bookkeeping for review, and the
    `test_patterns`/`ignore_patterns` the split used, so a later `resplit` reproduces it.

    `pqcbench validate` reads this back, drops the bookkeeping fields, and attempts to
    parse the rest as a real `Instance` — so the actual validation rules live in exactly
    one place (`schema.py`), not duplicated here.
    """

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    id: str
    repo_url: str
    languages: list[str]
    base_commit: str
    gold_commit: str
    gold_patch_path: str
    test_patch_path: str
    contract_test_path: str | None = None
    enrichment_patch_path: str | None = None
    dependency_paths: list[str] = Field(default_factory=list)
    problem_statement: str
    bucket: str
    expect_declined: bool = False
    fail_to_pass: list[str] = Field(default_factory=list)
    none_to_pass: list[str] = Field(default_factory=list)
    pass_to_pass: list[str] = Field(default_factory=list)
    crypto_change: CryptoChange = Field(default_factory=CryptoChange)
    source_url: str
    upstream_url: str | None = None
    split_provenance: SplitProvenance | None = None
    parent_id: str | None = None
    component: str | None = None
    component_role: ComponentRole | None = None
    hole_patch_path: str | None = None
    discovery_fingerprint: str | None = None
    last_pushed_discovery_fingerprint: str | None = None

    todo: list[str] = Field(default_factory=list, alias="_todo")
    gold_paths: list[str] = Field(default_factory=list, alias="_gold_paths")
    test_paths: list[str] = Field(default_factory=list, alias="_test_paths")
    test_patterns: list[str] = Field(default_factory=list, alias="_test_patterns")
    ignore_patterns: list[str] = Field(default_factory=list, alias="_ignore_patterns")

    def write(self, instance_dir: Path) -> Path:
        """Write this draft as `<instance_dir>/instance.json`, aliased field names first
        (`_todo` etc.) so the on-disk file matches what a human/`validate` expects to read."""
        path = instance_dir / DRAFT_FILENAME
        path.write_text(self.model_dump_json(indent=2, by_alias=True) + "\n")
        return path


def list_instance_ids(bench_root: Path) -> list[str]:
    """Every drafted/frozen instance id under `bench_root/instances/` (has an
    `instance.json`, valid or not) — a cheap filename scan, not a schema validation (see
    `authoring.validate.load_all_instances` for that). Used both by `pqcbench
    list-instances` and by `cli.py`'s `--path`/instance-id shell completion, where staying
    fast matters more than usual — a shell blocks on this every time a user hits Tab."""
    instances_dir = bench_root / "instances"
    if not instances_dir.is_dir():
        return []
    return sorted(p.name for p in instances_dir.iterdir() if (p / DRAFT_FILENAME).is_file())
