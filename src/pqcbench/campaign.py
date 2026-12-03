"""Campaigns: a named, frozen evaluation spec (instances x agents x models x trials, plus the
settings that affect results) whose runs accumulate in one git-tracked directory.

    campaigns/<name>/
      campaign.yaml      the spec, hand-edited (`Campaign`)
      exclusions.yaml    results ruled out, written only by `pqcbench campaign exclude`
      runs/run-<id>.json one per round of `pqcbench campaign run` (`report.write_results`)
      analysis/          `pqcbench campaign analyze` output, regenerable from runs/

Inspect logs and agent patches are large and stay under the gitignored
`<results_dir>/campaigns/<name>/`.

A *cell* is one (instance, agent, model). `campaign run` keeps running rounds, one trial per
cell that's short, until every cell has `trials` valid results. A valid result is one that
was scored and isn't excluded. An errored sample doesn't count, so a crashed run is resumed
by running again. A sample stopped by a budget limit does count: it's a real outcome under
the campaign's budget, and retrying it would quietly give that cell more budget than the
others.

Runs are append-only. To redo a cell, exclude its result with a reason, then run again;
to add trials, raise `trials`. Changing a pinned setting, or re-measuring an instance (its
`discovery_fingerprint` changes), after results exist would mix results from two different
setups, so `campaign_problems` reports it and `campaign run`/`analyze` refuse until the
stale results are excluded. Adding instances, agents or models is fine: it only adds cells.

Kept free of `inspect_ai` imports (`pqcbench.report` is imported lazily) so shell
completion, which lists campaigns and runs, stays fast."""

from __future__ import annotations

import csv
import json
import subprocess
from collections import Counter
from collections.abc import Iterable, Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, NamedTuple

import yaml
from pydantic import BaseModel, ConfigDict, Field, create_model, field_validator, model_validator

from pqcbench.campaign_tracks import (
    TRACK_COLUMNS,
    TRACKS,
    compositional_rows,
    has_components,
    instance_track,
    profile_rows,
    role_rows,
    track_columns,
)
from pqcbench.config import CAMPAIGNS_DIR, EvalSettings

if TYPE_CHECKING:
    from pqcbench.report import MergedResult
    from pqcbench.schema import Instance

CAMPAIGN_FILENAME = "campaign.yaml"
EXCLUSIONS_FILENAME = "exclusions.yaml"
RUNS_DIRNAME = "runs"
ANALYSIS_DIRNAME = "analysis"
SCHEMA_COMMENT = "# yaml-language-server: $schema=../../schemas/campaign.schema.json\n"

# `EvalSettings` fields that change what a result means, pinned in `campaign.yaml` so a
# stray `.env` edit can't change them mid-campaign. The rest only change throughput or
# guard one invocation (concurrency, request/docker timeouts, whole-run budgets) and are
# still read from the environment.
PINNED_SETTINGS: tuple[str, ...] = (
    "temperature",
    "max_output_tokens_per_turn",
    "max_tool_output_bytes",
    "bash_timeout_seconds",
    "enable_compaction",
    "max_agent_messages",
    "max_per_instance_tokens",
    "max_agent_cost_usd",
)


def _required_field(name: str) -> Any:
    """`EvalSettings.<name>`'s type and constraints, without its default: a campaign pins
    every one explicitly instead of inheriting whatever `EvalSettings` defaults to later."""
    # pylint: disable-next=unsubscriptable-object  # pydantic's model_fields is a classproperty
    field = EvalSettings.model_fields[name]
    annotation = (
        Annotated[field.annotation, *field.metadata] if field.metadata else field.annotation
    )
    return (annotation, Field(..., description=field.description))


CampaignSettings = create_model(
    "CampaignSettings",
    __config__=ConfigDict(extra="forbid", frozen=True),
    **{name: _required_field(name) for name in PINNED_SETTINGS},
)


class Campaign(BaseModel):
    """`campaign.yaml`. The campaign's name is its directory name."""

    model_config = ConfigDict(extra="forbid")

    description: str = Field(default="", description="What this campaign is for.")
    instances: list[str] = Field(min_length=1, description="Instance ids, listed explicitly.")
    agents: list[str] = Field(min_length=1, description="Agent ids (eval.agent_ids).")
    models: list[str] = Field(min_length=1, description="OpenRouter model ids (models.yaml).")
    trials: int = Field(
        default=1,
        ge=1,
        description="Valid results wanted per (instance, agent, model) cell. Raising it "
        "makes the next `campaign run` add the extra trials.",
    )
    settings: CampaignSettings = Field(  # type: ignore[valid-type]
        description="Result-affecting EvalSettings, pinned for every run of this campaign."
    )

    @field_validator("instances", "agents", "models")
    @classmethod
    def _unique(cls, values: list[str]) -> list[str]:
        duplicates = sorted(value for value, count in Counter(values).items() if count > 1)
        if duplicates:
            raise ValueError(f"listed more than once: {', '.join(duplicates)}")
        return values

    def eval_settings(self, base: EvalSettings) -> EvalSettings:
        """`base` (the environment's settings) with this campaign's pinned values on top."""
        # pylint: disable-next=no-member  # pylint reads the Field(...) default, not the model
        return base.model_copy(update=self.settings.model_dump())


class Exclusion(BaseModel):
    """One entry in `exclusions.yaml`: every result matching all of the given fields is left
    out of coverage and analysis. At least one field besides `reason` is required."""

    model_config = ConfigDict(extra="forbid")

    run: str | None = Field(default=None, description="run-<id>, the result's source_run.")
    instance: str | None = None
    agent: str | None = None
    model: str | None = None
    reason: str = Field(min_length=1)
    excluded_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    @model_validator(mode="after")
    def _has_selector(self) -> Exclusion:
        if not any((self.run, self.instance, self.agent, self.model)):
            raise ValueError("an exclusion needs at least one of run/instance/agent/model")
        return self

    def matches(self, row: MergedResult) -> bool:
        """Whether this exclusion covers `row`."""
        return (
            (self.run is None or self.run == row.source_run)
            and (self.instance is None or self.instance == row.instance_id)
            and (self.agent is None or self.agent == row.agent)
            and (self.model is None or self.model == spec_model_id(row.model))
        )


class Cell(NamedTuple):
    """One (instance, agent, model) combination of the spec."""

    instance: str
    agent: str
    model: str


class CellStatus(BaseModel):
    """What the campaign's results hold for one cell."""

    model_config = ConfigDict(frozen=True)

    cell: Cell
    valid: int
    errored: int
    excluded: int


def spec_model_id(model: str) -> str:
    """A run's `openrouter/<id>` model name as `campaign.yaml` lists it."""
    return model.removeprefix("openrouter/")


def run_name(run: str) -> str:
    """`run-<id>`, accepting the id with or without its `run-` prefix."""
    return run if run.startswith("run-") else f"run-{run}"


def campaign_dir(name: str, root: Path | None = None) -> Path:
    """`campaigns/<name>/`; `root` overrides the `campaigns/` directory (for tests)."""
    return (root or CAMPAIGNS_DIR) / name


def runs_dir(name: str, root: Path | None = None) -> Path:
    """`campaigns/<name>/runs/`."""
    return campaign_dir(name, root) / RUNS_DIRNAME


def campaign_results_dir(results_dir: Path, name: str) -> Path:
    """Where a campaign's Inspect logs and agent patches go (gitignored, like `results/`)."""
    return results_dir / "campaigns" / name


def list_campaigns(root: Path | None = None) -> list[str]:
    """Names of every directory under `campaigns/` holding a `campaign.yaml`."""
    root = root or CAMPAIGNS_DIR
    if not root.is_dir():
        return []
    return sorted(path.name for path in root.iterdir() if (path / CAMPAIGN_FILENAME).is_file())


def list_runs(name: str, root: Path | None = None) -> list[str]:
    """`run-<id>` names of the campaign's run files, oldest first."""
    return sorted(path.stem for path in runs_dir(name, root).glob("run-*.json"))


def load_campaign(name: str, root: Path | None = None) -> Campaign:
    """`campaigns/<name>/campaign.yaml`, validated. Raises `ValueError` if there's none."""
    path = campaign_dir(name, root) / CAMPAIGN_FILENAME
    if not path.is_file():
        known = ", ".join(list_campaigns(root)) or "none"
        raise ValueError(f"no campaign {name!r} ({path} not found). Campaigns: {known}")
    return Campaign.model_validate(yaml.safe_load(path.read_text()) or {})


def write_new_campaign(name: str, campaign: Campaign, root: Path | None = None) -> Path:
    """Create `campaigns/<name>/` with `campaign.yaml` and an empty `runs/`. Refuses to
    overwrite an existing campaign."""
    directory = campaign_dir(name, root)
    if directory.exists():
        raise ValueError(f"{directory} already exists")
    (directory / RUNS_DIRNAME).mkdir(parents=True)
    (directory / RUNS_DIRNAME / ".gitkeep").touch()
    path = directory / CAMPAIGN_FILENAME
    body = yaml.safe_dump(campaign.model_dump(mode="json"), sort_keys=False, width=100)
    path.write_text(SCHEMA_COMMENT + body)
    return path


def load_exclusions(name: str, root: Path | None = None) -> list[Exclusion]:
    """`exclusions.yaml`'s entries, oldest first; empty if there's no file yet."""
    path = campaign_dir(name, root) / EXCLUSIONS_FILENAME
    if not path.is_file():
        return []
    return [Exclusion.model_validate(entry) for entry in yaml.safe_load(path.read_text()) or []]


def add_exclusion(name: str, exclusion: Exclusion, root: Path | None = None) -> Path:
    """Append `exclusion` to `exclusions.yaml`, keeping earlier entries as they are."""
    path = campaign_dir(name, root) / EXCLUSIONS_FILENAME
    entries = [entry.model_dump(exclude_none=True) for entry in load_exclusions(name, root)]
    entries.append(exclusion.model_dump(exclude_none=True))
    path.write_text(yaml.safe_dump(entries, sort_keys=False, width=100))
    return path


def load_results(name: str, root: Path | None = None) -> list[MergedResult]:
    """Every sample row from the campaign's run files (`report.merge_results`)."""
    # Deferred: pqcbench.report imports inspect_ai; see the module docstring.
    from pqcbench.report import merge_results  # pylint: disable=import-outside-toplevel

    return merge_results([runs_dir(name, root)])


def load_run_metadata(name: str, root: Path | None = None) -> dict[str, dict[str, Any]]:
    """`{run-<id>: metadata}` for each of the campaign's run files."""
    metadata: dict[str, dict[str, Any]] = {}
    for path in sorted(runs_dir(name, root).glob("run-*.json")):
        data = json.loads(path.read_text())
        metadata[path.stem] = {} if isinstance(data, list) else (data.get("metadata") or {})
    return metadata


def is_valid(row: MergedResult) -> bool:
    """Whether a result counts towards its cell: scored, and not ended by an error."""
    return row.score is not None and not (row.termination_reason or "").startswith("error")


def excluded_by(row: MergedResult, exclusions: Iterable[Exclusion]) -> Exclusion | None:
    """The first exclusion covering `row`, if any."""
    return next((exclusion for exclusion in exclusions if exclusion.matches(row)), None)


def cells(campaign: Campaign) -> list[Cell]:
    """Every cell of the spec, in instance/agent/model order."""
    return [
        Cell(instance, agent, model)
        for instance in campaign.instances
        for agent in campaign.agents
        for model in campaign.models
    ]


def row_cell(row: MergedResult) -> Cell:
    """The cell a result belongs to."""
    return Cell(row.instance_id, row.agent or "", spec_model_id(row.model))


def cell_statuses(
    campaign: Campaign, rows: list[MergedResult], exclusions: list[Exclusion]
) -> list[CellStatus]:
    """Valid/errored/excluded result counts for every cell in the spec. Rows for cells no
    longer in the spec (an instance or model removed from `campaign.yaml`) are ignored."""
    counts: dict[Cell, Counter[str]] = {cell: Counter() for cell in cells(campaign)}
    for row in rows:
        counter = counts.get(row_cell(row))
        if counter is None:
            continue
        if excluded_by(row, exclusions):
            counter["excluded"] += 1
        elif is_valid(row):
            counter["valid"] += 1
        else:
            counter["errored"] += 1
    return [
        CellStatus(cell=cell, valid=c["valid"], errored=c["errored"], excluded=c["excluded"])
        for cell, c in counts.items()
    ]


def missing_trials(campaign: Campaign, statuses: list[CellStatus]) -> dict[Cell, int]:
    """`{cell: trials still needed}` for every cell short of `campaign.trials`."""
    return {
        status.cell: campaign.trials - status.valid
        for status in statuses
        if status.valid < campaign.trials
    }


def campaign_problems(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    name: str,
    campaign: Campaign,
    rows: list[MergedResult],
    exclusions: list[Exclusion],
    run_metadata: dict[str, dict[str, Any]],
    fingerprints: dict[str, str | None],
    *,
    agent_ids: Iterable[str],
    model_ids: Iterable[str],
) -> list[str]:
    """Everything that makes the campaign's results inconsistent with its spec, each with
    what to do about it. Empty means safe to run and analyze.

    `fingerprints` is the current `discovery_fingerprint` of each instance in the spec. A
    run file records the fingerprints it ran against (`campaign_run_metadata`); runs
    recorded before campaigns existed don't, so they're only checked for settings."""
    problems: list[str] = []
    unknown_agents = sorted(set(campaign.agents) - set(agent_ids))
    unknown_models = sorted(set(campaign.models) - set(model_ids))
    if unknown_agents:
        problems.append(f"unknown agent(s) in campaign.yaml: {', '.join(unknown_agents)}")
    if unknown_models:
        problems.append(f"model(s) not in models.yaml: {', '.join(unknown_models)}")

    pinned = campaign.settings.model_dump()
    spec_cells = set(cells(campaign))
    stale_settings: dict[str, set[str]] = {}
    stale_fingerprints: dict[str, set[str]] = {}
    valid_runs: set[str] = set()
    for row in rows:
        if row_cell(row) not in spec_cells or excluded_by(row, exclusions) or not is_valid(row):
            continue
        valid_runs.add(row.source_run)
        metadata = run_metadata.get(row.source_run, {})
        recorded = metadata.get("settings") or {}
        for key, value in pinned.items():
            if key in recorded and recorded[key] != value:
                stale_settings.setdefault(row.source_run, set()).add(
                    f"{key}={recorded[key]!r} (campaign: {value!r})"
                )
        recorded_fingerprints = (metadata.get("campaign") or {}).get("instance_fingerprints", {})
        if row.instance_id in recorded_fingerprints and recorded_fingerprints[
            row.instance_id
        ] != fingerprints.get(row.instance_id):
            stale_fingerprints.setdefault(row.instance_id, set()).add(row.source_run)

    runs_by_difference: dict[str, list[str]] = {}
    for run, differences in sorted(stale_settings.items()):
        runs_by_difference.setdefault("; ".join(sorted(differences)), []).append(run)
    for difference, runs in runs_by_difference.items():
        problems.append(
            f"{len(runs)} run(s) ran with different settings, {difference}: {', '.join(runs)}. "
            f"Exclude them (`pqcbench campaign exclude {name} --run <run> --reason ...`), "
            "or revert campaign.yaml and start a new campaign for the new settings."
        )
    problems += _harness_problems(name, valid_runs, run_metadata)
    for instance, runs in sorted(stale_fingerprints.items()):
        problems.append(
            f"{instance} was re-measured or re-split since {', '.join(sorted(runs))}. Exclude "
            f"those results (`pqcbench campaign exclude {name} --instance {instance} "
            "--reason ...`) and run again."
        )

    for status in cell_statuses(campaign, rows, exclusions):
        if status.valid > campaign.trials:
            problems.append(
                f"{'/'.join(status.cell)} has {status.valid} valid results but trials is "
                f"{campaign.trials}. Exclude the extra ones or raise trials."
            )
    return problems


def _harness_problems(
    name: str, valid_runs: Iterable[str], run_metadata: dict[str, dict[str, Any]]
) -> list[str]:
    """The problems with the harness revisions (`harness_revision`) the runs holding valid
    results recorded: more than one commit, or uncommitted changes. Runs recorded before the
    revision was recorded aren't checked."""
    runs_by_commit: dict[str, set[str]] = {}
    dirty_runs: set[str] = set()
    for run in valid_runs:
        harness = (run_metadata.get(run, {}).get("campaign") or {}).get("harness") or {}
        if harness.get("commit"):
            runs_by_commit.setdefault(harness["commit"], set()).add(run)
        if harness.get("dirty"):
            dirty_runs.add(run)
    problems: list[str] = []
    if len(runs_by_commit) > 1:
        listing = "; ".join(
            f"{commit[:12]}: {', '.join(sorted(runs))}"
            for commit, runs in sorted(runs_by_commit.items())
        )
        problems.append(
            f"results come from {len(runs_by_commit)} harness commits ({listing}). Exclude the "
            f"runs from all but one (`pqcbench campaign exclude {name} --run <run> --reason "
            "...`) and run again, or start a new campaign."
        )
    if dirty_runs:
        problems.append(
            f"{len(dirty_runs)} run(s) ran with uncommitted changes to "
            f"{', '.join(HARNESS_PATHS)}, so the harness they ran can't be identified: "
            f"{', '.join(sorted(dirty_runs))}. Exclude them and run again from a commit."
        )
    return problems


def instance_fingerprints(instances: Iterable[Instance]) -> dict[str, str | None]:
    """`{instance id: discovery_fingerprint}`, as recorded in each campaign run file."""
    return {instance.id: instance.discovery_fingerprint for instance in instances}


# What a result can depend on beyond the instance fingerprints: the harness code (scoring,
# prompts, agents), the instances and environments, and the model roster/overrides.
HARNESS_PATHS = ("src", "bench", "models.yaml", "model_config.override.yaml", "pyproject.toml")


def harness_revision(path: Path) -> dict[str, Any]:
    """`{"commit": HEAD of the git repository containing path, "dirty": whether any of
    HARNESS_PATHS has uncommitted changes}`, both None when git can't tell (no git, not a
    repository). Recorded in every campaign run, since a fingerprint covers one instance's
    inputs but not the scorer, the prompt or the agent that produced the result."""

    def git(*args: str, cwd: Path) -> str:
        return subprocess.run(
            ["git", "-C", str(cwd), *args], capture_output=True, text=True, check=True
        ).stdout.strip()

    try:
        top = Path(git("rev-parse", "--show-toplevel", cwd=path))
        commit = git("rev-parse", "HEAD", cwd=top)
        status = git("status", "--porcelain", "--", *HARNESS_PATHS, cwd=top)
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}
    return {"commit": commit, "dirty": bool(status)}


def campaign_run_metadata(
    name: str,
    campaign: Campaign,
    fingerprints: dict[str, str | None],
    harness: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """The `"campaign"` block stamped into each run file's metadata, next to
    `report.build_run_metadata`'s keys: which campaign and trial target the run was for,
    the instance fingerprints it ran against, and the harness revision it ran from
    (`harness_revision`; both checked by `campaign_problems`)."""
    metadata: dict[str, Any] = {
        "name": name,
        "trials": campaign.trials,
        "instance_fingerprints": fingerprints,
    }
    if harness is not None:
        metadata["harness"] = harness
    return metadata


class Batch(NamedTuple):
    """One `inspect_eval` call: every agent in `agents` x every model in `models`, on the
    same instances."""

    instances: tuple[str, ...]
    agents: tuple[str, ...]
    models: tuple[str, ...]


def round_batches(cells_to_run: Iterable[Cell]) -> list[Batch]:
    """Group one round's cells (one trial each) into as few `inspect_eval` calls as
    possible. `inspect_eval` runs the full task x model grid, so cells can share a call only
    when they share the same instance set. In the usual case (a fresh campaign, or trials
    raised for everyone) that's a single call."""
    instances_by_pair: dict[tuple[str, str], set[str]] = {}
    for cell in cells_to_run:
        instances_by_pair.setdefault((cell.agent, cell.model), set()).add(cell.instance)

    models_by_key: dict[tuple[tuple[str, ...], str], list[str]] = {}
    for (agent, model), instances in sorted(instances_by_pair.items()):
        models_by_key.setdefault((tuple(sorted(instances)), agent), []).append(model)

    agents_by_key: dict[tuple[tuple[str, ...], tuple[str, ...]], list[str]] = {}
    for (instances, agent), models in models_by_key.items():
        agents_by_key.setdefault((instances, tuple(models)), []).append(agent)

    return [
        Batch(instances, tuple(agents), models)
        for (instances, models), agents in sorted(agents_by_key.items())
    ]


class SummaryRow(BaseModel):
    """One (agent, model, track)'s results across the campaign's instances, counting only
    valid, non-excluded results. `pass_rate` is the mean over every trial, i.e. pass@1.
    `track` is `"whole"` (whole-migration instances) or `"component"` (component variants):
    the two are never pooled, since a variant is a part of its parent's migration with the
    rest given."""

    model_config = ConfigDict(frozen=True)

    agent: str
    model: str
    track: str = "whole"
    cells: int
    complete_cells: int
    results: int
    passed: int
    pass_rate: float | None
    total_cost_usd: float | None
    mean_cost_usd: float | None


def counted_rows(
    campaign: Campaign, rows: list[MergedResult], exclusions: list[Exclusion]
) -> list[MergedResult]:
    """The rows analysis counts: in the spec, valid, and not excluded."""
    spec_cells = set(cells(campaign))
    return [
        row
        for row in rows
        if row_cell(row) in spec_cells and is_valid(row) and not excluded_by(row, exclusions)
    ]


def _summary_row(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    campaign: Campaign,
    agent: str,
    model: str,
    track: str,
    track_ids: set[str],
    counted: list[MergedResult],
    statuses: list[CellStatus],
) -> SummaryRow:
    """The `SummaryRow` of one (agent, model) over the spec's instances in `track_ids`."""
    pair_rows = [
        row
        for row in counted
        if row.agent == agent and spec_model_id(row.model) == model and row.instance_id in track_ids
    ]
    pair_statuses = [
        s
        for s in statuses
        if s.cell.agent == agent and s.cell.model == model and s.cell.instance in track_ids
    ]
    costs = [row.total_cost_usd for row in pair_rows if row.total_cost_usd is not None]
    passed = sum(1 for row in pair_rows if row.score == "C")
    return SummaryRow(
        agent=agent,
        model=model,
        track=track,
        cells=len(pair_statuses),
        complete_cells=sum(1 for s in pair_statuses if s.valid >= campaign.trials),
        results=len(pair_rows),
        passed=passed,
        pass_rate=passed / len(pair_rows) if pair_rows else None,
        total_cost_usd=sum(costs) if costs else None,
        mean_cost_usd=sum(costs) / len(costs) if costs else None,
    )


def summarize_campaign(
    campaign: Campaign,
    rows: list[MergedResult],
    exclusions: list[Exclusion],
    instances: Mapping[str, Instance] | None = None,
) -> list[SummaryRow]:
    """One `SummaryRow` per (agent, model, track) in the spec. `instances` says which of the
    spec's instances are component variants; without it every instance is whole-migration,
    which is every campaign before variants existed."""
    known = instances or {}
    counted = counted_rows(campaign, rows, exclusions)
    statuses = cell_statuses(campaign, rows, exclusions)
    summary: list[SummaryRow] = []
    for track in TRACKS:
        track_ids = {i for i in campaign.instances if instance_track(known, i) == track}
        if track_ids:
            summary.extend(
                _summary_row(campaign, agent, model, track, track_ids, counted, statuses)
                for agent in campaign.agents
                for model in campaign.models
            )
    return summary


def _tallies(
    campaign: Campaign, rows: list[MergedResult], exclusions: list[Exclusion]
) -> dict[tuple[str, str, str], tuple[int, int]]:
    """`(results, passed)` per `(agent, model, instance_id)` over the counted results."""
    tallies: dict[tuple[str, str, str], tuple[int, int]] = {}
    for row in counted_rows(campaign, rows, exclusions):
        key = (row.agent or "", spec_model_id(row.model), row.instance_id)
        results, passed = tallies.get(key, (0, 0))
        tallies[key] = (results + 1, passed + (1 if row.score == "C" else 0))
    return tallies


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _excluded_dicts(
    rows: list[MergedResult], exclusions: list[Exclusion], known: Mapping[str, Instance]
) -> list[dict[str, Any]]:
    """Every excluded result as a CSV row, with the exclusion's reason."""
    # Deferred: pqcbench.report imports inspect_ai; see the module docstring.
    from pqcbench.report import merged_csv_row  # pylint: disable=import-outside-toplevel

    excluded: list[dict[str, Any]] = []
    for row in rows:
        exclusion = excluded_by(row, exclusions)
        if exclusion is not None:
            excluded.append(
                {
                    **merged_csv_row(row),
                    **track_columns(known, row.instance_id),
                    "excluded_reason": exclusion.reason,
                }
            )
    return excluded


def _write_component_views(
    directory: Path,
    campaign: Campaign,
    rows: list[MergedResult],
    exclusions: list[Exclusion],
    known: Mapping[str, Instance],
) -> dict[str, Path]:
    """Write `profile.csv`, `compositional.csv` and `by_role.csv` (see `campaign_tracks`)."""
    tallies = _tallies(campaign, rows, exclusions)
    args = (campaign.agents, campaign.models, campaign.instances, tallies, known)
    written: dict[str, Path] = {}
    for filename, view in (
        ("profile.csv", profile_rows(*args)),
        ("compositional.csv", compositional_rows(*args)),
        ("by_role.csv", role_rows(*args)),
    ):
        fields = list(type(view[0]).model_fields) if view else []
        _write_csv(directory / filename, fields, [row.model_dump(mode="json") for row in view])
        written[filename] = directory / filename
    return written


def _write_results(
    paths: Mapping[str, Path],
    counted: list[MergedResult],
    known: Mapping[str, Instance],
    fields: list[str],
) -> None:
    """Write `results.json` (diagnosis nested), `results.csv` (its lists as JSON arrays) and
    `component_failures.csv` (one row per failed test and component) for `counted`."""
    # Deferred: pqcbench.report imports inspect_ai; see the module docstring.
    from pqcbench.report import (  # pylint: disable=import-outside-toplevel
        COMPONENT_FAILURE_FIELDS,
        component_failure_rows,
        merged_csv_row,
    )

    tracks = [track_columns(known, row.instance_id) for row in counted]
    results_json = [{**row.model_dump(mode="json"), **t} for row, t in zip(counted, tracks)]
    paths["json"].write_text(json.dumps(results_json, indent=2) + "\n")
    _write_csv(
        paths["results"],
        fields,
        [{**merged_csv_row(row), **t} for row, t in zip(counted, tracks)],
    )
    _write_csv(
        paths["component_failures"], COMPONENT_FAILURE_FIELDS, component_failure_rows(counted)
    )


def write_analysis(  # pylint: disable=too-many-arguments,too-many-locals
    name: str,
    campaign: Campaign,
    rows: list[MergedResult],
    exclusions: list[Exclusion],
    instance_stats: list[dict[str, Any]],
    *,
    instances: Mapping[str, Instance] | None = None,
    root: Path | None = None,
    component_roles: Mapping[tuple[str, str], str] | None = None,
    trajectory_samples: Mapping[tuple[str, str], Any] | None = None,
) -> list[Path]:
    """Write `campaigns/<name>/analysis/`, replacing what's there:

    - `results.{json,csv}`: every counted result (`counted_rows`), one row per trial, with
      `track`, `parent_id`, `component` and `component_role` (`campaign_tracks`). The JSON
      keeps `component_diagnosis` nested; the CSV has its lists as JSON-array columns.
    - `component_failures.csv`: every failed test of every counted result with a component
      diagnosis, one row per (test, component it implicates), `kind` isolating/shared/
      uncovered/regressed (`report.component_failure_rows`).
    - `excluded.csv`: every excluded result, with the exclusion's reason.
    - `summary.csv`: `summarize_campaign`, one row per (agent, model, track).
    - `instances.csv`: `instance_stats` (gold patch size and test counts), joinable on
      `instance_id`.
    - when some result has a component diagnosis: `component_summary.csv` and
      `component_by_role.csv` (`campaign_components`), with
      `component_roles` (`(parent id, component)` -> role) naming each component's role.
    - given `trajectory_samples` (`campaign_trajectories.campaign_samples`, the transcripts):
      `trajectories.csv`, `trajectory_steps.csv`, `trajectory_summary.csv` and
      `agent_attempts.csv` (each build/test attempt the agent ran in its own sandbox).
    - with more than one model: `paired.csv` (each task's outcome under every model, with
      its repository) and `paired_summary.csv` (per pair of models: tasks both, only one or
      neither resolved, and the distinct repositories behind them; `campaign_paired`).
    - only when the campaign has component variants (`instances` says which): `profile.csv`
      (each parent's result beside its components'), `compositional.csv` (all components
      passed vs the whole) and `by_role.csv` (components pooled by shared role).

    Fixed names rather than timestamped ones: the files are fully determined by `runs/`
    and `exclusions.yaml`, so a re-run should overwrite them, and git keeps the history."""
    # Deferred: pqcbench.report imports inspect_ai; see the module docstring.
    from pqcbench.report import merged_csv_fields  # pylint: disable=import-outside-toplevel

    known = instances or {}
    directory = campaign_dir(name, root) / ANALYSIS_DIRNAME
    directory.mkdir(parents=True, exist_ok=True)
    result_fields = [*merged_csv_fields(), *TRACK_COLUMNS]
    summary = [
        row.model_dump(mode="json") for row in summarize_campaign(campaign, rows, exclusions, known)
    ]

    paths = {
        "json": directory / "results.json",
        "results": directory / "results.csv",
        "excluded": directory / "excluded.csv",
        "summary": directory / "summary.csv",
        "instances": directory / "instances.csv",
        "component_failures": directory / "component_failures.csv",
    }
    _write_results(paths, counted_rows(campaign, rows, exclusions), known, result_fields)
    _write_csv(
        paths["excluded"],
        [*result_fields, "excluded_reason"],
        _excluded_dicts(rows, exclusions, known),
    )
    _write_csv(paths["summary"], list(SummaryRow.model_fields), summary)
    _write_csv(
        paths["instances"], list(instance_stats[0]) if instance_stats else [], instance_stats
    )
    if has_components(known, campaign.instances):
        paths.update(_write_component_views(directory, campaign, rows, exclusions, known))
    counted = counted_rows(campaign, rows, exclusions)
    paths.update(_write_component_summaries(directory, counted, component_roles or {}))
    if trajectory_samples is not None:
        paths.update(_write_trajectory_views(directory, counted, trajectory_samples))
    if len(campaign.models) > 1:
        paths.update(_write_paired_views(directory, campaign, counted, known))
    return list(paths.values())


def _write_component_summaries(
    directory: Path, counted: list[MergedResult], roles: Mapping[tuple[str, str], str]
) -> dict[str, Path]:
    """`component_summary.csv` and `component_by_role.csv` (`campaign_components`)."""
    # pylint: disable-next=import-outside-toplevel
    from pqcbench import campaign_components as views

    summary = views.component_summary(counted, roles)
    if not summary:
        return {}  # no result has a component diagnosis
    paths = {
        "component_summary": directory / "component_summary.csv",
        "component_by_role": directory / "component_by_role.csv",
    }
    _write_csv(paths["component_summary"], views.COMPONENT_SUMMARY_FIELDS, summary)
    _write_csv(paths["component_by_role"], views.BY_ROLE_FIELDS, views.component_by_role(summary))
    return paths


def _write_trajectory_views(
    directory: Path, counted: list[MergedResult], samples: Mapping[tuple[str, str], Any]
) -> dict[str, Path]:
    """`trajectories.csv`, `trajectory_steps.csv`, `trajectory_summary.csv`,
    `agent_attempts.csv` (`campaign_trajectories`). Raises if a counted result has no transcript: a view that
    silently left results out would read as complete."""
    # pylint: disable-next=import-outside-toplevel
    from pqcbench import campaign_trajectories as views

    trajectories, steps, missing = views.trajectory_views(counted, samples)
    if missing:
        raise ValueError(f"no transcript for {len(missing)} result(s): {', '.join(missing[:5])}")
    paths = {
        "trajectories": directory / "trajectories.csv",
        "trajectory_steps": directory / "trajectory_steps.csv",
        "trajectory_summary": directory / "trajectory_summary.csv",
        "agent_attempts": directory / "agent_attempts.csv",
    }
    _write_csv(paths["trajectories"], views.TRAJECTORY_FIELDS, trajectories)
    _write_csv(paths["trajectory_steps"], views.STEP_FIELDS, steps)
    _write_csv(
        paths["trajectory_summary"], views.SUMMARY_FIELDS, views.trajectory_summary(trajectories)
    )
    _write_csv(paths["agent_attempts"], views.ATTEMPT_FIELDS, views.attempt_views(counted, samples))
    return paths


def _write_paired_views(
    directory: Path,
    campaign: Campaign,
    counted: list[MergedResult],
    known: Mapping[str, Instance],
) -> dict[str, Path]:
    """`paired.csv` and `paired_summary.csv` (`campaign_paired`)."""
    # pylint: disable-next=import-outside-toplevel
    from pqcbench.campaign_paired import PAIRED_SUMMARY_FIELDS, paired_rows, paired_summary

    paths = {"paired": directory / "paired.csv", "paired_summary": directory / "paired_summary.csv"}
    fields, paired = paired_rows(counted, list(campaign.models), known)
    _write_csv(paths["paired"], fields, paired)
    _write_csv(
        paths["paired_summary"],
        PAIRED_SUMMARY_FIELDS,
        paired_summary(counted, list(campaign.models), known),
    )
    return paths
