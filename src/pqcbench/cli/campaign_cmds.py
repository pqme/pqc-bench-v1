"""The `campaign` command group: init/run/status/exclude/analyze/import/list. See
`pqcbench.campaign`'s module docstring for what a campaign is and how reruns work.
Registered on the shared `app` (see `pqcbench.cli`) purely as an import-time side effect."""

from __future__ import annotations

import filecmp
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import typer
from pydantic import ValidationError
from rich.markup import escape
from rich.table import Table

from pqcbench.authoring.validate import load_all_instances
from pqcbench.campaign import (
    HARNESS_PATHS,
    PINNED_SETTINGS,
    Campaign,
    CampaignSettings,
    Exclusion,
    campaign_problems,
    campaign_results_dir,
    campaign_run_metadata,
    cell_statuses,
    cells,
    excluded_by,
    harness_revision,
    instance_fingerprints,
    list_campaigns,
    load_campaign,
    load_exclusions,
    load_results,
    load_run_metadata,
    missing_trials,
    round_batches,
    row_cell,
    run_name,
    runs_dir,
    spec_model_id,
    summarize_campaign,
    write_analysis,
    add_exclusion,
    write_new_campaign,
)
from pqcbench.campaign_tracks import instance_track
from pqcbench.cli._app import app, console
from pqcbench.cli.completion import (
    _complete_agent,
    _complete_campaign,
    _complete_campaign_agent,
    _complete_campaign_instance,
    _complete_campaign_model,
    _complete_campaign_run,
    _complete_model,
    _complete_path,
)
from pqcbench.config import EvalSettings
from pqcbench.eval.agent_ids import EVAL_AGENT_IDS
from pqcbench.model_ids import EVAL_MODEL_IDS

if TYPE_CHECKING:
    from pqcbench.campaign import Cell, CellStatus
    from pqcbench.eval.agents import AgentConfig
    from pqcbench.model_config import ModelCapabilities
    from pqcbench.models import ModelConfig
    from pqcbench.report import MergedResult
    from pqcbench.schema import Instance

campaign_app = typer.Typer(
    help="Named, frozen evaluation specs whose runs accumulate in campaigns/<name>/.",
    no_args_is_help=True,
)
app.add_typer(campaign_app, name="campaign")

_NAME_ARGUMENT = typer.Argument(..., help="Campaign name.", autocompletion=_complete_campaign)
_BENCH_ROOT_OPTION = typer.Option(None, help="Path to the bench/ directory (defaults to ./bench).")


def _fail(message: str) -> typer.Exit:
    console.print(f"[red]{escape(message)}[/red]")
    return typer.Exit(code=1)


def _load(name: str) -> Campaign:
    try:
        return load_campaign(name)
    except (ValueError, ValidationError) as exc:
        raise _fail(str(exc)) from exc


def _campaign_instances(campaign: Campaign, bench_root: Path) -> dict[str, Instance]:
    """The campaign's instances, loaded. Fails if any isn't a valid instance: a campaign
    that quietly ran fewer instances than it lists would misreport its own coverage."""
    valid = {
        instance.id: instance for instance in load_all_instances(bench_root, include_variants=True)
    }
    invalid = [instance_id for instance_id in campaign.instances if instance_id not in valid]
    if invalid:
        raise _fail(
            f"not valid instances under {bench_root}/instances: {', '.join(invalid)} "
            "(see `pqcbench validate`)"
        )
    return {instance_id: valid[instance_id] for instance_id in campaign.instances}


class _State:  # pylint: disable=too-few-public-methods
    """A campaign's results as of now, re-read after every round."""

    def __init__(self, name: str, campaign: Campaign, instances: dict[str, Instance]) -> None:
        self.rows: list[MergedResult] = load_results(name)
        self.exclusions = load_exclusions(name)
        self.statuses: list[CellStatus] = cell_statuses(campaign, self.rows, self.exclusions)
        self.problems = campaign_problems(
            name,
            campaign,
            self.rows,
            self.exclusions,
            load_run_metadata(name),
            instance_fingerprints(instances.values()),
            agent_ids=EVAL_AGENT_IDS,
            model_ids=EVAL_MODEL_IDS,
        )


def _print_problems(problems: list[str]) -> None:
    console.print("[red]The campaign's results don't match its spec:[/red]")
    for problem in problems:
        console.print(f"  [red]-[/red] {problem}")


@campaign_app.command("init")
def init(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    name: str = typer.Argument(..., help="Name of the new campaign (its directory name)."),
    instance: list[str] = typer.Option(
        None,
        "--instance",
        "-i",
        help="Instance id. Repeatable.",
        autocompletion=_complete_path,
    ),
    all_instances: bool = typer.Option(
        False,
        "--all-instances",
        "--all",
        help="Every valid instance under bench_root/instances/, written out as an explicit "
        "list (instances added to the bench later don't join the campaign by themselves).",
    ),
    agent: list[str] = typer.Option(
        None,
        "--agent",
        "-a",
        help="Agent id. Repeatable; defaults to the default agent only, as `run` does.",
        autocompletion=_complete_agent,
    ),
    model: list[str] = typer.Option(
        None,
        "--model",
        "-m",
        help="Model id. Repeatable; defaults to every model in models.yaml, as `run` does.",
        autocompletion=_complete_model,
    ),
    trials: int = typer.Option(1, min=1, help="Valid results wanted per cell."),
    description: str = typer.Option("", help="What this campaign is for."),
    bench_root: Path = _BENCH_ROOT_OPTION,
) -> None:
    """Create campaigns/<name>/campaign.yaml. The result-affecting settings (budgets,
    temperature, per-turn token cap, tool output cap, bash timeout, compaction) are copied
    from the current environment (.env) and pinned there; review the file before running."""
    # pylint: disable-next=import-outside-toplevel
    from pqcbench.eval.agents import DEFAULT_AGENT
    from pqcbench.eval.run import check_budget_configured  # pylint: disable=C0415

    if bool(instance) == all_instances:
        raise _fail("Give either --instance (repeatable) or --all-instances.")
    settings = EvalSettings()
    root = bench_root or settings.bench_root
    # `--all-instances` is the whole-migration track; a component variant joins a campaign
    # only when named, and is best kept in a campaign of its own (its budget differs).
    whole_migration_ids = [loaded.id for loaded in load_all_instances(root)]
    valid_ids = [loaded.id for loaded in load_all_instances(root, include_variants=True)]
    if all_instances:
        instance = whole_migration_ids
    else:
        unknown = [instance_id for instance_id in instance if instance_id not in valid_ids]
        if unknown:
            raise _fail(f"not valid instances under {root}/instances: {', '.join(unknown)}")
    try:
        check_budget_configured(settings)
        campaign = Campaign(
            description=description,
            instances=instance,
            agents=agent or [DEFAULT_AGENT.id],
            models=model or list(EVAL_MODEL_IDS),
            trials=trials,
            settings=CampaignSettings(**settings.model_dump(include=set(PINNED_SETTINGS))),
        )
        problems = campaign_problems(
            name, campaign, [], [], {}, {}, agent_ids=EVAL_AGENT_IDS, model_ids=EVAL_MODEL_IDS
        )
        if problems:
            raise ValueError("; ".join(problems))
        path = write_new_campaign(name, campaign)
    except (ValueError, ValidationError) as exc:
        raise _fail(str(exc)) from exc
    console.print(
        f"Wrote {path}: {len(campaign.instances)} instance(s) x {len(campaign.agents)} "
        f"agent(s) x {len(campaign.models)} model(s), {trials} trial(s) each."
    )


def _print_plan(needed: dict[Cell, int]) -> None:
    table = Table(title=f"{len(needed)} cell(s) short of their trials")
    for column in ("Instance", "Agent", "Model", "Trials needed"):
        table.add_column(column, justify="right" if column == "Trials needed" else "left")
    for cell, count in sorted(needed.items()):
        table.add_row(cell.instance, cell.agent, cell.model, str(count))
    console.print(table)


@dataclass(frozen=True)
class _Rounds:  # pylint: disable=too-many-instance-attributes
    """What every round of one `campaign run` invocation shares."""

    name: str
    campaign: Campaign
    settings: EvalSettings
    bench_root: Path
    agents: dict[str, AgentConfig]
    models: dict[str, ModelConfig]
    capabilities: dict[str, ModelCapabilities]
    fingerprints: dict[str, str | None]

    def run(self, needed: dict[Cell, int], label: str) -> None:  # pylint: disable=too-many-locals
        """One trial of every cell in `needed`, written to one new run file."""
        # pylint: disable=import-outside-toplevel
        from pqcbench.cli.eval_cmds import print_run_summary
        from pqcbench.eval.run import run_batch
        from pqcbench.report import build_run_metadata, run_id, summarize, write_results

        # pylint: enable=import-outside-toplevel

        timestamp = run_id()
        batches = round_batches(needed)
        metadata = build_run_metadata(
            self.settings,
            sorted({agent for batch in batches for agent in batch.agents}),
            sorted({model for batch in batches for model in batch.models}),
            None,
        )
        metadata["campaign"] = campaign_run_metadata(
            self.name, self.campaign, self.fingerprints, harness_revision(self.bench_root)
        )
        output_root = campaign_results_dir(self.settings.results_dir, self.name)
        console.print(
            f"[bold]{label}[/bold] (run-{timestamp}): {len(needed)} cell(s) in "
            f"{len(batches)} batch(es)"
        )
        logs = []
        for batch in batches:
            logs += run_batch(
                [self.agents[agent_id] for agent_id in batch.agents],
                [self.models[model_id] for model_id in batch.models],
                settings=self.settings,
                capabilities=self.capabilities,
                bench_root=self.bench_root,
                patches_dir=output_root / "patches" / f"run-{timestamp}",
                log_dir=output_root / "inspect-logs",
                paths=list(batch.instances),
                campaign=self.name,
            )
            # Rewritten after every batch, so a crash in a later one keeps the earlier.
            raw_path = write_results(logs, runs_dir(self.name), timestamp, metadata)
            console.print(f"Run results: {raw_path}")
        print_run_summary(summarize(logs))


@campaign_app.command("run")
def run(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    name: str = _NAME_ARGUMENT,
    instance: list[str] = typer.Option(
        None,
        "--instance",
        "-i",
        help="Only fill cells of these instances. Repeatable.",
        autocompletion=_complete_campaign_instance,
    ),
    dry_run: bool = typer.Option(
        False, "--dry-run", help="Show which cells would run, without running them."
    ),
    refresh_pricing: bool = typer.Option(
        False, "--refresh-pricing", help="Re-fetch model pricing/capabilities (see `run`)."
    ),
    bench_root: Path = _BENCH_ROOT_OPTION,
    results_dir: Path = typer.Option(
        None,
        help="Base results directory; Inspect logs and patches go under "
        "<results-dir>/campaigns/<name>/ (defaults to PQCBENCH_RESULTS_DIR, then ./results).",
    ),
) -> None:
    """Run every cell that has fewer valid results than the campaign's trials, one trial
    per cell per round, until all are filled. Each round writes its own
    campaigns/<name>/runs/run-<id>.json. Errored samples don't count, so running again
    retries them; a sample stopped by a budget limit counts as a result."""
    # Deferred: importing inspect_ai/docker costs real startup time.
    # pylint: disable=import-outside-toplevel
    from inspect_ai.util import cost_limit, token_limit

    from pqcbench.eval.agents import resolve_agents
    from pqcbench.eval.run import check_budget_configured, prepare_models
    from pqcbench.models import resolve_models

    # pylint: enable=import-outside-toplevel

    campaign = _load(name)
    base_settings = EvalSettings()
    if results_dir is not None:
        base_settings = base_settings.model_copy(update={"results_dir": results_dir})
    settings = campaign.eval_settings(base_settings)
    root = bench_root or settings.bench_root
    instances = _campaign_instances(campaign, root)
    unknown = [instance_id for instance_id in instance or [] if instance_id not in instances]
    if unknown:
        raise _fail(f"not in campaign {name}: {', '.join(unknown)}")
    wanted = set(instance or campaign.instances)

    def short_cells() -> dict[Cell, int]:
        state = _State(name, campaign, instances)
        if state.problems:
            _print_problems(state.problems)
            raise typer.Exit(code=1)
        needed = missing_trials(campaign, state.statuses)
        return {cell: count for cell, count in needed.items() if cell.instance in wanted}

    needed = short_cells()
    if not needed:
        console.print(f"Nothing to run: every cell has {campaign.trials} valid trial(s).")
        return
    _print_plan(needed)
    if dry_run:
        return
    if harness_revision(root)["dirty"]:
        raise _fail(
            f"uncommitted changes to {', '.join(HARNESS_PATHS)}: commit them first, so every "
            "run records the harness commit it ran (see `campaign.harness_revision`)"
        )

    try:
        models = resolve_models(campaign.models)
        check_budget_configured(settings)
        rounds = _Rounds(
            name=name,
            campaign=campaign,
            settings=settings,
            bench_root=root,
            agents={cfg.id: cfg for cfg in resolve_agents(campaign.agents)},
            models={m.id: m for m in models},
            capabilities=prepare_models(models, settings, refresh_pricing),
            fingerprints=instance_fingerprints(instances.values()),
        )
    except ValueError as exc:
        raise _fail(str(exc)) from exc

    total = max(needed.values())
    # Whole-run budgets span every round of this invocation (see `run`).
    with token_limit(settings.max_run_tokens), cost_limit(settings.max_run_cost_usd):
        for round_number in range(1, total + 1):
            if round_number > 1:
                needed = short_cells()
                if not needed:
                    break
            rounds.run(needed, f"Round {round_number}/{total}")

    remaining = short_cells()
    if remaining:
        console.print(
            f"[yellow]{len(remaining)} cell(s) still short (errored samples). Rescore them "
            f"(`pqcbench rescore <log>`) if only scoring failed, or run again.[/yellow]"
        )
        raise typer.Exit(code=1)
    console.print(f"[green]Campaign {name} complete.[/green]")


def _money(value: float | None) -> str:
    return "-" if value is None else f"${value:.2f}"


@campaign_app.command("status")
def status(  # pylint: disable=too-many-locals
    name: str = _NAME_ARGUMENT,
    show_missing: bool = typer.Option(
        False, "--missing", help="List every cell still short of its trials."
    ),
    bench_root: Path = _BENCH_ROOT_OPTION,
) -> None:
    """How far the campaign is: per (agent, model), complete cells, valid/errored/excluded
    results, pass rate and cost so far."""
    campaign = _load(name)
    root = bench_root or EvalSettings().bench_root
    instances = _campaign_instances(campaign, root)
    state = _State(name, campaign, instances)

    total_cells = len(cells(campaign))
    needed = missing_trials(campaign, state.statuses)
    console.print(
        f"[bold]{name}[/bold]" + (f": {campaign.description}" if campaign.description else "")
    )
    console.print(
        f"{len(campaign.instances)} instance(s) x {len(campaign.agents)} agent(s) x "
        f"{len(campaign.models)} model(s) = {total_cells} cell(s), {campaign.trials} "
        f"trial(s) each; {total_cells - len(needed)} complete."
    )
    summary = summarize_campaign(campaign, state.rows, state.exclusions, instances)
    show_track = len({row.track for row in summary}) > 1
    table = Table()
    for column in (
        "Agent",
        "Model",
        *(["Track"] if show_track else []),
        "Cells done",
        "Results",
        "Errored",
        "Excluded",
        "Pass",
        "Cost",
    ):
        table.add_column(column, justify="left" if column in ("Agent", "Model") else "right")
    for row in summary:
        pair = [
            s
            for s in state.statuses
            if (s.cell.agent, s.cell.model) == (row.agent, row.model)
            and instance_track(instances, s.cell.instance) == row.track
        ]
        table.add_row(
            row.agent,
            row.model,
            *([row.track] if show_track else []),
            f"{row.complete_cells}/{row.cells}",
            f"{row.results}/{row.cells * campaign.trials}",
            str(sum(s.errored for s in pair)),
            str(sum(s.excluded for s in pair)),
            "-" if row.pass_rate is None else f"{row.passed} ({row.pass_rate:.0%})",
            _money(row.total_cost_usd),
        )
    console.print(table)

    spec_cells = set(cells(campaign))
    outside = sum(1 for row in state.rows if row_cell(row) not in spec_cells)
    if outside:
        console.print(f"{outside} result(s) belong to cells no longer in campaign.yaml (ignored).")
    if needed and show_missing:
        _print_plan(needed)
    elif needed:
        console.print(f"{len(needed)} cell(s) short; --missing lists them.")
    if state.problems:
        _print_problems(state.problems)
        raise typer.Exit(code=1)


@campaign_app.command("exclude")
def exclude(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    name: str = _NAME_ARGUMENT,
    reason: str = typer.Option(..., "--reason", "-r", help="Why, for the write-up."),
    run_id_: str = typer.Option(
        None,
        "--run",
        help="run-<id> whose results to exclude (the id alone works too).",
        autocompletion=_complete_campaign_run,
    ),
    instance: str = typer.Option(
        None, "--instance", "-i", autocompletion=_complete_campaign_instance
    ),
    agent: str = typer.Option(None, "--agent", "-a", autocompletion=_complete_campaign_agent),
    model: str = typer.Option(None, "--model", "-m", autocompletion=_complete_campaign_model),
) -> None:
    """Exclude results from the campaign, recording why in campaigns/<name>/exclusions.yaml.
    Every result matching all the given filters is excluded (e.g. --run alone drops a whole
    run, --run with --instance one cell of it, --instance alone every result for that
    instance). Nothing is deleted. `campaign run` then fills the cells again."""
    _load(name)
    try:
        exclusion = Exclusion(
            run=run_name(run_id_) if run_id_ else None,
            instance=instance,
            agent=agent,
            model=model,
            reason=reason,
        )
    except ValidationError as exc:
        raise _fail(str(exc)) from exc
    existing = load_exclusions(name)
    matched = [
        row
        for row in load_results(name)
        if exclusion.matches(row) and excluded_by(row, existing) is None
    ]
    if not matched:
        raise _fail("No results match (or they're all excluded already); nothing written.")
    path = add_exclusion(name, exclusion)
    console.print(f"Excluded {len(matched)} result(s) in {path}:")
    for row in matched:
        console.print(
            f"  {row.source_run} {row.instance_id} {row.agent} {spec_model_id(row.model)}"
        )


@campaign_app.command("analyze")
def analyze(  # pylint: disable=too-many-locals
    name: str = _NAME_ARGUMENT, bench_root: Path = _BENCH_ROOT_OPTION
) -> None:
    """Write campaigns/<name>/analysis/: results.{json,csv} (one row per counted trial),
    excluded.csv, summary.csv (per agent, model and track) and instances.csv (gold patch size
    and test counts, joinable on instance_id); with component variants in the campaign also
    profile.csv, compositional.csv and by_role.csv. Refuses while the results don't match the
    spec."""
    # pylint: disable=import-outside-toplevel
    from pqcbench.authoring.patch_stats import instance_stats_row
    from pqcbench.campaign_trajectories import campaign_samples

    # pylint: enable=import-outside-toplevel

    campaign = _load(name)
    root = bench_root or EvalSettings().bench_root
    instances = _campaign_instances(campaign, root)
    state = _State(name, campaign, instances)
    if state.problems:
        _print_problems(state.problems)
        raise typer.Exit(code=1)

    stats = [instance_stats_row(root / "instances" / instance_id) for instance_id in instances]
    roles = {
        (variant.parent_id, variant.component): variant.component_role.value
        for variant in load_all_instances(root, include_variants=True)
        if variant.parent_id in instances and variant.component and variant.component_role
    }
    logs_dir = campaign_results_dir(EvalSettings().results_dir, name) / "inspect-logs"
    samples = campaign_samples(logs_dir, load_run_metadata(name)) if logs_dir.is_dir() else None
    if samples is None:
        console.print(f"[yellow]no logs in {logs_dir}: trajectory views not written[/yellow]")
    try:
        paths = write_analysis(
            name,
            campaign,
            state.rows,
            state.exclusions,
            stats,
            instances=instances,
            component_roles=roles,
            trajectory_samples=samples,
        )
    except ValueError as exc:
        raise _fail(str(exc)) from exc
    summary = summarize_campaign(campaign, state.rows, state.exclusions, instances)
    show_track = len({row.track for row in summary}) > 1
    for row in summary:
        rate = "-" if row.pass_rate is None else f"{row.pass_rate:.1%}"
        track = f" [{row.track}]" if show_track else ""
        console.print(
            f"[bold]{row.agent} {row.model}{track}[/bold]: {rate} of {row.results} result(s), "
            f"{_money(row.total_cost_usd)}"
        )
    needed = missing_trials(campaign, state.statuses)
    if needed:
        console.print(f"[yellow]Incomplete: {len(needed)} cell(s) still short.[/yellow]")
    for path in paths:
        console.print(f"Wrote {path}")


@campaign_app.command("import")
def import_runs(  # pylint: disable=too-many-locals
    name: str = _NAME_ARGUMENT,
    run_file: list[Path] = typer.Argument(
        ..., help="run-*.json files written by `pqcbench run`.", exists=True, dir_okay=False
    ),
) -> None:
    """Copy run-*.json files from ad-hoc `pqcbench run`s into the campaign. Every sample has
    to belong to one of the campaign's cells, and the run's recorded settings have to match
    the pinned ones. These runs recorded no instance fingerprints, so a later re-measured
    instance can't be detected for them."""
    campaign = _load(name)
    pinned = campaign.settings.model_dump()
    spec_cells = set(cells(campaign))
    destination_dir = runs_dir(name)
    for path in run_file:
        data = json.loads(path.read_text())
        entries = data if isinstance(data, list) else data.get("models", [])
        recorded = {} if isinstance(data, list) else (data.get("metadata") or {}).get("settings")
        differences = [
            f"{key}={recorded[key]!r} (campaign: {value!r})"
            for key, value in pinned.items()
            if recorded and key in recorded and recorded[key] != value
        ]
        if differences:
            raise _fail(f"{path.name} ran with different settings: {'; '.join(differences)}")
        outside = sorted(
            {
                f"{sample['instance_id']}/{entry.get('agent')}/{spec_model_id(entry['model'])}"
                for entry in entries
                for sample in entry.get("samples", [])
            }
            - {"/".join(cell) for cell in spec_cells}
        )
        if outside:
            raise _fail(f"{path.name} has results outside the campaign: {', '.join(outside)}")
        destination = destination_dir / path.name
        if destination.exists():
            if not filecmp.cmp(path, destination, shallow=False):
                raise _fail(f"{destination} already exists with different contents")
            console.print(f"[yellow]already imported[/yellow] {path.name}")
            continue
        shutil.copy2(path, destination)
        console.print(f"Imported {path.name}")


@campaign_app.command("list")
def list_cmd() -> None:
    """Every campaign under campaigns/, with its size and description."""
    table = Table()
    for column in ("Campaign", "Cells", "Trials", "Runs", "Description"):
        table.add_column(column)
    for name in list_campaigns():
        try:
            campaign = load_campaign(name)
        except (ValueError, ValidationError):
            table.add_row(name, "-", "-", "-", "[red]invalid campaign.yaml[/red]")
            continue
        table.add_row(
            name,
            str(len(cells(campaign))),
            str(campaign.trials),
            str(len(list(runs_dir(name).glob("run-*.json")))),
            campaign.description,
        )
    console.print(table)


@campaign_app.command("carry-over")
def carry_over_cmd(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals,too-many-statements,too-many-branches
    name: str = _NAME_ARGUMENT,
    source: str = typer.Option(..., "--from", help="Campaign the run belongs to."),
    source_run: str = typer.Option(..., "--run", help="The source run (run-<id> or <id>)."),
    log_file: Path = typer.Option(
        ..., "--log", exists=True, dir_okay=False, help="The run's Inspect .eval log."
    ),
    reason: str = typer.Option(..., "--reason", help="Why the run is carried over."),
    accept_change: list[str] = typer.Option(
        None,
        "--accept-change",
        help="An agent-facing file that changed since the run, reviewed as not affecting "
        "the agent (recorded with --reason). Repeatable.",
    ),
    skip_instance: list[str] = typer.Option(
        None,
        "--skip-instance",
        help="Leave this instance's samples out of the carried run (e.g. re-measured since "
        "the run, to be run again here). Repeatable.",
    ),
    jobs: int = typer.Option(4, "--jobs", "-j", help="Samples scored at once."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Only run the checks."),
    bench_root: Path = typer.Option(None, help="Path to the bench/ directory."),
    results_dir: Path = typer.Option(None, help="Base results directory."),
) -> None:
    """Rescore another campaign's agent run with the current scorer and add it to this
    campaign as a new run, when only grading has changed since (`pqcbench.carry_over`: the
    agent side of the harness, the model's configuration, the instances and the pinned
    settings must match; a budget this campaign raises must not have been reached).
    `--skip-instance` leaves an instance's samples out. The source run file and log are not
    changed."""
    # pylint: disable=import-outside-toplevel
    from inspect_ai.log import read_eval_log, write_eval_log

    from pqcbench.authoring.gh_cli import gh_auth_token
    from pqcbench.carry_over import (
        agent_side_changes,
        fingerprint_problems,
        model_entry_changes,
        settings_problems,
        unknown_skipped,
    )
    from pqcbench.docker.client import RealDockerClient
    from pqcbench.report import results_entry, run_id
    from pqcbench.rescore import log_run_name, rescore_log

    # pylint: enable=import-outside-toplevel
    campaign = _load(name)
    settings = EvalSettings()
    root = bench_root or settings.bench_root
    results_base = results_dir or settings.results_dir
    repo = Path(__file__).resolve().parents[3]
    run_file = runs_dir(source) / f"{run_name(source_run)}.json"
    if not run_file.is_file():
        raise _fail(f"no run file {run_file}")
    data = json.loads(run_file.read_text())
    metadata = data.get("metadata") or {}
    source_harness = (metadata.get("campaign") or {}).get("harness") or {}
    samples = [(entry, s) for entry in data.get("models", []) for s in entry.get("samples", [])]
    skipped = sorted(set(skip_instance or []))
    unknown = unknown_skipped(skipped, [s["instance_id"] for _, s in samples])
    if unknown:
        raise _fail(
            f"--skip-instance names instances the run has no sample of: {', '.join(unknown)}"
        )
    samples = [(entry, s) for entry, s in samples if s["instance_id"] not in skipped]

    problems: list[str] = []
    current = harness_revision(root)
    if current["dirty"] or not current["commit"]:
        problems.append(f"uncommitted changes to {', '.join(HARNESS_PATHS)}: commit first")
    if not source_harness.get("commit") or source_harness.get("dirty"):
        problems.append("the source run recorded no clean harness commit")
    else:
        changed = sorted(
            set(agent_side_changes(repo, source_harness["commit"])) - set(accept_change or [])
        )
        if changed:
            problems.append(
                "agent-facing files changed since the run (review with `git diff "
                f"{source_harness['commit'][:12]} HEAD -- <file>`, then --accept-change): "
                + ", ".join(changed)
            )
        models = sorted({spec_model_id(entry["model"]) for entry, _ in samples})
        for model in model_entry_changes(repo, source_harness["commit"], models):
            problems.append(f"models.yaml entry for {model} changed since the run")
    problems += settings_problems(
        campaign.settings.model_dump(),
        metadata.get("settings") or {},
        [s.get("termination_reason") for _, s in samples],
    )
    instances = _campaign_instances(campaign, root)
    fingerprints = instance_fingerprints(instances.values())
    stale = fingerprint_problems(
        (metadata.get("campaign") or {}).get("instance_fingerprints") or {},
        fingerprints,
        [s["instance_id"] for _, s in samples],
    )
    if stale:
        problems.append(f"re-measured since the run: {', '.join(stale)}")
    spec_cells = {"/".join(cell) for cell in cells(campaign)}
    outside = sorted(
        {
            f"{s['instance_id']}/{entry.get('agent')}/{spec_model_id(entry['model'])}"
            for entry, s in samples
        }
        - spec_cells
    )
    if outside:
        problems.append(f"results outside the campaign: {', '.join(outside)}")
    if problems:
        raise _fail("can't carry the run over:\n- " + "\n- ".join(problems))
    console.print(
        f"[green]checks passed[/green] for {run_file.name} ({len(samples)} samples"
        + (f", skipping {', '.join(skipped)})" if skipped else ")")
    )
    if dry_run:
        return

    log = read_eval_log(str(log_file))
    if log_run_name(log) != run_name(source_run):
        raise _fail(f"{log_file.name} belongs to {log_run_name(log)}, not {run_name(source_run)}")
    if log.samples is not None:
        log.samples = [s for s in log.samples if str(s.id) not in skipped]
    source_patches = campaign_results_dir(results_base, source) / "patches" / run_name(source_run)
    destination = campaign_results_dir(results_base, name)
    patches_root = destination / "patches"
    if source_patches.resolve() != (patches_root / run_name(source_run)).resolve():
        # A run of this same campaign already has its patches in place.
        shutil.copytree(source_patches, patches_root / run_name(source_run), dirs_exist_ok=True)
    outcomes = rescore_log(
        log,
        bench_root=root,
        patches_root=patches_root,
        client=RealDockerClient(),
        github_token=gh_auth_token(),
        rescore_all=True,
        jobs=jobs,
    )
    not_rescored = [o for o in outcomes if o.status != "rescored"]
    for outcome in outcomes:
        console.print(f"  {outcome.status} {outcome.instance_id}: {outcome.detail}")
    if not_rescored:
        raise _fail(f"{len(not_rescored)} sample(s) not rescored; nothing was written")

    logs_dir = destination / "inspect-logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    new_log = logs_dir / f"{log_file.stem}-carried{log_file.suffix}"
    write_eval_log(log, str(new_log))
    new_metadata = dict(metadata)
    new_metadata["settings"] = {
        **(metadata.get("settings") or {}),
        **campaign.settings.model_dump(),
    }
    new_metadata["campaign"] = {
        **campaign_run_metadata(name, campaign, fingerprints, current),
        "carried_over": {
            "campaign": source,
            "run": run_name(source_run),
            "harness": source_harness,
            "settings": metadata.get("settings") or {},
            "accepted_changes": sorted(accept_change or []),
            "skipped_instances": skipped,
            "reason": reason,
            "log": new_log.name,
        },
    }
    new_run = runs_dir(name) / f"run-{run_id()}.json"
    new_run.parent.mkdir(parents=True, exist_ok=True)
    new_run.write_text(
        json.dumps({"metadata": new_metadata, "models": [results_entry(log)]}, indent=2) + "\n"
    )
    console.print(f"[green]wrote[/green] {new_run} and {new_log}")
