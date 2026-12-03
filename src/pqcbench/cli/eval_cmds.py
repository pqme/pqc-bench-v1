"""The `run` command: evaluate one or more (agent, model) pairs against the benchmark.
Registered on the shared `app` (see `pqcbench.cli`) purely as an import-time side effect."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import typer
from rich.markup import escape

from pqcbench.cli._app import app, console
from pqcbench.cli.completion import _complete_agent, _complete_model, _complete_path
from pqcbench.config import EvalSettings

if TYPE_CHECKING:
    # Real import stays deferred (see the `run` body below) — importing inspect_ai/docker
    # costs real startup time, not worth paying on every invocation of authoring-only
    # commands, and pqcbench.report pulls in inspect_ai.log at module level.
    from pqcbench.report import ModelSummary


def print_run_summary(summaries: list[ModelSummary]) -> None:
    """Per-model accuracy (+ cost, when tracked) plus a whole-run cost total — printed
    from the logs directly so a `pqcbench run` invocation shows them on the console without
    re-reading the file it just wrote."""
    total_cost_usd = 0.0
    any_cost_tracked = False
    for result in summaries:
        cost_suffix = ""
        if result.total_cost_usd is not None:
            any_cost_tracked = True
            total_cost_usd += result.total_cost_usd
            cost_suffix = f" (${result.total_cost_usd:.4f})"
        console.print(f"[bold]{result.model}[/bold]: {result.accuracy:.1%}{cost_suffix}")
    if any_cost_tracked:
        console.print(f"[bold]Total cost incurred: ${total_cost_usd:.4f}[/bold]")


@app.command()
def run(  # pylint: disable=too-many-locals,too-many-arguments,too-many-positional-arguments
    model: list[str] = typer.Option(
        None,
        "--model",
        "-m",
        help="OpenRouter model id from EVAL_MODELS in models.py, e.g. anthropic/claude-sonnet-5. "
        "Repeatable; if omitted, runs every model in EVAL_MODELS.",
        autocompletion=_complete_model,
    ),
    agent: list[str] = typer.Option(
        None,
        "--agent",
        "-a",
        help="Agent id from EVAL_AGENTS in agents.py, e.g. react. Repeatable; if omitted, "
        "runs only agents.DEFAULT_AGENT — unlike --model, this deliberately does NOT "
        "default to every registered agent, so adding a new agent to the codebase never "
        "silently changes what a plain `pqcbench run` does for someone who didn't ask for "
        "a multi-agent comparison.",
        autocompletion=_complete_agent,
    ),
    path: list[str] = typer.Option(
        None,
        "--path",
        "-p",
        help="Restrict to one or more instance ids. Repeatable; if omitted, runs every "
        "fully-valid instance under bench_root/instances/.",
        autocompletion=_complete_path,
    ),
    bench_root: Path = typer.Option(
        None, help="Path to the bench/ directory (defaults to ./bench)."
    ),
    results_dir: Path = typer.Option(
        None,
        help="Where to write run summaries, raw results, Inspect logs, and saved agent "
        "patches (defaults to PQCBENCH_RESULTS_DIR, then ./results). Overrides per "
        "invocation without editing .env — handy when splitting a run across machines "
        "that each need their own results output.",
    ),
    limit: int = typer.Option(
        None, help="Cap the number of instances evaluated (useful for a cheap first trial)."
    ),
    refresh_pricing: bool = typer.Option(
        False,
        "--refresh-pricing",
        help="Re-fetch model_config.generated.yaml (pricing and capability data together, "
        "see model_config.py) from OpenRouter for the models in this run, even if it "
        "already exists. Ignored on a first run with no cache yet: that always fetches, "
        "regardless of this flag.",
    ),
) -> None:
    """Evaluate one or more (agent, model) pairs against the benchmark: each gets a Docker
    sandbox per instance (repo checked out at base_commit), works until it submits, and is
    scored by applying its `git diff` in an isolated harness container against the
    instance's fail_to_pass/pass_to_pass tests."""
    # Deferred: importing inspect_ai/docker costs real startup time, not worth paying on
    # every invocation of authoring-only commands.
    # pylint: disable=import-outside-toplevel
    from inspect_ai.util import cost_limit, token_limit

    from pqcbench.eval.agents import resolve_agents
    from pqcbench.eval.run import check_budget_configured, prepare_models, run_batch
    from pqcbench.models import resolve_models
    from pqcbench.report import build_run_metadata, run_id, summarize, write_results

    # pylint: enable=import-outside-toplevel

    settings = EvalSettings()
    if results_dir is not None:
        settings = settings.model_copy(update={"results_dir": results_dir})
    root = bench_root or settings.bench_root

    try:
        models = resolve_models(model or None)
        agents = resolve_agents(agent or None)
        check_budget_configured(settings)
        capabilities = prepare_models(models, settings, refresh_pricing)
    except ValueError as exc:
        console.print(f"[red]{escape(str(exc))}[/red]")
        raise typer.Exit(code=1) from exc

    # Shared by write_results below and pqcbench_task's patches_dir, so every artifact
    # from this one `run` invocation — raw/summary JSON+MD, and every agent's/model's
    # saved patches — groups together under a matching "run-<timestamp>" name.
    timestamp = run_id()
    metadata = build_run_metadata(
        settings, [cfg.id for cfg in agents], [m.id for m in models], limit
    )
    patches_dir = settings.results_dir / "patches" / f"run-{timestamp}"

    console.print(
        f"Evaluating {len(agents)} agent(s) x {len(models)} model(s) against {root}/instances..."
    )
    # Whole-run budgets (max_run_tokens/max_run_cost_usd), applying to every agent
    # uniformly: opening these context managers here means every sample this
    # inspect_eval() call runs (regardless of which agent) shares one running total,
    # checked via the same inspect_ai.util.check_cost_limit/check_token_limit machinery
    # every Task-level per-instance limit already uses (see EvalSettings.max_run_tokens'
    # description). A `None` limit is a documented no-op (see token_limit/cost_limit's own
    # docstrings), so this is safe to open unconditionally.
    with token_limit(settings.max_run_tokens), cost_limit(settings.max_run_cost_usd):
        logs = run_batch(
            agents,
            models,
            settings=settings,
            capabilities=capabilities,
            bench_root=root,
            patches_dir=patches_dir,
            log_dir=settings.results_dir / "inspect-logs",
            paths=path or None,
            limit=limit,
        )

    raw_path = write_results(logs, settings.results_dir, timestamp, metadata)
    print_run_summary(summarize(logs))
    console.print(f"Raw results: {raw_path}")
    console.print(f"Agent patches: {patches_dir}")


def _print_run_results(run_path: Path, created: bool) -> None:
    suffix = " (created: the run was interrupted before writing it)" if created else ""
    console.print(f"  Run results: {run_path}{suffix}")


@app.command()
def rescore(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    log_file: list[Path] = typer.Argument(
        ..., help="Inspect log(s) from a `pqcbench run` (results/inspect-logs/*.eval)."
    ),
    all_samples: bool = typer.Option(
        False,
        "--all",
        help="Rescore every sample with a saved patch, not just the unscored (errored) ones.",
    ),
    overwrite: bool = typer.Option(
        False,
        "--overwrite",
        help="Write the rescored log over the original instead of alongside it as "
        "<name>-rescored.eval (same extension as the input).",
    ),
    output_file: Path = typer.Option(
        None, help="Write the rescored log here instead (only with a single LOG_FILE)."
    ),
    bench_root: Path = typer.Option(
        None, help="Path to the bench/ directory (defaults to ./bench)."
    ),
    results_dir: Path = typer.Option(
        None,
        help="The results directory the run wrote to — its saved agent patches and "
        "run-*.json live here (defaults to PQCBENCH_RESULTS_DIR, then ./results). For a "
        "campaign run, the patches are under <results-dir>/campaigns/<name>/ and the "
        "run-*.json is in campaigns/<name>/runs/; both are found from the log.",
    ),
) -> None:
    """Score a finished run's samples again from their saved agent patches, without
    re-running the agent — for a sample whose agent finished but whose scoring failed on
    the harness side (e.g. a Docker step). Like `inspect score`, but that one can't reach
    the agent's sandbox, and `inspect eval-retry` re-runs the whole agent. Updates the
    log's scores/metrics/status and the run's run-*.json (the campaign's, for a campaign
    run)."""
    # Deferred: same rationale as `run` above.
    # pylint: disable=import-outside-toplevel
    import logging

    from inspect_ai.log import read_eval_log, write_eval_log
    from rich.logging import RichHandler

    from pqcbench.authoring.gh_cli import gh_auth_token
    from pqcbench.docker.client import RealDockerClient
    from pqcbench.rescore import rescore_log, run_locations, update_run_results

    # pylint: enable=import-outside-toplevel

    if output_file is not None and (overwrite or len(log_file) != 1):
        console.print("[red]--output-file takes a single LOG_FILE and excludes --overwrite.[/red]")
        raise typer.Exit(code=1)

    # Scoring one sample (build, warm-up, test run) takes minutes; without this the harness's
    # own per-step INFO logs (docker/runner.py) go nowhere and the command looks hung.
    package_logger = logging.getLogger("pqcbench")
    package_logger.setLevel(logging.INFO)
    package_logger.addHandler(RichHandler(console=console, show_path=False))
    package_logger.propagate = False

    settings = EvalSettings()
    results_dir = results_dir or settings.results_dir
    root = bench_root or settings.bench_root
    client = RealDockerClient()
    github_token = gh_auth_token()

    incomplete = False
    for path in log_file:
        log = read_eval_log(str(path))
        patches_root, run_files_dir = run_locations(log, results_dir)
        try:
            outcomes = rescore_log(
                log,
                bench_root=root,
                patches_root=patches_root,
                client=client,
                github_token=github_token,
                rescore_all=all_samples,
            )
        except ValueError as exc:
            console.print(f"[red]{escape(str(exc))}[/red]")
            incomplete = True
            continue

        console.print(f"[bold]{path.name}[/bold]")
        if not outcomes:
            console.print("  nothing to rescore (every sample is already scored; see --all)")
            # Still sync its run-*.json entry: cheap, idempotent, and fills in a run file
            # that an earlier rescore (or an interrupted run) never wrote.
            _print_run_results(*update_run_results(log, run_files_dir))
            continue
        colors = {"rescored": "green", "skipped": "yellow", "failed": "red"}
        for outcome in outcomes:
            color = colors[outcome.status]
            console.print(
                f"  [{color}]{outcome.status}[/{color}] {outcome.instance_id}: {outcome.detail}"
            )
            incomplete = incomplete or outcome.status != "rescored"
        if not any(outcome.status == "rescored" for outcome in outcomes):
            continue

        destination = output_file or (
            path if overwrite else path.with_name(f"{path.stem}-rescored{path.suffix}")
        )
        write_eval_log(log, str(destination))
        console.print(f"  Log ({log.status}): {destination}")
        _print_run_results(*update_run_results(log, run_files_dir))

    if incomplete:
        raise typer.Exit(code=1)
