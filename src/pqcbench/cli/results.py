"""The `merge-results` command: combine `pqcbench run` results from multiple results
directories. Registered on the shared `app` (see `pqcbench.cli`) purely as an import-time
side effect."""

from __future__ import annotations

from pathlib import Path

import typer

from pqcbench.cli._app import app, console


@app.command("merge-results")
def merge_results_cmd(
    results_dir: list[Path] = typer.Option(
        ...,
        "--results-dir",
        help="A results directory to combine (e.g. copied in from another machine). " "Repeatable.",
    ),
    output_dir: Path = typer.Option(
        None, help="Where to write the combined JSON/CSV (defaults to the first --results-dir)."
    ),
) -> None:
    """Combine ad-hoc `pqcbench run` results from one or more results directories. Every
    sample from every run-*.json becomes one row in the combined JSON/CSV (repeated trials
    of the same instance/agent/model are all kept, told apart by source_run). For a
    campaign's runs, use `pqcbench campaign analyze` instead."""
    # Deferred: same rationale as elsewhere — keep authoring-only commands import-light.
    from pqcbench.report import write_merged_results  # pylint: disable=import-outside-toplevel

    dirs = [d for d in results_dir if d.is_dir()]
    for directory in results_dir:
        if not directory.is_dir():
            console.print(f"[yellow]skipped[/yellow] {directory} (not a directory)")
    if not dirs:
        console.print("[red]No valid --results-dir given.[/red]")
        raise typer.Exit(code=1)

    raw_path, csv_path = write_merged_results(dirs, output_dir or dirs[0])
    console.print(f"Combined results: {raw_path}")
    console.print(f"CSV:              {csv_path}")
