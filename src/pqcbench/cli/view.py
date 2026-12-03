"""The `view` command: launch the Inspect AI log viewer over pqcbench run's results.
Registered on the shared `app` (see `pqcbench.cli`) purely as an import-time side effect."""

from __future__ import annotations

import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path

import typer

from pqcbench.campaign import campaign_results_dir
from pqcbench.cli._app import app, console
from pqcbench.config import EvalSettings


@app.command()
def view(
    log_dir: Path = typer.Option(
        None, help="Override the inspect-logs directory (defaults to results/inspect-logs)."
    ),
    campaign: str = typer.Option(
        None,
        "--campaign",
        help="View a campaign's logs (results/campaigns/<name>/inspect-logs) instead.",
    ),
    host: str = typer.Option("127.0.0.1", help="Bind host for the viewer's local server."),
    port: int = typer.Option(7575, help="TCP port for the viewer's local server."),
    open_browser: bool = typer.Option(
        True,
        "--open-browser/--no-open-browser",
        help="Open the viewer in your default browser once the server is ready.",
    ),
) -> None:
    """Launch the Inspect AI log viewer (a local web UI) over pqcbench run's results — a
    thin wrapper around `inspect view` with our results dir pre-filled and the browser
    opened for you."""
    settings = EvalSettings()
    if campaign and log_dir:
        console.print("[red]Give either --campaign or --log-dir, not both.[/red]")
        raise typer.Exit(code=2)
    if campaign:
        directory = campaign_results_dir(settings.results_dir, campaign) / "inspect-logs"
    else:
        directory = log_dir or (settings.results_dir / "inspect-logs")
    if not directory.is_dir():
        console.print(
            f"[red]No logs found at {directory} — run `pqcbench run` or "
            "`pqcbench campaign run` first.[/red]"
        )
        raise typer.Exit(code=1)

    if open_browser:

        def _open_when_ready() -> None:
            time.sleep(1.5)
            webbrowser.open(f"http://{host}:{port}")

        threading.Thread(target=_open_when_ready, daemon=True).start()

    console.print(f"Starting Inspect log viewer for {directory} at http://{host}:{port} ...")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "inspect_ai",
            "view",
            "--log-dir",
            str(directory),
            "--host",
            host,
            "--port",
            str(port),
        ],
        check=False,
    )
