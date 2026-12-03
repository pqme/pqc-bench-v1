"""The `check-controls` command (`pqcbench.controls`). Registered on the shared `app` (see
`pqcbench.cli`) purely as an import-time side effect."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import get_args

import typer
from rich.markup import escape
from rich.table import Table

from pqcbench.authoring.environments import load_environment
from pqcbench.authoring.gh_cli import gh_auth_token
from pqcbench.authoring.validate import load_instance
from pqcbench.campaign import campaign_dir, harness_revision, load_campaign
from pqcbench.cli._app import DEFAULT_BENCH_ROOT, app, console
from pqcbench.controls import ControlKind, ControlResult

CONTROLS_FILENAME = "controls.json"


@app.command("check-controls")
def check_controls_cmd(  # pylint: disable=too-many-locals
    instance_ids: list[str] = typer.Argument(
        None, help="Instances to check. Omit with --campaign to check all of its instances."
    ),
    campaign: str = typer.Option(
        None,
        "--campaign",
        help="Check this campaign's instances, and record the results with the harness "
        f"revision in campaigns/<name>/{CONTROLS_FILENAME}.",
    ),
    jobs: int = typer.Option(4, "--jobs", "-j", help="Controls scored at once."),
    bench_root: Path = typer.Option(
        None, help="Path to the bench/ directory (defaults to ./bench)."
    ),
) -> None:
    """Score each instance's reference solution (expected correct) and its starting code
    with no submission (expected: no fail_to_pass test passes) through the real scorer in
    Docker, exactly the path an agent's submission takes. Run before freezing a campaign;
    exits non-zero if any control is not as expected."""
    root = bench_root or DEFAULT_BENCH_ROOT
    ids = list(instance_ids or [])
    if campaign and not ids:
        ids = list(load_campaign(campaign).instances)
    if not ids:
        console.print("[red]name instances, or a --campaign[/red]")
        raise typer.Exit(code=1)

    # Deferred: the Docker SDK is only needed once something actually runs.
    from pqcbench.docker.client import RealDockerClient  # pylint: disable=import-outside-toplevel
    from pqcbench.controls import run_control  # pylint: disable=import-outside-toplevel

    client = RealDockerClient()
    token = gh_auth_token()
    loaded = {
        instance_id: (
            load_instance(root / "instances" / instance_id),
            load_environment(root / "instances" / instance_id),
        )
        for instance_id in ids
    }
    work = [(i, kind) for i in ids for kind in get_args(ControlKind)]

    def one(item: tuple[str, ControlKind]) -> ControlResult | str:
        instance_id, kind = item
        instance, env = loaded[instance_id]
        try:
            result = run_control(instance, env, client, root, kind, github_token=token)
        except Exception as exc:  # pylint: disable=broad-exception-caught
            # A harness failure must not stop the other controls; it is reported, not passed.
            return f"{instance_id} {kind}: harness error: {exc}"[:2000]
        mark = "[green]ok[/green]" if result.ok else "[red]UNEXPECTED[/red]"
        console.print(
            f"{mark} {instance_id} {kind}: F2P {result.fail_to_pass}, P2P {result.pass_to_pass}"
            f" ({result.rejection_reason or 'correct'})"
        )
        return result

    console.print(f"Scoring {len(work)} control(s), {jobs} at a time (Docker; may take a while)")
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        outcomes = list(pool.map(one, work))
    results = [o for o in outcomes if isinstance(o, ControlResult)]
    errors = [o for o in outcomes if isinstance(o, str)]

    table = Table(title="Controls through the scoring path")
    for column in ("Instance", "Control", "As expected", "Outcome", "F2P", "P2P", "F2P absent"):
        table.add_column(column)
    for r in sorted(results, key=lambda r: (r.instance_id, r.control)):
        table.add_row(
            r.instance_id,
            r.control,
            "yes" if r.ok else "[red]NO[/red]",
            r.rejection_reason or "correct",
            r.fail_to_pass,
            r.pass_to_pass,
            str(r.fail_to_pass_absent if r.fail_to_pass_absent is not None else "-"),
        )
    console.print(table)
    for error in errors:
        console.print(f"[red]{escape(error)}[/red]")

    if campaign:
        path = campaign_dir(campaign) / CONTROLS_FILENAME
        path.write_text(
            json.dumps(
                {
                    "checked_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "harness_revision": harness_revision(path.parent),
                    "results": [r.model_dump(mode="json") for r in results],
                    "harness_errors": errors,
                },
                indent=2,
            )
            + "\n"
        )
        console.print(f"wrote {path}")
    bad = [r for r in results if not r.ok]
    console.print(f"{len(results) - len(bad)}/{len(work)} control(s) as expected")
    if bad or errors:
        raise typer.Exit(code=1)
