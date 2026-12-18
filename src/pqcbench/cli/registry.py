"""The `push-images`/`pull-images` commands: sync instance images with ghcr.io. Registered
on the shared `app` (see `pqcbench.cli`) purely as an import-time side effect."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import typer

from pqcbench.authoring.draft import DRAFT_FILENAME, InstanceDraft, list_instance_ids
from pqcbench.authoring.environments import load_environment
from pqcbench.authoring.gh_cli import gh_auth_token
from pqcbench.authoring.validate import load_instance_for_discovery
from pqcbench.cli._app import DEFAULT_BENCH_ROOT, app, console
from pqcbench.cli.completion import _complete_path
from pqcbench.config import AuthoringSettings


@app.command("push-images")
def push_images(  # pylint: disable=too-many-locals
    instance_id: list[str] = typer.Argument(
        None,
        help="Instance id(s) to build and push images for. Omit (with --all) for all.",
        autocompletion=_complete_path,
    ),
    all_instances: bool = typer.Option(
        False, "--all", help="Push images for every instance under bench_root/instances/."
    ),
    namespace: str = typer.Option(
        None,
        help="ghcr.io namespace (org/user) to push under. Defaults to PQCBENCH_GITHUB_ORG "
        "(same org pqcbench mirror pushes mirrored repos to).",
    ),
    bench_root: Path = typer.Option(
        None, help="Path to the bench/ directory (defaults to ./bench)."
    ),
    update_latest: bool = typer.Option(
        True,
        help="Also repoint the image's <kind>-<name>-latest tag at whatever gets pushed — a "
        "floating alias for consumers who just want the current image without knowing its "
        "content hash. "
        "Old content-hashed tags are never deleted either way.",
    ),
) -> None:
    """Push each instance's environment image and base-checkout image as tags of the one
    package ghcr.io/<namespace>/<PQCBENCH_REGISTRY_PACKAGE>, building each one locally first
    only if the registry doesn't already have an up-to-date copy — both tags are content-hashed (see
    `docker/registry.py::push_image`'s docstring), so an unchanged instance costs nothing
    but a manifest check, not a rebuild or re-upload. Local only — never run from CI:
    requires `docker login ghcr.io` already set up on this machine, and pushes whatever
    that's authenticated for."""
    root = bench_root or DEFAULT_BENCH_ROOT
    instances_dir = root / "instances"
    ids = list_instance_ids(root) if all_instances else list(instance_id or [])
    if not ids:
        console.print("[red]No instances to push — pass id(s) or --all.[/red]")
        raise typer.Exit(code=1)

    ns = namespace or AuthoringSettings().github_org

    # Deferred: same rationale as discover-tests-cmd above — docker SDK is an eval-extra.
    from pqcbench.docker.client import (  # pylint: disable=import-outside-toplevel
        DockerClient,
        RealDockerClient,
    )
    from pqcbench.docker.image import (  # pylint: disable=import-outside-toplevel
        base_checkout_image_tag,
        ensure_env_image,
        env_image_tag,
    )
    from pqcbench.docker.registry import (  # pylint: disable=import-outside-toplevel
        push_image,
        registry_tag,
        remote_tag_exists,
    )
    from pqcbench.docker.runner import (  # pylint: disable=import-outside-toplevel
        ensure_base_checkout_image,
    )

    def _push_if_needed(
        client: DockerClient, local_tag: str, ensure_build: Callable[[], str]
    ) -> None:
        if remote_tag_exists(client, local_tag, ns):
            console.print(f"  [dim]up to date[/dim] {registry_tag(local_tag, ns)}")
            return
        built_tag = ensure_build()
        remote_tag, _ = push_image(client, built_tag, ns, update_latest=update_latest)
        console.print(f"  [green]pushed[/green] {remote_tag}")

    client = RealDockerClient()
    token = gh_auth_token()
    for current_id in ids:
        instance_dir = instances_dir / current_id
        instance = load_instance_for_discovery(instance_dir)
        env = load_environment(instance_dir)
        console.print(f"[cyan]{current_id}[/cyan]:")
        if instance.discovery_fingerprint != instance.last_pushed_discovery_fingerprint:
            console.print(
                "  [yellow]note:[/yellow] discovery_fingerprint changed since this "
                "instance's images were last pushed (raw_diff/gold_patch/test_patch/"
                "contract_patch/env may have changed) — each image's own content hash "
                "still decides whether it actually needs rebuilding/pushing below; this is "
                "just a heads-up that something about the instance itself moved"
            )
        _push_if_needed(client, env_image_tag(env), lambda env=env: ensure_env_image(env, client))
        _push_if_needed(
            client,
            base_checkout_image_tag(instance, env),
            lambda instance=instance, env=env: ensure_base_checkout_image(
                instance, env, client, github_token=token
            ),
        )
        if instance.discovery_fingerprint != instance.last_pushed_discovery_fingerprint:
            draft = InstanceDraft.model_validate_json((instance_dir / DRAFT_FILENAME).read_text())
            draft.model_copy(
                update={"last_pushed_discovery_fingerprint": instance.discovery_fingerprint}
            ).write(instance_dir)


@app.command("pull-images")
def pull_images(  # pylint: disable=too-many-locals
    instance_id: list[str] = typer.Argument(
        None,
        help="Instance id(s) to pull cached images for. Omit (with --all) for all.",
        autocompletion=_complete_path,
    ),
    all_instances: bool = typer.Option(
        False, "--all", help="Pull images for every instance under bench_root/instances/."
    ),
    namespace: str = typer.Option(
        None,
        help="ghcr.io namespace (org/user) to pull from. Defaults to PQCBENCH_GITHUB_ORG.",
    ),
    bench_root: Path = typer.Option(
        None, help="Path to the bench/ directory (defaults to ./bench)."
    ),
) -> None:
    """Pull each instance's environment + base-checkout images from the package
    ghcr.io/<namespace>/<PQCBENCH_REGISTRY_PACKAGE> into the local Docker cache, if available.
    A pure optimization: primes the same cache
    `docker/image.py`/`docker/runner.py` already check before building, so anything not
    found here just falls back to building locally exactly as before. Local only, like
    push-images."""
    root = bench_root or DEFAULT_BENCH_ROOT
    instances_dir = root / "instances"
    ids = list_instance_ids(root) if all_instances else list(instance_id or [])
    if not ids:
        console.print("[red]No instances to pull — pass id(s) or --all.[/red]")
        raise typer.Exit(code=1)

    ns = namespace or AuthoringSettings().github_org

    # Deferred: same rationale as discover-tests-cmd above — docker SDK is an eval-extra.
    from pqcbench.docker.client import RealDockerClient  # pylint: disable=import-outside-toplevel
    from pqcbench.docker.image import (  # pylint: disable=import-outside-toplevel
        base_checkout_image_tag,
        env_image_tag,
    )
    from pqcbench.docker.registry import (  # pylint: disable=import-outside-toplevel
        pull_image_if_available,
    )

    client = RealDockerClient()
    for current_id in ids:
        instance_dir = instances_dir / current_id
        instance = load_instance_for_discovery(instance_dir)
        env = load_environment(instance_dir)
        for local_tag in (env_image_tag(env), base_checkout_image_tag(instance, env)):
            found = pull_image_if_available(client, local_tag, ns)
            status = (
                "[green]cached[/green]" if found else "[yellow]miss (will build locally)[/yellow]"
            )
            console.print(f"  {status} {local_tag}")
