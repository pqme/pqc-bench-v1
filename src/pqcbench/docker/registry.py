"""Pushing/pulling per-`Environment` and per-instance images to/from a container registry
(GHCR by default) — the sharing/caching counterpart to `image.py`'s purely-local build/tag
logic (see `todo.md`'s "Upload instances to ghcr.io" item).

Deliberately local-only, never CI: `push_image` is meant to be called from
`pqcbench push-images`, run by hand on whoever's machine already has `docker login
ghcr.io` set up — this module never handles credentials itself, it just tags and pushes
whatever the caller's Docker daemon is already authenticated for.

Every image lives in one package, `ghcr.io/<namespace>/<package>` (`AuthoringSettings.
registry_package`, `pqc-bench-v1` by default), as its own tag: the local
`pqcbench-env-<env id>:<hash>` becomes `<package>:env-<env id>-<hash>` and
`pqcbench-checkout-<instance id>:<hash>` becomes `<package>:checkout-<instance id>-<hash>`.
GHCR sets visibility and the linked repository per package, so one package is one switch
to make the whole benchmark public, rather than one per environment and instance.

`pull_image_if_available` is a pure optimization, not a new code path: it re-tags a
registry hit under the exact same local tag `image.env_image_tag`/`image.
base_checkout_image_tag` already compute, so it just primes the same `client.
image_exists(tag)` cache check those functions already do. A miss (image not yet pushed,
no registry access, offline) falls back to a local build exactly as it did before this
module existed — nothing downstream needs to know which path was taken.
"""

from __future__ import annotations

from pqcbench.config import AuthoringSettings
from pqcbench.docker.client import DockerClient, ImagePullError

GHCR_HOST = "ghcr.io"
_LOCAL_PREFIX = "pqcbench-"


def resolve_default_namespace() -> str | None:
    """The ghcr.io namespace `ensure_env_image`/`ensure_base_checkout_image` should try
    pulling from before building locally, or `None` to skip the registry and always build
    locally — controlled by `AuthoringSettings.use_registry_cache`
    (`PQCBENCH_USE_REGISTRY_CACHE`), off by default. See that field's docstring for why the
    default only flips once the dataset stabilizes. Callers needing a specific namespace
    regardless of this setting (e.g. `pqcbench push-images --namespace ...`) should pass
    one explicitly instead of relying on this."""
    settings = AuthoringSettings()
    return settings.github_org if settings.use_registry_cache else None


def resolve_package() -> str:
    """The ghcr.io package every image is pushed to and pulled from."""
    return AuthoringSettings().registry_package


def registry_tag(
    local_tag: str, namespace: str, *, package: str | None = None, host: str = GHCR_HOST
) -> str:
    """`local_tag` (`pqcbench-<kind>-<name>:<version>`) rewritten as the tag
    `<kind>-<name>-<version>` of the single package `host/namespace/package`."""
    repository, _, version = local_tag.partition(":")
    name = repository.removeprefix(_LOCAL_PREFIX)
    return f"{host}/{namespace}/{package or resolve_package()}:{name}-{version or 'latest'}"


def remote_tag_exists(client: DockerClient, local_tag: str, namespace: str) -> bool:
    """Whether `local_tag` already has a matching, up-to-date copy under `namespace` on the
    registry — a cheap manifest check, no build or local image required. Since `local_tag`
    is already content-hashed (see `push_image`'s docstring), callers can use this *before*
    doing any local build/clone work to decide whether that work is even necessary."""
    return client.remote_image_exists(registry_tag(local_tag, namespace))


def push_image(
    client: DockerClient, local_tag: str, namespace: str, *, update_latest: bool = True
) -> tuple[str, bool]:
    """Tag `local_tag` under `namespace` on the registry and push it — unless the registry
    already has that exact tag. `local_tag` is already content-hashed (`image.
    env_image_tag`/`base_checkout_image_tag` embed a hash of the env spec, or of
    repo_url+base_commit), so an existing remote tag means nothing relevant changed since
    the last push — nothing new to upload, and no separate hash-bookkeeping needed to know
    that. `local_tag` must already exist locally when a push is actually needed — build it
    first (`image.ensure_env_image`/`runner.ensure_base_checkout_image`).

    Old content-hashed tags are never deleted (nothing in this module removes a remote
    image) — GHCR storage is currently free, and keeping every version pullable by its
    exact hash preserves reproducibility of whatever a past run actually scored against.
    Instead, when `update_latest` is set (the default) and a push actually happens, this
    also repoints the `<kind>-<name>-latest` tag at the same image — a floating convenience
    alias for external consumers who just want "whatever's current" without knowing the content
    hash, alongside (never instead of) the immutable tag. Skipped whenever nothing was
    pushed: repointing `latest` for an unchanged image would mean re-uploading content just
    to move a label, with nothing new for it to point at.

    Returns `(remote_tag, pushed)`; `pushed=False` means the registry was already up to
    date and nothing was uploaded (`latest` included)."""
    remote_tag = registry_tag(local_tag, namespace)
    if client.remote_image_exists(remote_tag):
        return remote_tag, False
    client.tag_image(local_tag, remote_tag)
    client.push_image(remote_tag)
    if update_latest:
        repository, _, _ = local_tag.partition(":")
        latest_remote = registry_tag(f"{repository}:latest", namespace)
        client.tag_image(local_tag, latest_remote)
        client.push_image(latest_remote)
    return remote_tag, True


def pull_image_if_available(client: DockerClient, local_tag: str, namespace: str) -> bool:
    """Try to pull `local_tag` from the registry under `namespace` and re-tag it locally as
    `local_tag`. Returns whether it's now available locally (already-cached counts as a
    success without touching the network)."""
    if client.image_exists(local_tag):
        return True
    remote_tag = registry_tag(local_tag, namespace)
    try:
        client.pull_image(remote_tag)
    except ImagePullError:
        return False
    client.tag_image(remote_tag, local_tag)
    return True


def try_pull_before_build(
    client: DockerClient, local_tag: str, registry_namespace: str | None
) -> bool:
    """Resolve `registry_namespace` (an explicit override, or `resolve_default_namespace()`
    when `None`) and try pulling `local_tag` from it. The one snippet `image.
    ensure_env_image` and `runner.ensure_base_checkout_image` both run right after their own
    `client.image_exists(local_tag)` miss, factored out here so it isn't duplicated between
    them. Returns whether `local_tag` is now available locally — callers build it themselves
    on a `False`."""
    namespace = (
        registry_namespace if registry_namespace is not None else resolve_default_namespace()
    )
    return bool(namespace) and pull_image_if_available(client, local_tag, namespace)
