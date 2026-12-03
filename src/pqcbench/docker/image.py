"""Building and caching a Docker image per `Environment`.

One image per (env.id, content-hash-of-the-spec) — editing an Environment's base_image or
setup_commands changes the hash and invalidates the cache automatically, without a separate
version field to remember to bump by hand. `env.id` only needs to be readable in the tag,
not globally unique — each instance carries its own `environment.yaml` (see
`authoring/environments.py`), so it's typically just that instance's own id.
"""

from __future__ import annotations

import hashlib
import logging

from pqcbench.docker.client import DockerClient
from pqcbench.docker.registry import try_pull_before_build
from pqcbench.schema import Environment, Instance, functional_environment_json

logger = logging.getLogger(__name__)

_IMAGE_PREFIX = "pqcbench-env"
_CHECKOUT_PREFIX = "pqcbench-checkout"
_DIND_VOLUME_PREFIX = "pqcbench-dind"


def env_image_tag(env: Environment) -> str:
    """Deterministic image tag for `env`, keyed by a hash of its *functional* spec
    (`schema.functional_environment_json` — base_image, setup_commands, build_command,
    test_command, workdir, timeout_seconds, docker_in_docker). Deliberately not a hash of
    the full spec: `id`/`description`/`tags` are organizational/human-readable metadata a
    docs pass can reword at any time without touching what actually runs in the built
    image, and hashing them anyway would force a real rebuild + registry re-push over a
    no-op prose edit — the same false-positive class `authoring.discover.
    compute_discovery_fingerprint` already guards against for the same reason, via the
    same shared helper."""
    digest = hashlib.sha256(functional_environment_json(env).encode()).hexdigest()[:12]
    return f"{_IMAGE_PREFIX}-{env.id}:{digest}"


def base_checkout_image_tag(instance: Instance, env: Environment) -> str:
    """Deterministic image tag for `instance`'s repo cloned and checked out at
    `base_commit`, on top of `env`'s image — the one clone+checkout every downstream step
    for this instance (the base-checkpoint test run, the gold-checkpoint test run, and
    every model's scored patch) shares identically, regardless of which patch gets applied
    afterward. Keyed off `env_image_tag(env)` (not just `env.id`) plus `repo_url`+
    `base_commit`, so it's invalidated automatically if the env spec, the repo, or the
    pinned commit changes — same pattern as `env_image_tag` itself."""
    digest = hashlib.sha256(
        f"{env_image_tag(env)}:{instance.repo_url}:{instance.base_commit}".encode()
    ).hexdigest()[:12]
    return f"{_CHECKOUT_PREFIX}-{instance.id}:{digest}"


def dind_volume_name(instance: Instance, env: Environment) -> str:
    """Deterministic name for the named volume backing a `docker_in_docker` environment's
    nested `/var/lib/docker` for `instance` — keyed like `base_checkout_image_tag` (per
    instance+env, not just env) since which images the nested daemon needs to pre-warm
    depends on the instance's own test_patch content, not just the environment spec."""
    digest = hashlib.sha256(f"{env_image_tag(env)}:{instance.id}".encode()).hexdigest()[:12]
    return f"{_DIND_VOLUME_PREFIX}-{instance.id}-{digest}"


def render_dockerfile(env: Environment) -> str:
    """A Dockerfile baking `env`'s base image and `setup_commands` together."""
    lines = [f"FROM {env.base_image}", f"WORKDIR {env.workdir}"]
    lines.extend(f"RUN {command}" for command in env.setup_commands)
    return "\n".join(lines) + "\n"


def ensure_env_image(
    env: Environment, client: DockerClient, *, registry_namespace: str | None = None
) -> str:
    """Return `env`'s cached image tag. If it's not already cached locally, try pulling it
    from the registry first — `registry_namespace` if given, else whatever
    `registry.resolve_default_namespace()` resolves to (env-var-controlled, off by
    default — see that function's docstring) — falling back to a real local build only on
    a miss (or when neither gives a namespace at all, today's only behavior)."""
    tag = env_image_tag(env)
    if client.image_exists(tag):
        return tag
    if try_pull_before_build(client, tag, registry_namespace):
        logger.info("pulled environment image %s from registry", tag)
        return tag
    logger.info("building environment image %s", tag)
    client.build_image(render_dockerfile(env), tag)
    logger.info("built environment image %s", tag)
    return tag
