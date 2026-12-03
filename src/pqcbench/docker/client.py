"""Thin Protocol over the `docker` SDK, narrowed to exactly what the harness needs.

Kept minimal on purpose so `image.py`/`runner.py`'s orchestration logic is unit-testable
against a fake `DockerClient` — no real Docker daemon needed for that. `RealDockerClient` is
the only place that imports the `docker` package, and does so lazily (inside methods, not at
module import time) since it's an optional `eval`-extra dependency — importing this module
for its `DockerClient`/`ExecResult` types alone must not require `docker` to be installed.
"""

from __future__ import annotations

import io
import tarfile
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class ExecResult:
    """The result of running a command inside a container."""

    exit_code: int
    output: str


class ImagePullError(Exception):
    """Raised by `DockerClient.pull_image` when `tag` isn't found on the registry (or isn't
    reachable) — the expected, non-error outcome for `docker.registry.pull_image_if_available`,
    which callers use to fall back to a local build."""


class DockerClient(Protocol):  # pylint: disable=too-many-public-methods
    """What the harness needs from Docker. A `Protocol` so tests can inject a fake."""

    def image_exists(self, tag: str) -> bool:
        """Whether an image tagged `tag` already exists locally."""
        ...  # pylint: disable=unnecessary-ellipsis  # required stub body for pyright

    def build_image(self, dockerfile: str, tag: str) -> None:
        """Build `dockerfile`'s content, tagged `tag`."""
        ...  # pylint: disable=unnecessary-ellipsis  # required stub body for pyright

    def run_container(
        self,
        image: str,
        *,
        network_disabled: bool = False,
        privileged: bool = False,
        volumes: dict[str, str] | None = None,
    ) -> str:
        """Start a long-lived container from `image` (`sleep infinity`), returning its id.
        `volumes` maps named-volume -> mount path inside the container."""
        ...  # pylint: disable=unnecessary-ellipsis  # required stub body for pyright

    def put_text_file(self, container_id: str, dest_dir: str, filename: str, content: str) -> None:
        """Write `content` to `dest_dir/filename` inside the running container."""
        ...  # pylint: disable=unnecessary-ellipsis  # required stub body for pyright

    def exec_run(self, container_id: str, cmd: list[str], workdir: str | None = None) -> ExecResult:
        """Run `cmd` inside the running container, in `workdir` if given."""
        ...  # pylint: disable=unnecessary-ellipsis  # required stub body for pyright

    def commit(self, container_id: str, tag: str) -> None:
        """Commit the running container's filesystem as a new image tagged `tag`."""
        ...  # pylint: disable=unnecessary-ellipsis  # required stub body for pyright

    def remove_container(self, container_id: str) -> None:
        """Force-remove a container."""
        ...  # pylint: disable=unnecessary-ellipsis  # required stub body for pyright

    def remove_image(self, tag: str) -> None:
        """Force-remove an image."""
        ...  # pylint: disable=unnecessary-ellipsis  # required stub body for pyright

    def volume_exists(self, name: str) -> bool:
        """Whether a named volume already exists."""
        ...  # pylint: disable=unnecessary-ellipsis  # required stub body for pyright

    def create_volume(self, name: str) -> None:
        """Create a named volume (no-op if it already exists)."""
        ...  # pylint: disable=unnecessary-ellipsis  # required stub body for pyright

    def tag_image(self, source_tag: str, target_tag: str) -> None:
        """Point `target_tag` at the same image `source_tag` already refers to."""
        ...  # pylint: disable=unnecessary-ellipsis  # required stub body for pyright

    def push_image(self, tag: str) -> None:
        """Push `tag` to the registry implied by its host prefix (e.g. `ghcr.io/...`)."""
        ...  # pylint: disable=unnecessary-ellipsis  # required stub body for pyright

    def pull_image(self, tag: str) -> None:
        """Pull `tag` from the registry implied by its host prefix. Raises
        `ImagePullError` if `tag` doesn't exist there."""
        ...  # pylint: disable=unnecessary-ellipsis  # required stub body for pyright

    def remote_image_exists(self, tag: str) -> bool:
        """Whether `tag` already exists on the registry implied by its host prefix — a
        manifest lookup, not a pull, so checking costs no bandwidth."""
        ...  # pylint: disable=unnecessary-ellipsis  # required stub body for pyright


def _make_single_file_tar(filename: str, content: str) -> bytes:
    data = content.encode()
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        info = tarfile.TarInfo(name=filename)
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


# The docker SDK's default is 60 seconds per API call, which `containers.commit` exceeds
# for a large container: rpgp's (repo plus a Rust `target/` with the PQC crates built)
# timed out committing during `prepare_instance`. It is also the socket's idle timeout for an
# `exec_run`, which reads nothing until the command ends when the command prints nothing
# (`mvn -q`, `gradle --quiet`), so it must outlast the longest command time limit
# (`schema.MAX_TIMEOUT_SECONDS`, enforced by `runner._timed_command`); at 1800s a quiet
# test run under a 3600s limit raised a read timeout, a harness error, instead of finishing.
_API_TIMEOUT_SECONDS = 4 * 3600


class RealDockerClient:  # pylint: disable=too-many-public-methods
    """Real `DockerClient` backed by the `docker` SDK (`docker.from_env()`)."""

    def __init__(self) -> None:
        import docker  # pylint: disable=import-outside-toplevel

        self._client = docker.from_env(timeout=_API_TIMEOUT_SECONDS)

    def image_exists(self, tag: str) -> bool:
        """Whether an image tagged `tag` already exists locally."""
        import docker.errors  # pylint: disable=import-outside-toplevel

        try:
            self._client.images.get(tag)
            return True
        except docker.errors.ImageNotFound:
            return False

    def build_image(self, dockerfile: str, tag: str) -> None:
        """Build `dockerfile`'s content, tagged `tag`."""
        self._client.images.build(fileobj=io.BytesIO(dockerfile.encode()), tag=tag, rm=True)

    def run_container(
        self,
        image: str,
        *,
        network_disabled: bool = False,
        privileged: bool = False,
        volumes: dict[str, str] | None = None,
    ) -> str:
        """Start a long-lived container from `image` (`sleep infinity`), returning its id.
        `volumes` maps named-volume -> mount path inside the container."""
        docker_volumes = (
            {name: {"bind": path, "mode": "rw"} for name, path in volumes.items()}
            if volumes
            else None
        )
        # init=True runs Docker's bundled tini as PID 1 instead of `sleep`, which never reaps
        # orphaned children. Without it, a nested containerd killed by the dockerd start retry
        # loop (runner._START_DOCKERD_CMD) lingers as a zombie whose PID still passes
        # dockerd's "is containerd already running" check, so every retry waits on a dead
        # process until it times out. A HostConfig option, so committed images don't carry it.
        container = self._client.containers.run(
            image,
            command=["sleep", "infinity"],
            detach=True,
            init=True,
            network_disabled=network_disabled,
            privileged=privileged,
            volumes=docker_volumes,
        )
        return str(container.id)

    def put_text_file(self, container_id: str, dest_dir: str, filename: str, content: str) -> None:
        """Write `content` to `dest_dir/filename` inside the running container."""
        container = self._client.containers.get(container_id)
        container.put_archive(dest_dir, _make_single_file_tar(filename, content))

    def exec_run(self, container_id: str, cmd: list[str], workdir: str | None = None) -> ExecResult:
        """Run `cmd` inside the running container, in `workdir` if given."""
        container = self._client.containers.get(container_id)
        # stream=False (the default) always returns (int, bytes) at runtime; the SDK's own
        # type stubs widen this to the streaming case's types, so narrow it back here.
        exit_code, output = container.exec_run(cmd, workdir=workdir, stream=False)
        if not isinstance(output, (bytes, bytearray)):
            output = b"".join(output)
        return ExecResult(exit_code=exit_code or 0, output=output.decode(errors="replace"))

    def commit(self, container_id: str, tag: str) -> None:
        """Commit the running container's filesystem as a new image tagged `tag`."""
        container = self._client.containers.get(container_id)
        repository, _, tag_part = tag.partition(":")
        container.commit(repository=repository, tag=tag_part or "latest")

    def remove_container(self, container_id: str) -> None:
        """Force-remove a container."""
        self._client.containers.get(container_id).remove(force=True)

    def remove_image(self, tag: str) -> None:
        """Force-remove an image."""
        self._client.images.remove(tag, force=True)

    def volume_exists(self, name: str) -> bool:
        """Whether a named volume already exists."""
        import docker.errors  # pylint: disable=import-outside-toplevel

        try:
            self._client.volumes.get(name)
            return True
        except docker.errors.NotFound:
            return False

    def create_volume(self, name: str) -> None:
        """Create a named volume (no-op if it already exists)."""
        self._client.volumes.create(name)

    def tag_image(self, source_tag: str, target_tag: str) -> None:
        """Point `target_tag` at the same image `source_tag` already refers to."""
        image = self._client.images.get(source_tag)
        repository, _, tag_part = target_tag.partition(":")
        image.tag(repository, tag_part or "latest")

    def push_image(self, tag: str) -> None:
        """Push `tag` to the registry implied by its host prefix (e.g. `ghcr.io/...`).
        Uses whatever credentials `docker login` already set up locally — this client never
        handles auth itself."""
        repository, _, tag_part = tag.partition(":")
        for line in self._client.images.push(
            repository, tag=tag_part or "latest", stream=True, decode=True
        ):
            if "error" in line:
                raise RuntimeError(f"push failed for {tag}: {line['error']}")

    def pull_image(self, tag: str) -> None:
        """Pull `tag` from the registry implied by its host prefix. Raises
        `ImagePullError` if `tag` doesn't exist there."""
        import docker.errors  # pylint: disable=import-outside-toplevel

        repository, _, tag_part = tag.partition(":")
        try:
            self._client.images.pull(repository, tag=tag_part or "latest")
        except (docker.errors.NotFound, docker.errors.APIError) as exc:
            raise ImagePullError(tag) from exc

    def remote_image_exists(self, tag: str) -> bool:
        """Whether `tag` already exists on the registry implied by its host prefix — a
        manifest lookup, not a pull, so checking costs no bandwidth."""
        import docker.errors  # pylint: disable=import-outside-toplevel

        repository, _, tag_part = tag.partition(":")
        try:
            self._client.images.get_registry_data(f"{repository}:{tag_part or 'latest'}")
            return True
        except (docker.errors.NotFound, docker.errors.APIError):
            return False
