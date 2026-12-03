"""A fake DockerClient for unit tests — records every call, no real Docker daemon needed."""

from __future__ import annotations

from dataclasses import dataclass, field

from pqcbench.docker.client import ExecResult, ImagePullError
from pqcbench.docker.embedded_restore import SCAN_COMMAND, SCAN_MARK


def without_timeout(cmd: tuple[str, ...] | list[str]) -> tuple[str, ...]:
    """`cmd` without `runner._timed_command`'s `timeout -k <grace> <limit>` prefix, so a test
    can name a build/test command by its `sh -c` part alone."""
    cmd = tuple(cmd)
    if len(cmd) > 4 and cmd[0] == "timeout" and cmd[1] == "-k":
        return cmd[4:]
    return cmd


@dataclass
class FakeDockerClient:
    """Structurally implements `pqcbench.docker.client.DockerClient`. `exec_responses` maps
    a `cmd` tuple (without any `timeout` prefix, see `without_timeout`) to the `ExecResult` it
    should return, or to a list of them returned one per call (the last repeats); anything else gets `default_exec_response`. `calls` records each command
    as it was really sent."""

    existing_images: set[str] = field(default_factory=set)
    existing_volumes: set[str] = field(default_factory=set)
    remote_images: set[str] = field(default_factory=set)
    built_dockerfiles: dict[str, str] = field(default_factory=dict)
    exec_responses: dict[tuple[str, ...], ExecResult | list[ExecResult]] = field(
        default_factory=dict
    )
    default_exec_response: ExecResult = field(default_factory=lambda: ExecResult(0, ""))
    calls: list[tuple[str, tuple[object, ...]]] = field(default_factory=list)
    _next_container_id: int = 0

    def image_exists(self, tag: str) -> bool:
        self.calls.append(("image_exists", (tag,)))
        return tag in self.existing_images

    def build_image(self, dockerfile: str, tag: str) -> None:
        self.calls.append(("build_image", (tag,)))
        self.built_dockerfiles[tag] = dockerfile
        self.existing_images.add(tag)

    def run_container(
        self,
        image: str,
        *,
        network_disabled: bool = False,
        privileged: bool = False,
        volumes: dict[str, str] | None = None,
    ) -> str:
        self._next_container_id += 1
        container_id = f"container-{self._next_container_id}"
        self.calls.append(
            ("run_container", (image, network_disabled, privileged, volumes, container_id))
        )
        return container_id

    def put_text_file(self, container_id: str, dest_dir: str, filename: str, content: str) -> None:
        self.calls.append(("put_text_file", (container_id, dest_dir, filename, content)))

    def exec_run(self, container_id: str, cmd: list[str], workdir: str | None = None) -> ExecResult:
        self.calls.append(("exec_run", (container_id, tuple(cmd), workdir)))
        if tuple(cmd) == SCAN_COMMAND and tuple(cmd) not in self.exec_responses:
            # The embedded-test scan of a Rust patch: a tree with no test module files.
            return ExecResult(0, SCAN_MARK)
        response = self.exec_responses.get(without_timeout(cmd), self.default_exec_response)
        if isinstance(response, list):
            # One result per call, in order; the last one repeats.
            return response.pop(0) if len(response) > 1 else response[0]
        return response

    def commit(self, container_id: str, tag: str) -> None:
        self.calls.append(("commit", (container_id, tag)))
        self.existing_images.add(tag)

    def remove_container(self, container_id: str) -> None:
        self.calls.append(("remove_container", (container_id,)))

    def remove_image(self, tag: str) -> None:
        self.calls.append(("remove_image", (tag,)))
        self.existing_images.discard(tag)

    def volume_exists(self, name: str) -> bool:
        self.calls.append(("volume_exists", (name,)))
        return name in self.existing_volumes

    def create_volume(self, name: str) -> None:
        self.calls.append(("create_volume", (name,)))
        self.existing_volumes.add(name)

    def tag_image(self, source_tag: str, target_tag: str) -> None:
        self.calls.append(("tag_image", (source_tag, target_tag)))
        self.existing_images.add(target_tag)

    def push_image(self, tag: str) -> None:
        self.calls.append(("push_image", (tag,)))
        self.remote_images.add(tag)

    def pull_image(self, tag: str) -> None:
        self.calls.append(("pull_image", (tag,)))
        if tag not in self.remote_images:
            raise ImagePullError(tag)
        self.existing_images.add(tag)

    def remote_image_exists(self, tag: str) -> bool:
        self.calls.append(("remote_image_exists", (tag,)))
        return tag in self.remote_images
