"""Restoring the test items inside source files a patch changed, in a prepared container
(`embedded_tests` does the per-file work). `prepare_instance` reads the starting version of
each such file before applying the gold or submitted patch (`read_starting_files`), and puts
their test items back after it (`restore_test_items_in_container`), before the held-out
test patch. So discovery measures, and scoring runs, the test code the instance starts
from, whatever the patch did to it."""

from __future__ import annotations

import posixpath
from dataclasses import dataclass

from pqcbench.authoring.diff_split import (
    file_path_of_block,
    is_deleted_file_block,
    is_new_file_block,
    old_path_of_block,
    split_diff_files,
)
from pqcbench.docker.client import DockerClient
from pqcbench.embedded_tests import (
    EmbeddedTestRestore,
    RestoreError,
    restorer_for,
    rust_test_items,
    rust_test_module_files,
)

STEP = "restore embedded tests"


@dataclass(frozen=True)
class StartingFile:
    """A source file the patch changes, with its starting text: `path` is where it is after
    the patch, `text` what it held before (empty for a file the patch creates). `deleted`
    when the patch removes it."""

    path: str
    text: bytes
    deleted: bool = False


def _cat(client: DockerClient, container_id: str, repo_dir: str, path: str) -> bytes:
    result = client.exec_run(container_id, ["cat", "--", path], workdir=repo_dir)
    if result.exit_code != 0:
        raise RestoreError(f"could not read {path}: {result.output.strip()}")
    if "�" in result.output:
        raise RestoreError(f"{path} is not valid UTF-8, so it can't be restored exactly")
    return result.output.encode()


def read_starting_files(
    client: DockerClient, container_id: str, repo_dir: str, patch_text: str
) -> list[StartingFile]:
    """The starting text of every source file `patch_text` changes whose language keeps
    tests inside source files (`embedded_tests.restorer_for`), read before it is applied."""
    try:
        blocks = split_diff_files(patch_text)
    except ValueError:
        return []  # not a diff: `git apply` rejects it next, which is what decides
    starting: list[StartingFile] = []
    for block in blocks:
        old_path, new_path = old_path_of_block(block), file_path_of_block(block)
        if restorer_for(new_path) is None and restorer_for(old_path) is None:
            continue
        if is_new_file_block(block):
            starting.append(StartingFile(path=new_path, text=b""))
            continue
        text = _cat(client, container_id, repo_dir, old_path)
        starting.append(
            StartingFile(
                path=old_path if is_deleted_file_block(block) else new_path,
                text=text,
                deleted=is_deleted_file_block(block),
            )
        )
    return starting


def restore_test_items_in_container(
    client: DockerClient, container_id: str, repo_dir: str, starting: list[StartingFile]
) -> list[EmbeddedTestRestore]:
    """Put back each file's starting test items after the patch was applied, write any
    file that changed, and return what changed (files with nothing to restore omitted)."""
    changes: list[EmbeddedTestRestore] = []
    for file in starting:
        restorer = restorer_for(file.path)
        assert restorer is not None
        if file.deleted:
            lost = ["::".join((*item.module, item.name)) for item in rust_test_items(file.text)]
            if lost:
                changes.append(EmbeddedTestRestore(path=file.path, unrestorable=lost))
            continue
        submitted = _cat(client, container_id, repo_dir, file.path)
        result = restorer(file.text, submitted)
        if not result.changed:
            continue
        if result.text != submitted:
            directory, filename = posixpath.split(file.path)
            client.put_text_file(
                container_id, posixpath.join(repo_dir, directory), filename, result.text.decode()
            )
            # put_archive writes mtime 0; a build tool comparing mtimes (cargo) must still
            # see the restored file as changed.
            touched = client.exec_run(container_id, ["touch", "--", file.path], workdir=repo_dir)
            if touched.exit_code != 0:
                raise RestoreError(f"could not touch {file.path}: {touched.output.strip()}")
        changes.append(
            EmbeddedTestRestore(
                path=file.path,
                restored=result.restored,
                dropped=result.dropped,
                unrestorable=result.unrestorable,
            )
        )
    return changes


_WHOLE_FILE = "<whole file>"
# Lists every Rust file in the working tree, tracked or not (provided patches are applied
# but not committed), then `SCAN_MARK`, then each file containing `cfg` as NUL, path, NUL,
# content.
SCAN_MARK = "\0--pqcbench-scan--\0"
_SCAN_SCRIPT = (
    "git ls-files -z --cached --others --exclude-standard -- '*.rs'; "
    "printf '\\0--pqcbench-scan--\\0'; "
    "git grep --untracked -l -z -e cfg -- '*.rs' | "
    "while IFS= read -r -d '' f; do printf '\\0%s\\0' \"$f\"; cat -- \"$f\"; done"
)

SCAN_COMMAND = ("bash", "-c", _SCAN_SCRIPT)


@dataclass(frozen=True)
class TestModuleFiles:
    """The starting tree's Rust files that are test code as a whole: the files of test
    modules declared bodiless (`#[cfg(test)] mod x;`) and everything under their
    directories (their own submodules)."""

    __test__ = False  # not a pytest test class, despite the name

    files: frozenset[str]
    directories: tuple[str, ...]

    def contains(self, path: str) -> bool:
        """Whether `path` is one of them."""
        return path in self.files or any(path.startswith(f"{d}/") for d in self.directories)


def touches_restorable_source(patch_text: str) -> bool:
    """Whether `patch_text` changes any file whose language keeps tests in source files."""
    try:
        blocks = split_diff_files(patch_text)
    except ValueError:
        return False
    return any(
        restorer_for(file_path_of_block(b)) or restorer_for(old_path_of_block(b)) for b in blocks
    )


def scan_test_module_files(
    client: DockerClient, container_id: str, repo_dir: str
) -> TestModuleFiles:
    """Find the starting tree's test module files (see `TestModuleFiles`), in one command."""
    result = client.exec_run(container_id, list(SCAN_COMMAND), workdir=repo_dir)
    if result.exit_code not in (0, 1):  # git grep exits 1 when nothing matches
        raise RestoreError(f"could not scan Rust files: {result.output.strip()[:500]}")
    listing, mark, contents = result.output.partition(SCAN_MARK)
    if not mark:
        raise RestoreError("could not scan Rust files: unexpected output")
    all_files = {path for path in listing.split("\0") if path}
    parts = contents.split("\0")[1:]  # each record starts with a NUL
    declared = [
        module
        for path, text in zip(parts[0::2], parts[1::2])
        for module in rust_test_module_files(path, text.encode())
    ]
    return TestModuleFiles(
        files=frozenset(c for m in declared for c in m.candidates if c in all_files),
        directories=tuple(sorted({m.directory for m in declared})),
    )


def drop_test_module_changes(
    patch_text: str, test_modules: TestModuleFiles
) -> tuple[str, list[EmbeddedTestRestore]]:
    """`patch_text` without its sections for test module files (either side of a rename),
    which leaves those files as they started, and a record of each."""
    kept: list[str] = []
    dropped: list[EmbeddedTestRestore] = []
    for block in split_diff_files(patch_text):
        old_path, new_path = old_path_of_block(block), file_path_of_block(block)
        if test_modules.contains(old_path) or test_modules.contains(new_path):
            if is_new_file_block(block):
                dropped.append(EmbeddedTestRestore(path=new_path, dropped=[_WHOLE_FILE]))
            else:
                dropped.append(EmbeddedTestRestore(path=old_path, restored=[_WHOLE_FILE]))
        else:
            kept.append(block)
    return "".join(kept), dropped
