"""`docker.embedded_restore`: reading starting files before a patch and restoring their test
items after it, through the `DockerClient` interface."""

from __future__ import annotations

from typing import cast

from pqcbench.docker.client import DockerClient, ExecResult
from pqcbench.docker.embedded_restore import (
    StartingFile,
    read_starting_files,
    restore_test_items_in_container,
)

START = b"pub fn kem() -> u8 {\n    1\n}\n\n#[cfg(test)]\nmod tests {\n    #[test]\n    fn one() {\n        assert_eq!(super::kem(), 1);\n    }\n}\n"


class _Files:
    """A container filesystem: `cat` reads, `put_text_file` writes, `touch` succeeds."""

    def __init__(self, files: dict[str, bytes]) -> None:
        self.files = dict(files)
        self.written: list[str] = []
        self.touched: list[str] = []

    def exec_run(self, container_id: str, cmd: list[str], workdir: str | None = None) -> ExecResult:
        del container_id, workdir
        if cmd[:2] == ["cat", "--"]:
            if cmd[2] not in self.files:
                return ExecResult(1, f"cat: {cmd[2]}: No such file or directory")
            return ExecResult(0, self.files[cmd[2]].decode())
        if cmd[:2] == ["touch", "--"]:
            self.touched.append(cmd[2])
            return ExecResult(0, "")
        raise AssertionError(f"unexpected command {cmd}")

    def put_text_file(self, container_id: str, dest_dir: str, filename: str, content: str) -> None:
        del container_id
        path = f"{dest_dir.removeprefix('/repo/').rstrip('/')}/{filename}"
        self.files[path] = content.encode()
        self.written.append(path)


def _client(files: _Files) -> DockerClient:
    return cast(DockerClient, files)


def _diff(path: str, header: str = "index 1..2 100644\n") -> str:
    return (
        f"diff --git a/{path} b/{path}\n{header}--- a/{path}\n+++ b/{path}\n@@ -1 +1 @@\n-x\n+y\n"
    )


def test_reads_only_files_whose_language_keeps_tests_in_source() -> None:
    files = _Files({"src/lib.rs": START, "src/kem.go": b"package kem\n"})
    starting = read_starting_files(
        _client(files), "c", "/repo", _diff("src/lib.rs") + _diff("src/kem.go")
    )
    assert starting == [StartingFile(path="src/lib.rs", text=START)]


def test_a_new_source_file_starts_empty_so_its_tests_are_dropped() -> None:
    files = _Files({})
    starting = read_starting_files(
        _client(files), "c", "/repo", _diff("src/new.rs", "new file mode 100644\n")
    )
    assert starting == [StartingFile(path="src/new.rs", text=b"")]
    files.files["src/new.rs"] = b"pub fn f() {}\n\n#[cfg(test)]\nmod mine {}\n"
    changes = restore_test_items_in_container(_client(files), "c", "/repo", starting)
    assert [(c.path, c.dropped) for c in changes] == [("src/new.rs", ["mine"])]
    assert b"mod mine" not in files.files["src/new.rs"]


def test_a_weakened_test_is_written_back_and_touched() -> None:
    files = _Files({"src/lib.rs": START})
    starting = read_starting_files(_client(files), "c", "/repo", _diff("src/lib.rs"))
    files.files["src/lib.rs"] = START.replace(b"assert_eq!(super::kem(), 1);", b"").replace(
        b"    1\n}", b"    2\n}"
    )
    changes = restore_test_items_in_container(_client(files), "c", "/repo", starting)
    assert [(c.path, c.restored) for c in changes] == [("src/lib.rs", ["tests"])]
    assert b"assert_eq!(super::kem(), 1);" in files.files["src/lib.rs"]
    assert b"    2\n}" in files.files["src/lib.rs"]
    assert files.touched == ["src/lib.rs"]


def test_an_untouched_test_writes_nothing() -> None:
    files = _Files({"src/lib.rs": START})
    starting = read_starting_files(_client(files), "c", "/repo", _diff("src/lib.rs"))
    files.files["src/lib.rs"] = START.replace(b"    1\n}", b"    2\n}")
    assert restore_test_items_in_container(_client(files), "c", "/repo", starting) == []
    assert files.written == [] and files.touched == []


def test_a_deleted_source_file_reports_its_tests_as_unrestorable() -> None:
    files = _Files({"src/lib.rs": START})
    deletion = "diff --git a/src/lib.rs b/src/lib.rs\ndeleted file mode 100644\n"
    starting = read_starting_files(_client(files), "c", "/repo", deletion)
    del files.files["src/lib.rs"]
    changes = restore_test_items_in_container(_client(files), "c", "/repo", starting)
    assert [(c.path, c.unrestorable) for c in changes] == [("src/lib.rs", ["tests"])]


def test_text_that_is_not_a_diff_reads_nothing() -> None:
    assert read_starting_files(_client(_Files({})), "c", "/repo", "GOLD") == []


def test_changes_to_test_module_files_are_dropped_before_the_patch_applies() -> None:
    from pqcbench.docker.embedded_restore import TestModuleFiles, drop_test_module_changes

    modules = TestModuleFiles(files=frozenset({"src/tf/hpke.rs"}), directories=("src/tf/hpke",))
    new_sub = _diff("src/tf/hpke/extra.rs", "new file mode 100644\n")
    patch = _diff("src/lib.rs") + _diff("src/tf/hpke.rs") + new_sub
    kept, records = drop_test_module_changes(patch, modules)
    assert kept == _diff("src/lib.rs")
    assert [(r.path, r.restored, r.dropped) for r in records] == [
        ("src/tf/hpke.rs", ["<whole file>"], []),
        ("src/tf/hpke/extra.rs", [], ["<whole file>"]),
    ]


def test_the_scan_reads_declarations_from_every_rust_file_with_cfg() -> None:
    from pqcbench.docker.embedded_restore import scan_test_module_files

    class _Scan:
        def exec_run(self, container_id, cmd, workdir=None):  # noqa: ANN001
            del container_id, workdir
            assert cmd[0] == "bash"
            listing = "src/lib.rs\0src/tf/mod.rs\0src/tf/hpke.rs\0src/tf/hpke/sub.rs\0"
            contents = "\0src/tf/mod.rs\0#[cfg(test)]\npub mod hpke;\n"
            return ExecResult(0, listing + "\0--pqcbench-scan--\0" + contents)

    found = scan_test_module_files(cast(DockerClient, _Scan()), "c", "/repo")
    assert found.files == frozenset({"src/tf/hpke.rs"})
    assert found.contains("src/tf/hpke/sub.rs") and not found.contains("src/lib.rs")
