"""Splitting a unified multi-file diff into gold (non-test), test, and ignored changes.

Pure text processing, no network access — kept separate from `github_source.py` so it's
unit-testable without mocking `gh`/HTTP.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict, Field

_FILE_HEADER_RE = re.compile(r"^diff --git a/(?P<a>.*?) b/(?P<b>.*?)$", re.MULTILINE)

_HUNK_HEADER_RE = re.compile(
    r"^@@ -(?P<old_start>\d+)(?:,(?P<old_len>\d+))? "
    r"\+(?P<new_start>\d+)(?:,(?P<new_len>\d+))? @@(?P<heading>.*)$"
)

# Rust's dominant test convention is an inline `#[cfg(test)] mod tests { ... }` block in the
# same file as the code it tests, not a separate file/path — invisible to any path-based
# classifier like `DEFAULT_TEST_PATTERNS` above. `_strip_rust_inline_tests` below finds such
# a module at hunk/line granularity instead, for `.rs` files only, and drops it.
_RUST_CFG_TEST_RE = re.compile(r"^\s*#\[cfg\(test\)\]\s*$")
_RUST_MOD_OPEN_RE = re.compile(r"^\s*(pub(\(\w+\))?\s+)?mod\s+\w+\s*\{")
# Further attributes may sit between `#[cfg(test)]` and `mod`: orion's ML-DSA has
# `#[cfg(test)] #[cfg(feature = "safe_api")] mod test_hint { ... }`.
_RUST_ATTRIBUTE_RE = re.compile(r"^\s*#\[.*\]\s*$")

# Path/filename conventions for test files across the languages seen in real PQC-migration
# patches so far (Java, Go, Rust, Python, JS/TS, Kotlin, Ruby). Not exhaustive by design —
# `--test-pattern` on `pqcbench ingest` adds more without editing this list.
DEFAULT_TEST_PATTERNS: tuple[str, ...] = (
    r"(^|/)tests?/",
    r"(^|/)testdata/",
    r"(^|/)__tests__/",
    r"(^|/)spec/",
    r"[A-Za-z0-9]+Tests?\.java$",
    r"[A-Za-z0-9]+Tests?\.kt$",
    r"_test\.go$",
    r"_test\.py$",
    r"(^|/)test_[A-Za-z0-9_]+\.py$",
    r"\.test\.[jt]sx?$",
    r"\.spec\.[jt]sx?$",
    # Node/TS also has a "standalone script" test convention with no framework at all — a
    # plain `test-<name>.mjs` (or `.js`/`.cjs`/`.ts`) run directly via `node`, not living
    # under a `test(s)/`/`__tests__/` directory and not named `*.test.*`/`*.spec.*`. Caught
    # against the real `ngchain-ngchain-js` instance: its `packages/sdk/test-pq.mjs` (a
    # bare `node test-pq.mjs` PQ-vector-vs-ngcore comparison script) fell through every
    # other pattern above and was wrongly classified as gold instead of test.
    r"(^|/)test[-_][A-Za-z0-9_-]*\.[mc]?[jt]sx?$",
    r"_test\.rs$",
    r"(^|/)tests\.rs$",
    r"_?[Ss]pec\.rb$",
    # Test fixtures, not just test code: a hidden test that reads a fixture the gold patch
    # adds (a recorded session, a KAT key file) is unpassable if that fixture lands in
    # gold_patch, since the agent can't reproduce its exact bytes. `testdata/` is Go's
    # standard fixture directory (golang-crypto-c96bba2c's recorded OpenSSH session
    # `ssh/testdata/Client-KEX-mlkem768x25519-sha256`); `vectors/` holds test vectors
    # (pyca-cryptography-437507d1's `vectors/cryptography_vectors/.../mlkem768.{der,pem}`).
    r"(^|/)testdata/",
    r"(^|/)vectors/",
)

# CI/third-party-service config paths, dropped from both gold and test patches regardless
# of which commit in an instance's history introduced the change. Matters for `pqcbench
# mirror`'s CI-cleanup commit in particular: without this, its file deletions would land in
# gold_patch and wrongly imply the agent must also delete CI config to reproduce the fix.
# Keep in sync with `ci_cleanup.DEFAULT_CI_PATTERNS` (same intent, different match style:
# exact filesystem paths there for `git rm`, regexes here over diff paths).
DEFAULT_IGNORE_PATTERNS: tuple[str, ...] = (
    r"^\.github/workflows/",
    r"^\.travis\.yml$",
    r"^\.circleci/",
    r"^azure-pipelines\.yml$",
    r"(^|/)Jenkinsfile$",
    r"^\.gitlab-ci\.yml$",
    r"^bitbucket-pipelines\.yml$",
    r"^\.appveyor\.yml$",
    r"^\.?codecov\.yml$",
    r"^\.github/dependabot\.yml$",
    r"^sonar-project\.properties$",
    r"^\.drone\.yml$",
    r"^cloudbuild\.yaml$",
)


class DiffSplit(BaseModel):
    """The result of partitioning a diff's files into gold (non-test), test, and ignored
    (CI/third-party-service config, dropped entirely) changes."""

    model_config = ConfigDict(frozen=True)

    gold_patch: str
    test_patch: str
    gold_paths: tuple[str, ...]
    test_paths: tuple[str, ...]
    ignored_paths: tuple[str, ...] = ()
    dropped_test_module_paths: tuple[str, ...] = Field(
        default=(),
        description="`.rs` files whose purely-added inline `#[cfg(test)]` module was cut out "
        "of the gold patch and dropped (see `_strip_rust_inline_tests`): neither held out "
        "nor graded.",
    )


def split_diff_files(diff_text: str) -> list[str]:
    """Split a multi-file unified diff into per-file blocks, each starting with its own
    'diff --git' header line and running up to (not including) the next one."""
    if not diff_text.strip():
        return []
    starts = [m.start() for m in _FILE_HEADER_RE.finditer(diff_text)]
    if not starts:
        raise ValueError("no 'diff --git' headers found; not a unified multi-file diff")
    starts.append(len(diff_text))
    return [diff_text[starts[i] : starts[i + 1]] for i in range(len(starts) - 1)]


def file_path_of_block(block: str) -> str:
    """The (post-change) path a single-file diff block applies to.

    Uses the 'b/' side of the 'diff --git' header, which is the new path for renames and
    the original path for both ordinary edits and deletions (git still repeats it there;
    only the '+++' line becomes '/dev/null' for a deletion).
    """
    match = _FILE_HEADER_RE.match(block)
    if not match:
        raise ValueError("diff block does not start with a 'diff --git' header")
    return match["b"]


def old_path_of_block(block: str) -> str:
    """The pre-change path a single-file diff block applies to: the 'a/' side of its 'diff
    --git' header, which differs from `file_path_of_block` only for a rename."""
    match = _FILE_HEADER_RE.match(block)
    if not match:
        raise ValueError("diff block does not start with a 'diff --git' header")
    return match["a"]


def is_new_file_block(block: str) -> bool:
    """Whether a single-file diff block creates its file (`new file mode`)."""
    return re.search(r"^new file mode ", block, re.MULTILINE) is not None


def is_deleted_file_block(block: str) -> bool:
    """Whether a single-file diff block deletes its file (`deleted file mode`)."""
    return re.search(r"^deleted file mode ", block, re.MULTILINE) is not None


TEST_FILE_CHANGE_KINDS = ("added", "modified", "deleted", "renamed")


class TestFileChange(BaseModel):
    """One file a submission changed, by kind: what `scorer.patch_scorer.strip_test_changes`
    records for each test file whose change it discards."""

    __test__ = False  # not a pytest test class, despite the name
    model_config = ConfigDict(frozen=True, extra="forbid")

    path: str = Field(description="The file's path after the change (its path, unless renamed).")
    change: str = Field(description="One of TEST_FILE_CHANGE_KINDS.")
    old_path: str | None = Field(
        default=None, description="The path before a rename; None for any other change."
    )


def file_change_of_block(block: str) -> TestFileChange:
    """What a single-file diff block does to its file: `added`, `deleted`, `renamed` (its
    'a/' and 'b/' paths differ; a rename that also edits the file is still a rename) or
    `modified`."""
    old_path, new_path = old_path_of_block(block), file_path_of_block(block)
    if is_new_file_block(block):
        return TestFileChange(path=new_path, change="added")
    if is_deleted_file_block(block):
        return TestFileChange(path=old_path, change="deleted")
    if old_path != new_path:
        return TestFileChange(path=new_path, change="renamed", old_path=old_path)
    return TestFileChange(path=new_path, change="modified")


def is_test_path(path: str, extra_patterns: Sequence[str] = ()) -> bool:
    """Whether `path` looks like a test file, per `DEFAULT_TEST_PATTERNS` plus any
    caller-supplied additional regexes."""
    return any(re.search(pattern, path) for pattern in (*DEFAULT_TEST_PATTERNS, *extra_patterns))


def is_ignored_path(path: str, extra_patterns: Sequence[str] = ()) -> bool:
    """Whether `path` is CI/third-party-service config that should be dropped from both
    gold and test patches, per `DEFAULT_IGNORE_PATTERNS` plus any caller-supplied regexes."""
    return any(re.search(pattern, path) for pattern in (*DEFAULT_IGNORE_PATTERNS, *extra_patterns))


# Dependency-manifest basenames across the ecosystems this repo has real instances for so
# far (Maven, pip, Cargo, Go, npm) — matched by basename, not a path regex, since these
# filenames are only ever used for exactly this purpose (unlike test files' variety of
# directory conventions). Extend when a new ecosystem's instance actually needs it, not
# speculatively (same principle as `docker/surefire.py`'s one-parser-per-real-instance
# rule). `.gitmodules` is included here (not just per-instance `Instance.dependency_paths`
# below) because it's a basename that's *always* pure submodule-declaration boilerplate,
# never a language's real gold logic, regardless of repo — unlike e.g. `CMakeLists.txt`,
# which is too generic a basename to safely blanket-classify this way (a future C++
# instance's actual fix could legitimately need the agent to edit one).
DEPENDENCY_MANIFEST_FILENAMES: frozenset[str] = frozenset(
    {
        "pom.xml",
        "requirements.txt",
        "pyproject.toml",
        "Cargo.toml",
        "go.mod",
        "package.json",
        ".gitmodules",
    }
)
# Lock files: mechanically regenerated by the toolchain from the manifest above, never
# hand-edited. Blocked from an agent's own submission exactly like the manifest is (see
# scorer/patch_scorer.py), but never shown as prompt reference text (`_user_prompt` only
# wants the human-meaningful manifest diff) — kept as a separate set from
# `DEPENDENCY_MANIFEST_FILENAMES` for that reason.
DEPENDENCY_LOCK_FILENAMES: frozenset[str] = frozenset({"Cargo.lock", "go.sum", "package-lock.json"})
DEPENDENCY_FILENAMES: frozenset[str] = DEPENDENCY_MANIFEST_FILENAMES | DEPENDENCY_LOCK_FILENAMES

# Vendored-dependency directories: a whole subtree of copied/checked-out third-party source
# living in the repo, rather than a single manifest/lock file — matched by path prefix, not
# basename, since these are directory conventions, not filenames. Same treatment as a lock
# file (blocked from an agent's own submission, pre-applied on its behalf, never shown as
# prompt reference text — see `extract_dependency_manifest_patch`): nothing under one of
# these is hand-edited, and a real migration's own gold logic never lives inside a copied
# dependency's source tree. One directory per real ecosystem convention, not a guess — e.g.
# `third_party/` is exactly where `cisco-mlspp-c3d640ce`'s own `third_party/liboqs` (a
# git-submodule gitlink) and `third_party/CMakeLists.txt` (the wiring that pulls it into the
# CMake build) already live, previously requiring two manual `Instance.dependency_paths`
# entries this now covers automatically. Deliberately excludes generic top-level names a
# monorepo could just as easily use for its own first-party code (`packages/`, `lib(s)/`,
# `deps/`) — same reasoning as `CMakeLists.txt` being too generic a basename to blanket-
# classify; those still need a per-instance `extra_paths` entry, same as before.
DEPENDENCY_DIR_PATTERNS: tuple[str, ...] = (
    r"(^|/)vendor/",  # Go modules, PHP/Composer, Ruby/Bundler, Cargo's vendored-sources
    r"(^|/)node_modules/",  # npm/yarn/pnpm
    r"(^|/)bower_components/",  # Bower (older JS)
    r"(^|/)third_party/",  # C/C++ (CMake), also used by this repo's own eval/ code
    r"(^|/)external/",  # CMake FetchContent/ExternalProject convention
    r"(^|/)Godeps/",  # pre-modules Go dependency tool
    r"(^|/)Pods/",  # CocoaPods (Swift/Objective-C)
)


def is_dependency_path(path: str, extra_paths: Sequence[str] = ()) -> bool:
    """Whether `path` is a dependency manifest/lock file, lives under a vendored-dependency
    directory (`DEPENDENCY_DIR_PATTERNS`), or is an exact match against `extra_paths`
    (`Instance.dependency_paths`: per-instance exact repo-relative paths for build-system
    plumbing too generic a basename/directory to blanket-classify globally, e.g. a
    `CMakeLists.txt` hunk that only wires up a new external dependency, or a git-submodule
    gitlink). Used both to reject an agent submission that touches one
    (scorer/patch_scorer.py) and to find the hunks `gold_patch` itself adds, which the
    harness pre-applies on the agent's behalf (docker/sandbox.py, scorer/patch_scorer.py)
    rather than leaving for the agent to reproduce, since a dependency declaration is
    boilerplate, not the migration's actual logic."""
    return (
        path.rsplit("/", 1)[-1] in DEPENDENCY_FILENAMES
        or any(re.search(pattern, path) for pattern in DEPENDENCY_DIR_PATTERNS)
        or path in extra_paths
    )


def extract_dependency_patch(diff_text: str, extra_paths: Sequence[str] = ()) -> str:
    """Every whole-file block `diff_text` touches under a recognized dependency manifest or
    lock filename (or an exact `extra_paths` match — see `is_dependency_path`), concatenated
    verbatim, in file order. Whole-file granularity is enough here (unlike Rust's
    inline-test hunk splitting below): a dependency declaration always lives in its own
    dedicated manifest/lock file, never interleaved with other code in the same file. Used
    to pre-apply `gold_patch`'s dependency changes onto the agent's own sandbox and the
    scoring container — see `docker/sandbox.py` and `scorer/patch_scorer.py`."""
    return "".join(
        block
        for block in split_diff_files(diff_text)
        if is_dependency_path(file_path_of_block(block), extra_paths)
    )


def extract_dependency_manifest_patch(diff_text: str, extra_paths: Sequence[str] = ()) -> str:
    """Like `extract_dependency_patch`, but excludes lock files — for showing the agent a
    human-meaningful reference diff (`inspect_task._user_prompt`); a lock file's diff is
    autogenerated checksum/version noise with nothing for a reader to act on. `extra_paths`
    (`Instance.dependency_paths`) are never lock-like, so every one of them is included
    here exactly like a manifest file."""
    return "".join(
        block
        for block in split_diff_files(diff_text)
        if file_path_of_block(block).rsplit("/", 1)[-1] in DEPENDENCY_MANIFEST_FILENAMES
        or file_path_of_block(block) in extra_paths
    )


def _find_rust_test_span(new_content_lines: Sequence[str]) -> tuple[int, int] | None:
    """The (start, end) inclusive index range in `new_content_lines` (a hunk's resulting
    file lines, no diff markers) covered by the *first* `#[cfg(test)] mod ... { ... }`
    block, found by brace-counting from the `mod` line — or `None` if there isn't one.
    Other attributes may come between the two lines. `_strip_rust_inline_tests` calls this
    again after each cut, since a file can have more than one test module. Brace-counting
    is a plain substring count, not real Rust parsing (a brace
    inside a string/comment would throw it off) — acceptable here since it only needs to
    work for the actual patches this repo ingests, not arbitrary Rust source.
    """
    for i, line in enumerate(new_content_lines):
        if not _RUST_CFG_TEST_RE.match(line):
            continue
        mod_idx = i + 1
        while mod_idx < len(new_content_lines) and _RUST_ATTRIBUTE_RE.match(
            new_content_lines[mod_idx]
        ):
            mod_idx += 1
        if mod_idx >= len(new_content_lines) or not _RUST_MOD_OPEN_RE.match(
            new_content_lines[mod_idx]
        ):
            continue
        depth = new_content_lines[mod_idx].count("{") - new_content_lines[mod_idx].count("}")
        end = mod_idx
        while depth > 0 and end + 1 < len(new_content_lines):
            end += 1
            depth += new_content_lines[end].count("{") - new_content_lines[end].count("}")
        if depth != 0:
            return None  # unbalanced braces (truncated hunk) — bail out, leave file as gold
        return (i, end)
    return None


def _strip_rust_test_hunk(header: str, body: list[str]) -> tuple[str, list[str], bool]:
    """Remove a purely-added inline `#[cfg(test)]` module (every line in it a `+` line) from
    one hunk of a `.rs` file's diff. Returns `(header, body, stripped)`, with the header's
    new-side line count adjusted; unchanged (`stripped=False`) if the hunk has no such
    module, or the module isn't a pure addition (it then stays in gold, see
    `_strip_rust_inline_tests`)."""
    match = _HUNK_HEADER_RE.match(header)
    if not match:
        return header, body, False

    # (index into body, content without its leading marker) for every line present in the
    # hunk's *resulting* (new) file — i.e. context + added lines.
    new_entries = [(idx, raw[1:]) for idx, raw in enumerate(body) if raw.startswith((" ", "+"))]

    span = _find_rust_test_span([content for _, content in new_entries])
    if span is None:
        return header, body, False
    span_indices = {new_entries[i][0] for i in range(span[0], span[1] + 1)}
    if not all(body[i].startswith("+") for i in span_indices):
        return header, body, False
    # An added blank line separating the module from the code above goes with it.
    first = min(span_indices)
    if first > 0 and body[first - 1] == "+":
        span_indices.add(first - 1)

    gold_body = [line for i, line in enumerate(body) if i not in span_indices]
    old_len = (
        0 if match["old_start"] == "0" and not match["old_len"] else int(match["old_len"] or "1")
    )
    gold_new_len = sum(1 for line in gold_body if line.startswith((" ", "+")))
    gold_header = (
        f"@@ -{match['old_start']},{old_len} +{match['new_start']},{gold_new_len} @@"
        f"{match['heading']}"
    )
    return gold_header, gold_body, True


def _parse_hunks(block: str) -> tuple[list[str], list[tuple[str, list[str]]]] | None:
    """Split a diff block into its preamble lines and `(header, body)` per hunk, or `None`
    if it has no hunks at all or contains a "\\ No newline at end of file" marker (not worth
    the extra bookkeeping to handle correctly when splitting — safer to leave the file
    unsplit than risk corrupting it)."""
    lines = block.splitlines(keepends=True)
    header_positions = [i for i, line in enumerate(lines) if line.startswith("@@ ")]
    if not header_positions:
        return None

    preamble = lines[: header_positions[0]]
    hunks: list[tuple[str, list[str]]] = []
    for pos, start in enumerate(header_positions):
        end = header_positions[pos + 1] if pos + 1 < len(header_positions) else len(lines)
        header = lines[start].rstrip("\n")
        body = [line.rstrip("\n") for line in lines[start + 1 : end]]
        if any(line.startswith("\\") for line in body):
            return None
        hunks.append((header, body))
    return preamble, hunks


def _strip_rust_inline_tests(block: str) -> tuple[str, bool]:
    """A `.rs` file's diff block with any purely-added inline `#[cfg(test)]` module cut out
    (`_strip_rust_test_hunk`), and whether one was. The module is dropped, neither kept in
    gold nor held out in `test_patch`, for a new file and an existing one alike.

    Rust's convention puts unit tests inside the source file they test, and that file is
    exactly what the agent writes itself, so such a module can't be graded fairly either way:
    - Kept in gold (what this repo used to do for a brand-new file), `discover-tests` sees
      its tests pass at the gold checkpoint and puts them in `fail_to_pass`, but the agent's
      own version of the file never contains them, so every agent fails tests it was never
      shown (orion needed a `--skip` in its `test_command` to work around this).
    - Held out as a hunk, its line numbers are relative to *gold's* version of the file, so
      at scoring it lands at an arbitrary line of the agent's version. For a new file it
      can't apply at the base checkpoint at all, and `git apply` failing atomically then
      takes every other test in `test_patch` down with it (seen on
      `pyca-cryptography-437507d1`: `fail_to_pass` inflated to 3617 tests instead of 28).

    A module that isn't a pure addition (the migration edits an existing test module) stays
    in gold unchanged; its tests are then only sound to grade if the environment's
    `test_command` leaves them out.
    """
    parsed = _parse_hunks(block)
    if parsed is None:
        return block, False
    preamble, hunks = parsed

    gold_hunks: list[str] = []
    stripped_any = False
    for header, body in hunks:
        gold_header, gold_body, stripped = _strip_rust_test_hunk(header, body)
        again = stripped
        while again:
            gold_header, gold_body, again = _strip_rust_test_hunk(gold_header, gold_body)
        gold_hunks.append("\n".join([gold_header, *gold_body]))
        stripped_any = stripped_any or stripped

    if not stripped_any:
        return block, False
    return "".join(preamble) + "\n".join(gold_hunks) + "\n", True


def split_diff(
    diff_text: str,
    extra_test_patterns: Sequence[str] = (),
    extra_ignore_patterns: Sequence[str] = (),
) -> DiffSplit:
    """Partition a unified diff into a gold patch (non-test files), a test patch (test
    files), and dropped ignored files (CI/third-party-service config) — checked in that
    priority order, so an ignored path is never also counted as gold or test."""
    gold_blocks: list[str] = []
    test_blocks: list[str] = []
    gold_paths: list[str] = []
    test_paths: list[str] = []
    ignored_paths: list[str] = []
    dropped_test_module_paths: list[str] = []

    for block in split_diff_files(diff_text):
        path = file_path_of_block(block)
        if is_ignored_path(path, extra_ignore_patterns):
            ignored_paths.append(path)
        elif is_test_path(path, extra_test_patterns):
            test_blocks.append(block)
            test_paths.append(path)
        elif path.endswith(".rs"):
            gold_block, stripped = _strip_rust_inline_tests(block)
            gold_blocks.append(gold_block)
            gold_paths.append(path)
            if stripped:
                dropped_test_module_paths.append(path)
        else:
            gold_blocks.append(block)
            gold_paths.append(path)

    return DiffSplit(
        gold_patch="".join(gold_blocks),
        test_patch="".join(test_blocks),
        gold_paths=tuple(gold_paths),
        test_paths=tuple(test_paths),
        ignored_paths=tuple(ignored_paths),
        dropped_test_module_paths=tuple(dropped_test_module_paths),
    )
