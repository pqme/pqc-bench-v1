"""Public contract tests: a hand-authored diff (see `Instance.contract_test_path`) that adds
one or more new test files pinning down the API surface — class/method/constant names — a
migration must expose, shown to the agent as a reference hint (never applied to its
checkout) and checked here to actually pass against `gold_patch` before it's trusted.

Deliberately separate from `discover.py`: that module measures `fail_to_pass`/`none_to_pass`/
`pass_to_pass`, the fields that drive real scoring. A contract test never contributes to any
of those — it's a fixed guide file, not a graded test — so checking it is its own, simpler
step (one gold-only build/run, not a two-checkpoint diff).
"""

# pylint: disable=duplicate-code
# check_contract's prepare_instance(...) call shape necessarily echoes discover.py's and
# scorer/patch_scorer.py's — all three just forward to the same function with matching
# required args; extracting a wrapper for a 5-line call isn't worth the indirection.

from __future__ import annotations

import re

from pydantic import BaseModel, ConfigDict

from pqcbench.authoring.diff_split import file_path_of_block, split_diff_files
from pqcbench.docker.client import DockerClient
from pqcbench.docker.runner import prepare_instance, run_tests, unique_image_tag
from pqcbench.docker.surefire import parse_surefire_reports
from pqcbench.schema import Environment, Instance

_NEW_FILE_MARKER = "\nnew file mode "
_HUNK_HEADER_RE = re.compile(r"^@@ .* @@.*\n", re.MULTILINE)
_JAVA_TEST_ROOT_RE = re.compile(r"(?:^|/)src/(?:test|main)/java/(?P<qualified>.+)\.java$")
# pytest's junit-xml `classname` for a test in `tests/test_foo.py::SomeClass::test_bar` is
# the dotted module path (`tests.test_foo`) followed by the class name — mirrors how the
# Java regex above reads a FQCN straight off the file path, just with an extra step to pull
# the class name(s) out of the file's own content instead of its path.
_PYTHON_TEST_FILE_RE = re.compile(r"(?:^|/)(?P<module>tests?/.+)\.py$")
_PYTHON_CLASS_RE = re.compile(r"^class\s+(\w+)", re.MULTILINE)
# cargo2junit (the JUnit-XML producer for `cargo test`, see rustls-cargo.yaml) splits a
# libtest test name on "::", using everything but the last segment as `classname` and the
# last segment as `name` (verified against cargo2junit's own `split_name` in `src/main.rs`).
# A `#[test] fn` declared at the top level of an integration test file under `tests/*.rs`
# has no "::" in its libtest name at all, which would produce an *empty* classname — and
# `parse_surefire_xml` silently drops any testcase with an empty classname. So every Rust
# test file added by a contract/enrichment patch here must wrap its tests in a top-level
# `mod <name> { ... }` block; the classname pytest/Surefire-style tooling later matches
# against is that module name, not the file path (unlike Java/Python above, where the
# classname is derived from the path itself).
_RUST_TEST_FILE_RE = re.compile(r"(?:^|/)tests/.+\.rs$")
_RUST_MOD_RE = re.compile(r"^mod\s+(\w+)\s*\{", re.MULTILINE)
# Catch2's own JUnit reporter (`catch_reporter_junit.cpp`) defaults every testcase's
# `classname` to the literal string "global" unless the binary was run with
# `--filenames-as-tags` (`-#`), in which case every TEST_CASE is auto-tagged
# `[#<source-file-basename-without-extension>]` (`TestCaseInfo::addFilenameTag`,
# `extractFilenamePart` — directory and extension both stripped) and that basename becomes
# the classname. A literal `"[#some_name]"` string written directly in a TEST_CASE's own
# tag argument does NOT work the same way and will abort the whole binary at test-discovery
# time: Catch2's tag-string parser (`enforceNotReservedTag`) hard-rejects any tag starting
# with a non-alphanumeric character other than the small fixed set of built-in special tags
# (`!throws`, `!mayfail`, `!shouldfail`, `!nonportable`, `!benchmark`) — confirmed via a
# real build failing outright with "Tag name: [#mlkem_contract] is not allowed" until
# switched to `--filenames-as-tags`. mlspp's own CMake convention
# (`lib/hpke/test/CMakeLists.txt`) is `file(GLOB ... ${CMAKE_CURRENT_SOURCE_DIR}/*.cpp)` —
# flat, non-recursive — so a new test file has to sit directly inside a `test/` directory.
#
# The classname this produces isn't just the bare basename, though: Catch2's JUnit
# reporter also prefixes it with `Config::name()` + '.' whenever that's non-empty
# (`className = m_config->name() + '.' + className`), and `Config::name()` itself falls
# back to the *test binary's own executable name* (`processName`, from `argv[0]`) whenever
# `--name` isn't passed on the command line — which nothing here ever does. Confirmed
# against a real run: `hpke_test`'s actual JUnit output reports
# `classname="hpke_test.mlkem_contract"`, not bare `"mlkem_contract"`. That executable
# name is environment/CMake-target configuration (`mlspp-cmake.yaml`'s `TEST_APP_NAME`),
# not something visible from an isolated contract-patch diff — the exact same problem Go's
# full package import path has above, solved the same way: record the bare basename
# (prefixed `"cpp:"` to stay distinguishable, mirroring `"go:"`) and match a real
# classname by suffix (`.`-joined, not `/`-joined) in `check_contract` instead of requiring
# an exact match.
#
# Plain C (`.c`) shares the same basename convention under CTest: `ctest --output-junit`
# reports each testcase's `classname` as its CTest test name, so a C contract file is
# recognized here as long as the instance's `environment.yaml` builds it and registers it
# via `add_test(<basename> ...)` (see `libssh2-libssh2-3ba252e2`'s `build_command` — a project
# whose `tests/CMakeLists.txt` lists tests explicitly never picks up a new file on its own).
_CPP_TEST_FILE_RE = re.compile(r"(?:^|/)tests?/(?P<basename>[^/]+)\.(?:c|cpp|cc|cxx)$")

# gotestsum's JUnit `classname` for a Go test is the full package *import path*
# (`golang.org/x/crypto/ssh`), which an isolated contract-patch diff can't reproduce
# exactly (see CONTRACT_PATCH_GUIDE.md's Rule 0) — it depends on the module's `go.mod`
# declaration, not visible outside the real repo checkout. So a Go entry is recorded as its
# repo-relative *directory* instead of an exact classname (prefixed "go:" to stay
# distinguishable from the other languages' exact-match names, since a bare directory could
# otherwise collide with a real FQCN/dotted-path/mod name) and matched by suffix in
# `check_contract` — any real classname ending in "/<dir>" (or equal to it, for a
# single-segment module) is a match. Root-of-module files aren't supported (no directory
# component to key off), since nothing in this repo's instances needs one yet.
_GO_TEST_FILE_RE = re.compile(r"(?:^|/)(?P<dir>.+)/[^/]+_test\.go$")

# Node's own `--test-reporter=junit` (see docker/surefire.py's `_TEST_CLASSNAME_SENTINEL`)
# reports every testcase's `classname` as the literal string "test", with the real
# `describe()` block name only ever landing on the enclosing `<testsuite name="...">` —
# `surefire.py`'s `_walk` substitutes that suite name back in for the sentinel, so a
# describe() block's own name string *is* the classname a contract test needs to match. A
# `test()` with no enclosing `describe()` can't be targeted this way at all (its classname
# stays the generic sentinel, indistinguishable from any other top-level test in the same
# run) — so, unlike every other language above, a JS/TS contract test file's assertions
# must all live inside at least one `describe(<literal string>, () => { ... })` block (or
# its exact alias `suite(...)` — `node:test` exports `describe`/`suite` as the very same
# function object, confirmed via `node -e "require('node:test').describe ===
# require('node:test').suite"`, so the reporter can't tell them apart and this regex
# shouldn't either; `test`/`it` are the same kind of alias pair, but that one doesn't matter
# here since individual test names are read from the real JUnit XML at check time, never
# parsed out of source text the way a describe/suite block's name has to be).
# mocha's `xunit` reporter needs no substitution: its `classname` is the enclosing
# describe()'s full title, so a contract file with one top-level describe() matches too.
# Plain `.mjs`/`.cjs`/`.js` suits a repo whose tests run outside `tsc` (see
# `ngchain-ngchain-js`'s `environment.yaml`); `.ts`/`.mts`/`.cts` suits one whose suite is
# TypeScript run through a loader such as ts-node or tsx (activeledger's mocha suite).
_NODE_TEST_FILE_RE = re.compile(r"(?:^|/)tests?/.+\.test\.[mc]?[jt]s$")
_NODE_DESCRIBE_RE = re.compile(r"""(?:describe|suite)\(\s*['"]([^'"]+)['"]""")

# JunitXml.TestLogger (the .NET `dotnet test` JUnit logger, see sshnet-ssh-net-cb190322's
# environment.yaml) reports an MSTest test's `classname` as its fully-qualified class name,
# `<namespace>.<Class>`, so a C# contract file's names come from its own `namespace` and
# `class` declarations, like Python's class names do above. SDK-style test projects compile
# every `.cs` file under the project directory, so the file only has to sit somewhere
# under `test(s)/`.
_CSHARP_TEST_FILE_RE = re.compile(r"(?:^|/)tests?/.+\.cs$")
_CSHARP_NAMESPACE_RE = re.compile(r"^\s*namespace\s+([\w.]+)", re.MULTILINE)
_CSHARP_CLASS_RE = re.compile(
    r"^\s*(?:(?:public|internal|sealed|static|partial)\s+)*class\s+(\w+)", re.MULTILINE
)

# Gradle's JUnit XML reports a Kotlin test's `classname` as `<package>.<Class>` from the
# file's own `package` declaration, which needn't match its path: kage declares some test
# classes in `kage.kage.*` under `src/test/kotlin/kage/`. So, like C#, the names come from
# the file's `package` and `class` declarations, and the file only has to sit under
# `src/test/kotlin/` (Gradle's default test source set for the Kotlin JVM plugin).
_KOTLIN_TEST_FILE_RE = re.compile(r"(?:^|/)src/test/kotlin/.+\.kt$")
_KOTLIN_PACKAGE_RE = re.compile(r"^\s*package\s+([\w.]+)", re.MULTILINE)
_KOTLIN_CLASS_RE = re.compile(
    r"^\s*(?:(?:public|internal|private|open|abstract|data|sealed)\s+)*class\s+(\w+)",
    re.MULTILINE,
)


# rspec_junit_formatter reports every example's `classname` as its spec file's path with the
# extension dropped and `/` turned into `.` (`spec/foo_spec.rb` -> `spec.foo_spec`), whatever
# its `describe` blocks say. So a Ruby contract's name is its path alone, which only works
# when rspec runs from the repo root (iodine's does). The file must be a `*_spec.rb` under
# `spec/`, RSpec's default pattern.
_RUBY_SPEC_FILE_RE = re.compile(r"^(?P<path>(?:.+/)?spec/.+_spec)\.rb$")


def extract_new_file_contents(patch_text: str) -> dict[str, str]:
    """`{path: content}` for every file a diff *adds* (has a `new file mode` header) — the
    contract patch is expected to be nothing but new files, but a diff that also touches an
    existing file just has that file skipped here rather than raising."""
    contents: dict[str, str] = {}
    for block in split_diff_files(patch_text):
        if _NEW_FILE_MARKER not in block:
            continue
        path = file_path_of_block(block)
        hunks = _HUNK_HEADER_RE.split(block)[1:]
        lines = [line[1:] for hunk in hunks for line in hunk.splitlines() if line.startswith("+")]
        contents[path] = "\n".join(lines) + "\n"
    return contents


def contract_test_class_names(patch_text: str) -> tuple[str, ...]:
    """Fully-qualified test class names for every new test file a contract patch adds, in
    whichever report-`classname` convention its language uses: Java FQCN derived from the
    file's `src/{main,test}/java/...` path, Python's `dotted.module.ClassName` (module
    path from the file's `tests/...` path, class name(s) parsed out of the added content),
    or Rust's `mod` name(s) declared at the top level of a `tests/*.rs` integration test
    file (cargo2junit's classname for a libtest name — see `_RUST_MOD_RE`'s comment), a
    Go `*_test.go` file's directory (`"go:<dir>"`, matched by suffix — see
    `_GO_TEST_FILE_RE`'s comment), a C++/Catch2 `test/*.cpp` or C/CTest `test/*.c` file's
    own basename (`"cpp:<basename>"`, also matched by suffix — see `_CPP_TEST_FILE_RE`'s
    comment), a JS/TS `test(s)/*.test.{js,mjs,ts,...}` file's `describe()` block name(s) (see
    `_NODE_TEST_FILE_RE`'s comment for why the file must use `describe()` at all), or a C#
    `test(s)/**/*.cs` file's `<namespace>.<Class>` name(s) (see `_CSHARP_TEST_FILE_RE`'s
    comment), a Kotlin `src/test/kotlin/**/*.kt` file's `<package>.<Class>` name(s) (see
    `_KOTLIN_TEST_FILE_RE`'s comment), or a Ruby `spec/**/*_spec.rb` file's dotted path (see
    `_RUBY_SPEC_FILE_RE`'s comment)."""
    names = []
    for path, content in extract_new_file_contents(patch_text).items():
        java_match = _JAVA_TEST_ROOT_RE.search(path)
        if java_match:
            names.append(java_match["qualified"].replace("/", "."))
            continue
        python_match = _PYTHON_TEST_FILE_RE.search(path)
        if python_match:
            module = python_match["module"].replace("/", ".")
            names.extend(f"{module}.{cls}" for cls in _PYTHON_CLASS_RE.findall(content))
            continue
        if _RUST_TEST_FILE_RE.search(path):
            names.extend(_RUST_MOD_RE.findall(content))
            continue
        go_match = _GO_TEST_FILE_RE.search(path)
        if go_match:
            names.append(f"go:{go_match['dir']}")
            continue
        cpp_match = _CPP_TEST_FILE_RE.search(path)
        if cpp_match:
            names.append(f"cpp:{cpp_match['basename']}")
            continue
        if _NODE_TEST_FILE_RE.search(path):
            names.extend(_NODE_DESCRIBE_RE.findall(content))
            continue
        if _CSHARP_TEST_FILE_RE.search(path):
            namespace = _CSHARP_NAMESPACE_RE.search(content)
            prefix = f"{namespace[1]}." if namespace else ""
            names.extend(f"{prefix}{cls}" for cls in _CSHARP_CLASS_RE.findall(content))
            continue
        if _KOTLIN_TEST_FILE_RE.search(path):
            package = _KOTLIN_PACKAGE_RE.search(content)
            prefix = f"{package[1]}." if package else ""
            names.extend(f"{prefix}{cls}" for cls in _KOTLIN_CLASS_RE.findall(content))
            continue
        ruby_match = _RUBY_SPEC_FILE_RE.search(path)
        if ruby_match:
            names.append(ruby_match["path"].replace("/", "."))
    return tuple(names)


def format_contract_reference(patch_text: str) -> str:
    """Render a contract patch's new file contents as a labeled reference block suitable for
    embedding in the agent's prompt — never the patch itself, since the agent's checkout
    never has it applied and a raw diff would be a confusing (and easy to misread as
    directly appliable) thing to hand it."""
    contents = extract_new_file_contents(patch_text)
    if not contents:
        return ""
    sections = "\n\n".join(f"# {path}\n```\n{content}```" for path, content in contents.items())
    return (
        "PUBLIC CONTRACT TEST (reference only — this is NOT applied to your checkout and "
        "will NOT be graded; it exists to show you the class/method/constant names your "
        "implementation is expected to expose so this would compile and pass). This "
        "describes ONLY the new API surface needed for the task above — it does not "
        "describe or require any other change. Do not use it as a template to rewrite, "
        "reformat, or replace existing files/methods/classes that aren't part of that new "
        "surface; touch only what the task actually requires, leave everything else "
        "exactly as it is:\n\n"
        f"{sections}"
    )


def _join_patches(first: str, second: str) -> str:
    """Two unified diffs as one multi-file patch, with a newline between them if `first`
    doesn't end in one."""
    if first and not first.endswith("\n"):
        first += "\n"
    return first + second


class ContractCheckResult(BaseModel):
    """The outcome of checking a contract patch against `gold_patch`."""

    model_config = ConfigDict(frozen=True)

    passed: bool
    test_ids: tuple[str, ...]
    results: dict[str, bool]


def check_contract(  # pylint: disable=too-many-arguments
    instance: Instance,
    env: Environment,
    client: DockerClient,
    *,
    gold_patch_text: str,
    contract_patch_text: str,
    test_patch_text: str = "",
    github_token: str | None = None,
) -> ContractCheckResult:
    """Apply `gold_patch_text`, then `test_patch_text` with `contract_patch_text`, run the full
    suite, and confirm every test in a class the contract patch introduced passed: the gold
    checkpoint `discover-tests` measures, plus the contract. The test patch matters where a
    language compiles a package's tests as one unit and gold changes a signature that the
    held-out tests update: a Go contract sits in a package whose existing test files call a
    function with the signature gold removes, so without the test patch the package doesn't
    compile and the contract can't run. Raises `ValueError`
    if the patch doesn't add any recognizable test class (Java under `src/*/java/`, Python
    under `tests/`, Rust under `tests/*.rs`, a Go `*_test.go` file, a C++/Catch2
    `test(s)/*.cpp` or C/CTest `test(s)/*.c` file, a JS/TS
    `test(s)/*.test.{js,mjs,ts,...}` file with a `describe()` block, a C# `.cs` file under
    `test(s)/` with a `class`, a Kotlin `.kt` file under `src/test/kotlin/` with a `class`,
    or a Ruby `*_spec.rb` file under `spec/`) — a check that
    finds nothing to check is a bug in the contract patch, not a pass.
    `github_token` authenticates the clone for a private mirror repo — see
    `prepare_instance`'s docstring for why it's a plain parameter, not fetched here."""
    class_names = contract_test_class_names(contract_patch_text)
    if not class_names:
        raise ValueError(
            "contract patch adds no recognizable *.java file under src/*/java/, "
            "*.py file under tests/, *.rs file under tests/ with a top-level `mod`, "
            "*_test.go file under a subdirectory, *.c/*.cpp file under test(s)/, "
            "*.test.{js,mjs,ts,...} file under test(s)/ with a describe() block, *.cs file "
            "under test(s)/ with a class, *.kt file under src/test/kotlin/ with a class, or "
            "*_spec.rb file under spec/"
        )
    exact_names = {name for name in class_names if not name.startswith(("go:", "cpp:"))}
    go_dirs = {name.removeprefix("go:") for name in class_names if name.startswith("go:")}
    cpp_basenames = {name.removeprefix("cpp:") for name in class_names if name.startswith("cpp:")}

    def _classname_matches(classname: str) -> bool:
        if classname in exact_names:
            return True
        if any(classname == go_dir or classname.endswith(f"/{go_dir}") for go_dir in go_dirs):
            return True
        return any(
            classname == basename or classname.endswith(f".{basename}")
            for basename in cpp_basenames
        )

    image_tag = unique_image_tag(f"pqcbench-contract-{instance.id}")
    try:
        prepare_instance(
            instance,
            env,
            client,
            gold_patch_text=gold_patch_text,
            test_patch_text=_join_patches(test_patch_text, contract_patch_text),
            image_tag=image_tag,
            github_token=github_token,
        )
        all_results = parse_surefire_reports(run_tests(image_tag, env, client, instance))
    finally:
        client.remove_image(image_tag)

    results = {
        test_id: passed
        for test_id, passed in all_results.items()
        if _classname_matches(test_id.split("#", 1)[0])
    }
    return ContractCheckResult(
        passed=bool(results) and all(results.values()),
        test_ids=tuple(sorted(results)),
        results=results,
    )
