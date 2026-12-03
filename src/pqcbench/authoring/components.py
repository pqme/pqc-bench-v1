"""Pure helpers for component variants (see `schema.ComponentSpec`): reading a parent's
`components.yaml`, reversing a hole patch into the variant's gold patch, wording the
variant's problem statement, and comparing the variants of one parent.

Nothing here touches Docker or loads an `Instance`; `variant.py` (deriving a variant) and
`validate.py` (loading one) build on it. Which tests exercise a component is never written
down by hand: `pqcbench discover-tests` measures each variant's `fail_to_pass` by running the
suite with that component stubbed, and `component_matrix` only compares those measurements.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import yaml

from pqcbench.authoring.diff_split import file_path_of_block, old_path_of_block, split_diff_files
from pqcbench.schema import Component, ComponentSpec, Instance

COMPONENTS_FILENAME = "components.yaml"
HOLES_DIRNAME = "holes"

_HUNK_HEADER_RE = re.compile(
    r"^@@ -(?P<old>\d+(?:,(?P<old_len>\d+))?) \+(?P<new>\d+(?:,(?P<new_len>\d+))?) @@(?P<rest>.*)$"
)


def hole_file_paths(hole_patch_text: str) -> tuple[str, ...]:
    """The repo-relative paths a hole patch touches, sorted: the files that contain the
    component's stubs, and so the only existing files its real implementation (the reversed
    hole) changes. Both sides of a rename count."""
    paths: set[str] = set()
    for block in split_diff_files(hole_patch_text):
        paths.add(old_path_of_block(block))
        paths.add(file_path_of_block(block))
    return tuple(sorted(paths))


def load_component_spec(instance_dir: Path) -> ComponentSpec:
    """Load and schema-validate `instance_dir/components.yaml`."""
    path = instance_dir / COMPONENTS_FILENAME
    if not path.is_file():
        raise FileNotFoundError(f"no {COMPONENTS_FILENAME} at {path}")
    return ComponentSpec.model_validate(yaml.safe_load(path.read_text()))


def find_component(spec: ComponentSpec, component_id: str) -> Component:
    """The component named `component_id`, or a `ValueError` listing the ones that exist."""
    for component in spec.components:
        if component.id == component_id:
            return component
    known = ", ".join(component.id for component in spec.components)
    raise ValueError(f"no component {component_id!r} in {COMPONENTS_FILENAME} (have: {known})")


def _reverse_path_pair(minus_line: str, plus_line: str) -> list[str]:
    """Reverse a `--- old` / `+++ new` header pair: the new path becomes the `---` line and
    the old one the `+++` line, with `/dev/null` and the `a/` `b/` prefixes following."""

    def retarget(line: str, marker: str, old_prefix: str, new_prefix: str) -> str:
        path = line[4:]
        if path.startswith(old_prefix):
            path = new_prefix + path[len(old_prefix) :]
        return f"{marker} {path}"

    return [retarget(plus_line, "---", "b/", "a/"), retarget(minus_line, "+++", "a/", "b/")]


# File-header lines whose reverse only swaps the keyword at the start of the line.
_HEADER_KEYWORD_SWAPS = {
    "new file mode ": "deleted file mode ",
    "deleted file mode ": "new file mode ",
    "old mode ": "new mode ",
    "new mode ": "old mode ",
    "rename from ": "rename to ",
    "rename to ": "rename from ",
}


def _reverse_file_header_line(line: str) -> str:
    """Reverse one line of a file block's header (everything before its first hunk) other
    than the `---`/`+++` pair, which `_reverse_path_pair` handles. Lines with nothing to
    reverse (`similarity index`, a stray trailer) pass through."""
    for keyword, swapped in _HEADER_KEYWORD_SWAPS.items():
        if line.startswith(keyword):
            return swapped + line[len(keyword) :]
    if line.startswith(("copy from ", "copy to ")):
        raise ValueError("cannot reverse a diff that copies files")
    if line.startswith("diff --git "):
        match = re.fullmatch(r"diff --git a/(.*?) b/(.*)", line)
        if match is None:
            raise ValueError(f"cannot reverse diff header: {line!r}")
        return f"diff --git a/{match.group(2)} b/{match.group(1)}"
    if line.startswith("index "):
        match = re.fullmatch(r"index (\w+)\.\.(\w+)(.*)", line)
        if match is None:
            raise ValueError(f"cannot reverse diff header: {line!r}")
        return f"index {match.group(2)}..{match.group(1)}{match.group(3)}"
    return line


def _reverse_hunk(lines: list[str], index: int, header: re.Match[str]) -> tuple[list[str], int]:
    """Reverse the hunk whose header `header` is `lines[index]`: its reversed header and body,
    and the index of the first line after it. The body is consumed by the line counts in the
    header, so a removed line that itself starts with `-- ` is not mistaken for a file
    header."""
    old_left = int(header["old_len"]) if header["old_len"] is not None else 1
    new_left = int(header["new_len"]) if header["new_len"] is not None else 1
    out = [f"@@ -{header['new']} +{header['old']} @@{header['rest']}"]
    index += 1
    while old_left > 0 or new_left > 0:
        if index >= len(lines):
            raise ValueError("diff ends in the middle of a hunk")
        body = lines[index]
        kind, rest = body[:1], body[1:]
        if kind == "\\":
            # "\ No newline at end of file" belongs to the line before it and is not
            # counted; it can sit between a hunk's removed and added lines.
            out.append(body)
        elif kind == "+":
            new_left -= 1
            out.append("-" + rest)
        elif kind == "-":
            old_left -= 1
            out.append("+" + rest)
        elif kind in (" ", ""):
            old_left -= 1
            new_left -= 1
            out.append(body)
        else:
            raise ValueError(f"unexpected line inside a hunk: {body!r}")
        index += 1
        if old_left < 0 or new_left < 0:
            raise ValueError("hunk has more lines than its header says")
    while index < len(lines) and lines[index].startswith("\\"):
        out.append(lines[index])
        index += 1
    return out, index


def reverse_patch(patch_text: str) -> str:
    """The inverse of the text unified diff `patch_text`: applying it to the patched tree
    gives back the original (what `git apply -R` does, but as text, so it can be saved as
    a variant's `gold.patch`). Added lines become removed and the other way round, hunk
    ranges and file headers swap, new files become deletions and the reverse. A binary
    diff, or one that copies a file, can't be reversed this way and raises `ValueError`; so
    does malformed input. Preserves a missing trailing newline."""
    if not patch_text:
        return ""
    lines = patch_text.split("\n")
    ends_with_newline = lines[-1] == ""
    if ends_with_newline:
        lines.pop()

    out: list[str] = []
    index = 0
    while index < len(lines):
        line = lines[index]
        if line.startswith(("GIT binary patch", "Binary files ")):
            raise ValueError("cannot reverse a binary diff")
        header = _HUNK_HEADER_RE.match(line)
        if header is not None:
            hunk, index = _reverse_hunk(lines, index, header)
            out.extend(hunk)
        elif line.startswith("--- "):
            if index + 1 >= len(lines) or not lines[index + 1].startswith("+++ "):
                raise ValueError("a '---' header line is not followed by '+++'")
            out.extend(_reverse_path_pair(line, lines[index + 1]))
            index += 2
        else:
            out.append(_reverse_file_header_line(line))
            index += 1
    return "\n".join(out) + ("\n" if ends_with_newline else "")


def variant_problem_statement(parent_statement: str, component: Component) -> str:
    """The problem statement of a component variant: the parent's, then what is already
    done and what is missing. Built from the parent's statement and the component's
    human-written `description`, so nothing about the variant is authored twice."""
    return (
        f"{parent_statement.rstrip()}\n\n"
        "Most of this change is already in the repository. What is missing is the "
        f"`{component.id}` part. {component.description.strip()} Its functions are in "
        "place as stubs that do nothing useful yet (typically they fail with an "
        "'unimplemented' error). Implement them so that the change works as a whole. "
        "Everything else is already done; leave it as it is."
    )


@dataclass(frozen=True)
class ComponentMatrix:
    """How the measured `fail_to_pass` sets of one parent's component variants relate.

    A variant's `none_to_pass` tests reported no result with its hole applied. If the stub
    aborts the test process, that includes every test after the abort, so they can't be
    attributed to the component and are kept out of everything below except `unattributed`.

    A variant with its own `enrichment.patch` has tests no other variant runs. Those are graded
    for that variant, but there is no measurement of them under the other holes, so calling
    one "isolating" would be true by construction, not by evidence: they are kept out of the
    attribution too, and listed in `own`.

    - `failing_by_component`: each component's attributable `fail_to_pass`, i.e. the tests
      of the parent's suite that definitely fail when it alone is stubbed.
    - `isolating`: per component, the tests that fail under that component's hole and under
      no other, so they pin down this component alone.
    - `shared`: tests that fail under two or more holes, with the components involved (a
      roundtrip test exercising both encaps and decaps, say).
    - `identical`: groups of components whose attributable sets are equal, which the tests
      cannot tell apart (merge such components, or add tests).
    - `unattributed`: per component, the tests that reported nothing with its hole applied.
      Still graded; just not evidence about which component they belong to.
    - `own`: per component, the tests that exist only in its variant's suite (its own
      `enrichment.patch`), not in the parent's.
    - `uncovered`: the parent's `fail_to_pass` tests attributed to no component: they fail
      under no hole, or only ever went unreported.
    """

    failing_by_component: dict[str, frozenset[str]]
    isolating: dict[str, frozenset[str]]
    shared: dict[str, tuple[str, ...]]
    identical: tuple[tuple[str, ...], ...]
    unattributed: dict[str, frozenset[str]]
    own: dict[str, frozenset[str]]
    uncovered: frozenset[str]


def _measured_by_component(
    parent: Instance, variants: list[Instance]
) -> tuple[dict[str, frozenset[str]], dict[str, frozenset[str]], dict[str, frozenset[str]]]:
    """Each variant's measured tests, per component: the ones attributable to the component
    (`fail_to_pass` minus its `none_to_pass` and own tests), its `none_to_pass`, and its own
    tests (only a variant with its own enrichment can have tests the parent's suite lacks)."""
    parent_tests = frozenset(parent.fail_to_pass) | frozenset(parent.pass_to_pass)
    failing: dict[str, frozenset[str]] = {}
    unattributed: dict[str, frozenset[str]] = {}
    own: dict[str, frozenset[str]] = {}
    for variant in variants:
        if variant.parent_id != parent.id or variant.component is None:
            raise ValueError(f"{variant.id} is not a component variant of {parent.id}")
        measured = frozenset(variant.fail_to_pass) - frozenset(variant.none_to_pass)
        own_tests = (
            measured - parent_tests if variant.enrichment_patch_path is not None else frozenset()
        )
        failing[variant.component] = measured - own_tests
        unattributed[variant.component] = frozenset(variant.none_to_pass)
        own[variant.component] = own_tests
    return failing, unattributed, own


def component_matrix(parent: Instance, variants: list[Instance]) -> ComponentMatrix:
    """Compare `variants` (the component variants of `parent`, each with its measured
    `fail_to_pass`). Pure: no test is labelled by hand, this only reads what discovery
    measured, and leaves each variant's `none_to_pass` and own tests out of the attribution."""
    failing, unattributed, own = _measured_by_component(parent, variants)

    components_by_test: dict[str, list[str]] = defaultdict(list)
    for component, tests in failing.items():
        for test_id in tests:
            components_by_test[test_id].append(component)

    isolating = {
        component: frozenset(
            test_id for test_id in tests if components_by_test[test_id] == [component]
        )
        for component, tests in failing.items()
    }
    shared = {
        test_id: tuple(sorted(components))
        for test_id, components in sorted(components_by_test.items())
        if len(components) > 1
    }

    by_set: dict[frozenset[str], list[str]] = defaultdict(list)
    for component, tests in failing.items():
        by_set[tests].append(component)
    identical = tuple(tuple(sorted(group)) for group in by_set.values() if len(group) > 1)

    return ComponentMatrix(
        failing_by_component=failing,
        isolating=isolating,
        shared=shared,
        identical=tuple(sorted(identical)),
        unattributed=unattributed,
        own=own,
        uncovered=frozenset(parent.fail_to_pass) - frozenset(components_by_test),
    )


@dataclass(frozen=True)
class ComponentStatus:
    """How one component fared in a scored run of its parent.

    - `isolating_failed`/`isolating_total`: tests that fail under this component's hole and
      under no other, so a failure here points at this component alone.
    - `shared_failed`: failed tests it shares with other components. They implicate it only
      together with the others, so they never make it `failing` on their own.
    """

    isolating_failed: tuple[str, ...]
    isolating_total: int
    shared_failed: tuple[str, ...]

    @property
    def failing(self) -> bool:
        """Whether any of this component's isolating tests failed."""
        return bool(self.isolating_failed)


@dataclass(frozen=True)
class ComponentDiagnosis:
    """Which components of a parent a scored run fell short on, read from the run's
    per-test results and a `ComponentMatrix`: nothing is re-run or annotated.

    `uncovered_failed` are failed `fail_to_pass` tests no component accounts for (the
    integration of the pieces, or tests no hole ever failed); `regressed_failed` are failed
    `pass_to_pass` tests no component accounts for (the submission broke something that
    worked before). `shared_groups` are the component sets of the failed shared tests."""

    components: dict[str, ComponentStatus]
    uncovered_failed: tuple[str, ...]
    regressed_failed: tuple[str, ...] = ()
    shared_groups: tuple[tuple[str, ...], ...] = ()

    @property
    def failing_components(self) -> tuple[str, ...]:
        """The components with a failed isolating test, sorted."""
        return tuple(sorted(name for name, status in self.components.items() if status.failing))

    @property
    def verdict(self) -> tuple[str, ...]:
        """Every failed graded test accounted for, as labels: each component with a failed
        isolating test, then each group of components a failed shared test implicates
        together (`keygen+sign`, only when none of them already fails on its own),
        `uncovered` and `pass-to-pass` for the rest. Empty only when nothing failed."""
        failing = set(self.failing_components)
        labels = list(self.failing_components)
        labels += [
            "+".join(group) for group in self.shared_groups if not failing.intersection(group)
        ]
        if self.uncovered_failed:
            labels.append("uncovered")
        if self.regressed_failed:
            labels.append("pass-to-pass")
        return tuple(labels)

    def summary(self) -> dict[str, object]:
        """A JSON-friendly form for `Score.metadata` (failing test ids, not just counts)."""
        return {
            "verdict": list(self.verdict),
            "failing_components": list(self.failing_components),
            "components": {
                name: {
                    "isolating_failed": list(status.isolating_failed),
                    "isolating_total": status.isolating_total,
                    "shared_failed": list(status.shared_failed),
                }
                for name, status in sorted(self.components.items())
            },
            "uncovered_failed": list(self.uncovered_failed),
            "regressed_failed": list(self.regressed_failed),
        }


def diagnose_components(
    matrix: ComponentMatrix, parent: Instance, test_results: dict[str, bool]
) -> ComponentDiagnosis:
    """Attribute the failed tests of one scored run of `parent` to its components.

    A test missing from `test_results` counts as failed (it didn't report a pass), the same
    reading the scorer takes. Only the parent's `fail_to_pass` and `pass_to_pass` tests are
    considered, the ones graded."""
    graded = frozenset(parent.fail_to_pass) | frozenset(parent.pass_to_pass)
    failed = frozenset(test_id for test_id in graded if not test_results.get(test_id, False))
    components: dict[str, ComponentStatus] = {}
    for name, isolating in matrix.isolating.items():
        shared_here = frozenset(
            test_id for test_id, owners in matrix.shared.items() if name in owners
        )
        components[name] = ComponentStatus(
            isolating_failed=tuple(sorted(isolating & failed)),
            isolating_total=len(isolating),
            shared_failed=tuple(sorted(shared_here & failed)),
        )
    attributed = frozenset().union(*matrix.failing_by_component.values())
    return ComponentDiagnosis(
        components=components,
        uncovered_failed=tuple(sorted(failed & frozenset(parent.fail_to_pass) - attributed)),
        regressed_failed=tuple(sorted(failed & frozenset(parent.pass_to_pass) - attributed)),
        shared_groups=tuple(
            sorted({owners for test_id, owners in matrix.shared.items() if test_id in failed})
        ),
    )


def variant_test_set_problems(parent: Instance, variant: Instance) -> list[str]:
    """Why a variant's graded tests (`fail_to_pass` plus `pass_to_pass`) are not the parent's.

    A variant runs the parent's suite, so every test the parent grades must be graded in the
    variant too, and the variant may add tests only through its own `enrichment.patch`.
    Anything else means the two ran different suites (a scoped `test_command` that dropped
    tests, a build that changed) and the variant is no evidence about the parent. Empty when
    either side has no measurement yet (`discover-tests` has not run)."""
    if parent.discovery_fingerprint is None or variant.discovery_fingerprint is None:
        return []
    parent_tests = frozenset(parent.fail_to_pass) | frozenset(parent.pass_to_pass)
    variant_tests = frozenset(variant.fail_to_pass) | frozenset(variant.pass_to_pass)
    problems: list[str] = []
    missing = sorted(parent_tests - variant_tests)
    if missing:
        problems.append(
            f"{len(missing)} test(s) the parent grades are not graded here, e.g. {missing[0]!r}"
        )
    extra = sorted(variant_tests - parent_tests)
    if extra and variant.enrichment_patch_path is None:
        problems.append(
            f"{len(extra)} test(s) the parent does not grade, and no enrichment.patch of its "
            f"own to add them, e.g. {extra[0]!r}"
        )
    return problems
