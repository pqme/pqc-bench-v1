"""Parsing JUnit-XML-family test reports into per-test pass/fail.

Maven Surefire writes one `TEST-<class>.xml` file per test class under
`target/surefire-reports/`, with a `<testcase classname=... name=...>` element per test
method, optionally containing a `<failure>`/`<error>` child, as a direct child of the
document's root `<testsuite>` element. `runner.run_tests` collects and concatenates every
such file's content; this module parses that concatenated text.

pytest's own `--junitxml` output uses this same per-testcase schema (`classname`/`name`
attributes, `<failure>`/`<error>`/`<skipped>` children) but nests it one level deeper —
root `<testsuites>` wrapping one or more `<testsuite>` elements — so `_walk` below tracks
which `<testsuite>` (if any) each `<testcase>` is currently nested under as it recurses,
rather than a flat `root.iter("testcase")`, to handle both shapes with one parser (see
`_TEST_CLASSNAME_SENTINEL` below for why the nesting context matters, not just which
elements get visited — and why a flat per-suite `suite.iter("testcase")` isn't enough
either: Node's own reporter puts a top-level `test()` with no `describe()` directly under
root `<testsuites>`, sibling to any `<testsuite>` elements, not inside one).

Console output alone doesn't work for this: a framework's default console summary
typically only names *failing* tests individually, not every test that ran — the XML
reports are the only place each test's pass/fail is recorded regardless of outcome, which
discovery needs to diff two checkpoints correctly.

Four concrete report producers so far — Java/Maven (Keycloak), Python/pytest
(asyncssh), Node's own built-in `--test-reporter=junit` (ngchain-js), and .NET's
JunitXml.TestLogger (SSH.NET). Add another
framework's parser (e.g. `go test -json`) when a real instance needs one; don't build for
hypothetical frameworks first.
"""

from __future__ import annotations

import re
from xml.etree import ElementTree

# A new document starts at an XML declaration, or right after a `<testsuites>` root closes
# (or self-closes, which is what a run with zero matching tests writes): JunitXml.TestLogger
# (the .NET `dotnet test` JUnit logger, see sshnet-ssh-net-cb190322's environment.yaml)
# writes no `<?xml ...?>` declaration at all, so two of its reports concatenated together
# have nothing else to split on.
_DOC_SPLIT_RE = re.compile(r"(?=<\?xml)|(?<=</testsuites>)|(?<=<testsuites/>)|(?<=<testsuites />)")

# Node's own `--test-reporter=junit` (Node >= 20) always reports this literal string as
# every testcase's `classname`, regardless of which `describe()` block it's nested under —
# the real block name only ever lands on the enclosing `<testsuite name="...">`. Confirmed
# empirically against a real `node --test` run (two `describe()` blocks, each with
# identically-named `test()`s): both suites' testcases report `classname="test"`, so a
# naive `{classname}#{name}` key silently collapses every describe() block onto the same
# ids — caught against a real instance (ngchain-js) where this dropped 10 of 16 measured
# `fail_to_pass` tests (three PQ signature schemes' worth of checks sharing bare names like
# "pubkey matches the ngcore vector" across `describe()` blocks). Substituting the
# enclosing suite's own `name` in for this one sentinel value fixes it without touching the
# id format Java/pytest reports already produce (neither ever emits literal "test" as a
# real classname).
_TEST_CLASSNAME_SENTINEL = "test"


def _record(results: dict[str, bool], test_id: str, passed: bool) -> None:
    """Record one testcase's outcome. An id reported more than once passes only if every
    report of it passed. Two testcases can share an id: JUnit 5 parameterized tests run
    under Gradle report only the invocation's display name (`[1] MLDSA44`), so every
    method of a class parameterized over the same values collides
    (connectbot-cbssh-502e522c's `MldsaKeyEncodingTest`). Letting the last one win, as a
    plain dict update does, let a failing method hide behind a passing one."""
    results[test_id] = results.get(test_id, True) and passed


def _walk(elem: ElementTree.Element, suite_name: str, results: dict[str, bool]) -> None:
    for child in elem:
        if child.tag == "testsuite":
            _walk(child, child.get("name", ""), results)
        elif child.tag == "testcase":
            classname = child.get("classname", "")
            name = child.get("name", "")
            if not classname or not name or child.find("skipped") is not None:
                continue
            if classname == _TEST_CLASSNAME_SENTINEL and suite_name:
                classname = suite_name
            failed = child.find("failure") is not None or child.find("error") is not None
            _record(results, f"{classname}#{name}", not failed)
        else:
            _walk(child, suite_name, results)


def parse_surefire_xml(xml_text: str) -> dict[str, bool]:
    """Parse one JUnit-XML-family document (root `<testsuite>`, or root `<testsuites>`
    wrapping one or more `<testsuite>`s — see module docstring) into
    `{classname#name: passed}`. Skipped tests are omitted entirely (neither passed nor
    failed — they provide no fail/pass signal)."""
    root = ElementTree.fromstring(xml_text)
    results: dict[str, bool] = {}
    _walk(root, root.get("name", "") if root.tag == "testsuite" else "", results)
    return results


def parse_surefire_reports(concatenated_xml: str) -> dict[str, bool]:
    """Parse zero or more concatenated Surefire XML documents (as produced by `cat`-ing
    multiple report files together) into one `{test_id: passed}` map. An id that appears in
    several documents passes only if it passed in all of them (`_record`)."""
    results: dict[str, bool] = {}
    for chunk in _DOC_SPLIT_RE.split(concatenated_xml):
        chunk = chunk.strip()
        if chunk:
            for test_id, passed in parse_surefire_xml(chunk).items():
                _record(results, test_id, passed)
    return results


def count_tests_without_classname(concatenated_xml: str) -> int:
    """How many tests in `concatenated_xml` (as for `parse_surefire_reports`) the parser skips
    for having no classname. They have no `classname#name` id, so they appear in no result and
    can't be graded; the usual cause is `cargo2junit` giving a top-level `#[test]` of an
    integration-test file an empty classname (put such tests in a `mod`, or label the target).
    Skipped tests are not counted: they are left out on purpose."""
    count = 0
    for chunk in _DOC_SPLIT_RE.split(concatenated_xml):
        chunk = chunk.strip()
        if not chunk:
            continue
        for case in ElementTree.fromstring(chunk).iter("testcase"):
            if (
                not case.get("classname", "")
                and case.get("name", "")
                and case.find("skipped") is None
            ):
                count += 1
    return count
