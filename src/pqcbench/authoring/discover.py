"""`pqcbench discover-tests`: empirically determine `fail_to_pass`/`none_to_pass`/
`pass_to_pass` by running the test suite before and after the gold patch, in the Docker
harness.

Mirrors SWE-bench's own methodology: run the suite at `base_commit` with only `test_patch`
applied (no fix) and record per-test pass/fail; run it again with `gold_patch` also applied
and record per-test pass/fail again. `fail_to_pass` is what failed (or didn't exist) at the
first checkpoint and passes at the second; `none_to_pass` is the sub-slice of that which
didn't *exist* at all at the first checkpoint (a brand-new test, as opposed to an existing
one that was merely failing) — informational only, always a subset of `fail_to_pass`.
`pass_to_pass` is what passed at both. This is deliberately the *only* place these fields
get populated.

For a compiled language, the base checkpoint commonly fails to *build at all*: a
hybrid-alongside migration's test file routinely references brand-new symbols (a new enum
constant, a new class) that only exist once `gold_patch` is also applied, so `test_patch`
alone doesn't compile against `base_commit`. That's not a discovery failure — it's the
correct, expected shape for a migration that adds new API surface rather than just fixing
existing behavior, and every test in that file is exactly `none_to_pass` by construction
(nothing could even run). Only the base checkpoint gets this tolerance; a `gold_patch` that
fails to build is a real problem with the instance and still raises.
"""

# pylint: disable=duplicate-code
# Its prepare_instance(...) call shape necessarily echoes scorer/patch_scorer.py's — both
# just forward to the same function with matching required args; extracting a wrapper for a
# 5-line call isn't worth the indirection.

from __future__ import annotations

import hashlib
from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict

from pqcbench.authoring.diff_split import extract_dependency_patch
from pqcbench.docker.client import DockerClient
from pqcbench.docker.runner import (
    HarnessStepError,
    prepare_instance,
    run_tests,
    unique_image_tag,
)
from pqcbench.docker.surefire import count_tests_without_classname, parse_surefire_reports
from pqcbench.schema import Environment, Instance, functional_environment_json


class DiscoverResult(BaseModel):
    """Empirically-measured `fail_to_pass`/`none_to_pass`/`pass_to_pass` for one instance."""

    model_config = ConfigDict(frozen=True)

    fail_to_pass: tuple[str, ...]
    none_to_pass: tuple[str, ...]
    pass_to_pass: tuple[str, ...]
    discovery_fingerprint: str
    unnamed_tests: int = 0


def compute_discovery_fingerprint(  # pylint: disable=too-many-arguments
    raw_diff_text: str,
    gold_patch_text: str,
    test_patch_text: str,
    env: Environment,
    dependency_patch_text: str = "",
    *,
    provided_patch_texts: Sequence[str] = (),
) -> str:
    """A hash of every input that determines fail_to_pass/none_to_pass/pass_to_pass:
    `raw.diff` (the cached source `gold.patch`/`test.patch` are split from — see
    `ingest.resplit_instance`), `gold.patch`, `test.patch` (callers pass in
    `read_test_patch_text`'s already-`enrichment.patch`-concatenated text, so a changed
    `enrichment_patch_path` is covered here too), and the *functional* slice of the
    `Environment` spec (`schema.functional_environment_json` — base_image, setup_commands,
    build_command, test_command, workdir, timeout_seconds, docker_in_docker: anything that
    could change what actually runs), and `dependency_patch_text` (`gold.patch`'s
    dependency-manifest hunks, which the base checkpoint now carries — see `discover_tests`).
    That last input is hashed only when non-empty, so an instance without a dependency patch
    keeps the fingerprint it had before the base checkpoint applied one, while one with a
    dependency patch is flagged stale and has to be re-measured.

    `provided_patch_texts` is a component variant's parent gold patch and hole
    (`validate.read_provided_patch_texts`), hashed only when non-empty for the same reason:
    a variant's measured lists depend on both, and on the hole itself rather than only its
    reverse (`gold_patch_text`), which a hand-edit of the hole could leave behind.

    Deliberately NOT `contract.patch`: it never contributes to fail_to_pass/none_to_pass/
    pass_to_pass (see `CONTRACT_PATCH_GUIDE.md` — it's reference text only, never applied
    during discover-tests), so hashing it here would flag an instance stale for a change
    that has zero effect on the recorded numbers this field exists to protect — the same
    class of false positive `functional_environment_json` already guards against for
    `environment.yaml`'s `id`/`description`/`tags`. A separate mechanism
    (`Instance.last_pushed_discovery_fingerprint`, compared against this same
    `discovery_fingerprint`) tracks "has anything about this instance changed" more
    broadly, without conflating that with "does fail_to_pass need re-measuring."

    Deliberately still NOT the full `Environment` dump either — `id`/`description`/`tags`
    are organizational/human-readable metadata a docs pass can reword at any time without
    touching what actually runs in the container, and hashing them anyway is exactly what
    caused a real false-positive staleness flag across six instances after their
    `environment.yaml` descriptions were reworded for length (see
    `schema.FUNCTIONAL_ENVIRONMENT_FIELDS`) — `docker.image`'s `env_image_tag`/
    `base_checkout_image_tag` share this exact same helper for the exact same reason.

    Stored on the `Instance` as `discovery_fingerprint` when `discover_tests` succeeds;
    `pqcbench validate` recomputes it from the instance's *current* on-disk files and flags a
    mismatch as stale — the frozen fail_to_pass numbers no longer necessarily reflect
    raw_diff/gold_patch/test_patch/env as they exist today, since nothing re-runs
    discover-tests automatically when any of those change after the fact. This is the
    harness's one place where a silently-wrong result would be hardest to catch by
    inspection, hence the check."""
    parts = [
        raw_diff_text,
        gold_patch_text,
        test_patch_text,
        functional_environment_json(env),
    ]
    if dependency_patch_text:
        parts.append(dependency_patch_text)
    parts.extend(provided_patch_texts)
    return hashlib.sha256("\x00".join(parts).encode()).hexdigest()


# How many times the gold checkpoint's tests run; only results identical in every run are
# kept (`stable_results`). Two runs let mwiede-jsch-396552fa's `Algorithms4IT#testBCKEXs
# (String)[2]` (sntrup761x25519 against a container server) into pass_to_pass, though a
# positive control later saw it fail once in five gold runs, so a correct submission would
# have lost the instance one time in five. More runs catch rarer flakes, at one extra test
# run per instance each (the checkpoint image is prepared once).
GOLD_RUNS = 3


def stable_results(*runs: dict[str, bool]) -> dict[str, bool]:
    """Per-test results that agree across every run of the same checkpoint: a test missing
    from any run (a nondeterministic name) or with different outcomes (flaky) is dropped,
    so it never lands in fail_to_pass/pass_to_pass where no submission could reliably
    satisfy it."""
    first, *rest = runs
    return {
        test_id: passed
        for test_id, passed in first.items()
        if all(test_id in run and run[test_id] == passed for run in rest)
    }


def diff_checkpoints(
    first: dict[str, bool], gold: dict[str, bool]
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """`(fail_to_pass, none_to_pass, pass_to_pass)` from the per-test results of the first
    checkpoint (`first`: base, or a variant's stubbed tree) and the gold checkpoint, each
    sorted. `fail_to_pass`: passes at gold, failed or absent at `first`. `none_to_pass`: passes
    at gold, absent at `first` (a subset of `fail_to_pass`). `pass_to_pass`: passes at both."""
    return (
        tuple(sorted(t for t, passed in gold.items() if passed and not first.get(t, False))),
        tuple(sorted(t for t, passed in gold.items() if passed and t not in first)),
        tuple(sorted(t for t, passed in gold.items() if passed and first.get(t, False))),
    )


def _measure_gold_results(  # pylint: disable=too-many-arguments
    instance: Instance,
    env: Environment,
    client: DockerClient,
    *,
    gold_patch_text: str,
    test_patch_text: str,
    github_token: str | None,
) -> tuple[dict[str, bool], int]:
    """Per-test results at the gold checkpoint (`gold_patch` + `test_patch` on `base_commit`),
    run `GOLD_RUNS` times, keeping only what agrees (`stable_results`), and how many tests the
    reports held that have no classname and so can't be graded (`surefire.count_tests_without_
    classname`)."""
    gold_tag = unique_image_tag(f"pqcbench-discover-{instance.id}-gold")
    prepare_instance(
        instance,
        env,
        client,
        gold_patch_text=gold_patch_text,
        test_patch_text=test_patch_text,
        image_tag=gold_tag,
        github_token=github_token,
    )
    # Run the gold checkpoint several times and keep only what passed every time: a test
    # whose ID or outcome changes between identical runs can't be reliably scored. Caught for
    # real against skycoin-skywire-ca6940e6, whose existing TestConn/TestLargeDataIO names
    # subtests by a clock-seeded random byte count, so 10 of its recorded fail_to_pass IDs
    # never appeared again and capped every submission at 29/39.
    try:
        reports = [run_tests(gold_tag, env, client, instance) for _ in range(GOLD_RUNS)]
    finally:
        client.remove_image(gold_tag)
    gold_runs = [parse_surefire_reports(report) for report in reports]
    return stable_results(*gold_runs), max(count_tests_without_classname(r) for r in reports)


# The base-checkpoint preparation steps whose failure means "the held-out tests can't run
# against base_commit yet", the expected shape of a migration that adds API (see
# `_measure_base_results`).
_BASE_TOLERATED_STEPS = frozenset({"apply test_patch", "build"})


def _measure_base_results(  # pylint: disable=too-many-arguments
    instance: Instance,
    env: Environment,
    client: DockerClient,
    *,
    test_patch_text: str,
    dependency_patch_text: str,
    github_token: str | None,
) -> tuple[dict[str, bool], int]:
    """The suite at `base_commit` + `test_patch` (+ the dependency manifest hunks), and how
    many tests its report held without a classname. `test_patch` alone may not build against
    `base_commit` — expected when it references symbols `gold_patch` introduces. Nothing ran
    then, so nothing passed: every test the gold checkpoint passes is none_to_pass.

    Only those two steps get that tolerance (`_BASE_TOLERATED_STEPS`). Any other failure (the
    clone, starting dockerd, the dependency patch not applying, a Docker API error) says
    nothing about the base checkpoint, and treating it as "nothing ran" would silently record
    every gold-passing test as none_to_pass and leave pass_to_pass empty, so it raises."""
    base_tag = unique_image_tag(f"pqcbench-discover-{instance.id}-base")
    try:
        prepare_instance(
            instance,
            env,
            client,
            gold_patch_text=None,
            test_patch_text=test_patch_text,
            image_tag=base_tag,
            github_token=github_token,
            dependency_patch_text=dependency_patch_text,
        )
    except HarnessStepError as exc:
        if exc.step not in _BASE_TOLERATED_STEPS:
            raise
        return {}, 0
    try:
        base_report = run_tests(base_tag, env, client, instance)
    finally:
        client.remove_image(base_tag)
    return parse_surefire_reports(base_report), count_tests_without_classname(base_report)


def discover_tests(  # pylint: disable=too-many-arguments
    instance: Instance,
    env: Environment,
    client: DockerClient,
    *,
    raw_diff_text: str,
    gold_patch_text: str,
    test_patch_text: str,
    github_token: str | None = None,
) -> DiscoverResult:
    """Run the suite at `base_commit`+`test_patch` (no gold) and again with `gold_patch`
    also applied (twice, keeping only `stable_results`). The base checkpoint carries
    `gold_patch`'s dependency-manifest hunks (`diff_split.extract_dependency_patch`), the
    same ones the agent's sandbox and the scorer pre-apply, so it measures what an agent
    starts from: without them, a migration that adds a Cargo feature or a module dependency
    can't build at base at all, and every test came out as "new". Diff per-test results into
    `fail_to_pass` (failed-or-absent, then passed), `none_to_pass` (absent, then passed — a
    subset of `fail_to_pass`), and `pass_to_pass`
    (passed both times). `raw_diff_text` doesn't affect what's actually built or run here
    (only `gold_patch_text`/`test_patch_text`/`env` do) — it's threaded through purely so
    the returned `discovery_fingerprint` covers `raw.diff` too, per
    `compute_discovery_fingerprint`'s docstring. `github_token` authenticates the clone for
    a private mirror repo — see `prepare_instance`'s docstring for why it's a plain
    parameter, not fetched here."""
    dependency_patch_text = extract_dependency_patch(gold_patch_text, instance.dependency_paths)
    base_results, base_unnamed = _measure_base_results(
        instance,
        env,
        client,
        test_patch_text=test_patch_text,
        dependency_patch_text=dependency_patch_text,
        github_token=github_token,
    )

    gold_results, gold_unnamed = _measure_gold_results(
        instance,
        env,
        client,
        gold_patch_text=gold_patch_text,
        test_patch_text=test_patch_text,
        github_token=github_token,
    )
    fail_to_pass, none_to_pass, pass_to_pass = diff_checkpoints(base_results, gold_results)

    return DiscoverResult(
        fail_to_pass=fail_to_pass,
        none_to_pass=none_to_pass,
        pass_to_pass=pass_to_pass,
        discovery_fingerprint=compute_discovery_fingerprint(
            raw_diff_text,
            gold_patch_text,
            test_patch_text,
            env,
            dependency_patch_text,
        ),
        unnamed_tests=max(base_unnamed, gold_unnamed),
    )


class VariantDiscoveryError(RuntimeError):
    """A component variant can't be measured: its hole doesn't apply or build on top of the
    parent's gold patch, or no test reported a result with the hole applied. Unlike the base
    checkpoint of a whole-migration instance, where a build failure is the expected shape of
    a migration that adds new API surface, the stubbed tree must build (the hole keeps every
    signature) and run, so either failure means the hole is wrong."""


def discover_variant_tests(  # pylint: disable=too-many-arguments,too-many-locals
    instance: Instance,
    env: Environment,
    client: DockerClient,
    *,
    raw_diff_text: str,
    gold_patch_text: str,
    parent_gold_patch_text: str,
    hole_patch_text: str,
    test_patch_text: str,
    gold_passing: frozenset[str] | None = None,
    parent_tests: frozenset[str] | None = None,
    adds_test_files: bool = False,
    github_token: str | None = None,
) -> DiscoverResult:
    """`discover_tests` for a component variant. The first checkpoint is the stubbed tree:
    `parent_gold_patch_text`, then `hole_patch_text`, then `test_patch_text`, on
    `base_commit` — what the agent starts from, plus the held-out tests. The gold checkpoint
    is the parent's gold patch plus the tests, with no hole. `fail_to_pass` is what passes at
    gold and doesn't with the component stubbed, so it is the set of tests that exercise this
    component, measured, never annotated. The tests of every other component pass at both
    checkpoints and land in `pass_to_pass`. `none_to_pass` is what produced no result at all
    with the hole applied, as for a whole-migration instance's base checkpoint: still part of
    `fail_to_pass`, so still graded (a correct submission passes it either way).

    What a no-result test means differs, though. If the component's stub aborts the test
    process (a Go `panic`, a C `abort`), every test after it reports nothing too, whether or
    not it uses the component, so `none_to_pass` can't say which component a test belongs to.
    `components.component_matrix` therefore leaves those tests out of the attribution (they
    count as unattributed) instead of this function refusing the hole.

    `gold_passing`, if given, is the set of tests known to pass at the gold checkpoint
    (`variant.reusable_gold_passing`: the parent's own measurement, valid when the parent is
    fresh and the variant runs the same tests) and replaces running that checkpoint again.
    `gold_patch_text` (the variant's own, the reverse of the hole) only feeds the fingerprint,
    like `raw_diff_text`; the parent's gold patch and the hole are what get applied.

    `adds_test_files` says the variant's own `enrichment.patch` creates test files, and
    `parent_tests` is every test the parent measured. A test that fails at gold is dropped from
    the measurement without a trace, so an own test that fails there (a fixture misused, a
    compile error) would leave the variant graded on fewer tests than its author wrote.
    When test files were added and gold shows no test the parent doesn't have, this raises
    instead of measuring.

    Raises `VariantDiscoveryError` if the stubbed tree doesn't build or ran no tests, or if
    the own tests did not run at gold."""
    provided_patch_texts = (parent_gold_patch_text, hole_patch_text)
    stubbed_tag = unique_image_tag(f"pqcbench-discover-{instance.id}-stubbed")
    try:
        prepare_instance(
            instance,
            env,
            client,
            gold_patch_text=None,
            test_patch_text=test_patch_text,
            image_tag=stubbed_tag,
            github_token=github_token,
            provided_patch_texts=provided_patch_texts,
        )
    except HarnessStepError as exc:
        raise VariantDiscoveryError(
            f"the stubbed tree of {instance.id} failed at '{exc.step}': the hole must apply on "
            f"top of the parent's gold patch, keep every signature, and still build and "
            f"compile the tests.\n{exc}"
        ) from exc
    try:
        stubbed_report = run_tests(stubbed_tag, env, client, instance)
    finally:
        client.remove_image(stubbed_tag)
    stubbed_results = parse_surefire_reports(stubbed_report)
    unnamed = count_tests_without_classname(stubbed_report)
    if not stubbed_results:
        raise VariantDiscoveryError(
            f"no test reported a result with the hole of {instance.id} applied (the test "
            "run produced no reports): every test would count as failing"
        )

    if gold_passing is None:
        gold_results, gold_unnamed = _measure_gold_results(
            instance,
            env,
            client,
            gold_patch_text=parent_gold_patch_text,
            test_patch_text=test_patch_text,
            github_token=github_token,
        )
        unnamed = max(unnamed, gold_unnamed)
    else:
        gold_results = {test_id: True for test_id in gold_passing}
    if adds_test_files and parent_tests is not None:
        if not any(passed and name not in parent_tests for name, passed in gold_results.items()):
            raise VariantDiscoveryError(
                f"{instance.id}'s enrichment.patch adds test files, but no test beyond the "
                "parent's passes at the gold checkpoint: the own tests did not run or fail "
                "there (a compile error, or a fixture used wrongly). Run them against the "
                "parent's gold patch before trusting this variant."
            )
    fail_to_pass, none_to_pass, pass_to_pass = diff_checkpoints(stubbed_results, gold_results)
    return DiscoverResult(
        fail_to_pass=fail_to_pass,
        none_to_pass=none_to_pass,
        pass_to_pass=pass_to_pass,
        discovery_fingerprint=compute_discovery_fingerprint(
            raw_diff_text,
            gold_patch_text,
            test_patch_text,
            env,
            provided_patch_texts=provided_patch_texts,
        ),
        unnamed_tests=unnamed,
    )
