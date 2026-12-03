"""Applying an agent's submitted patch in the isolated Docker harness and checking it
against an instance's `fail_to_pass`/`none_to_pass`/`pass_to_pass` tests.

Reuses the exact same `docker/runner.py` primitives `discover.py` uses to *measure*
fail_to_pass/pass_to_pass in the first place — the agent's patch plays the same structural
role `gold_patch` does there (the thing applied on top of `test_patch` and checked).

Reports a SWE-bench-style F2P/N2P/P2P breakdown (not just a single pass/fail), since in a
hybrid-alongside PQC migration most "failing" tests are brand-new ones for the new
algorithm (N2P) rather than fixes to existing ones (true F2P) — worth seeing separately in
Inspect's log viewer (`Score.metadata`/`explanation`), even though scoring correctness only
cares about fail_to_pass as a whole (`none_to_pass` is always a subset of it).

A patch that fails to apply or fails to build is a normal, expected scoring outcome (an
incorrect submission), not an infrastructure error — it's caught here and turned into
`correct=False` with an explanation and a `rejection_reason` naming the exact step that
failed (`_REJECTION_BY_STEP`), rather than raised. A genuine infrastructure failure (the
clone/checkout, starting a nested dockerd, the harness's own dependency patch not
applying, or the container/exec layer itself misbehaving) still raises, same as everywhere
else in the harness — it says nothing about the submission, so recording it as one
incorrect answer would silently corrupt the run's accuracy.

Every change a submission makes to a test-shaped file is discarded before any Docker work
(`strip_test_changes`): an added, edited, deleted or renamed test file. The agent's own
sandbox has full read/write access to the whole repo (including existing test files) via
the `bash` tool, and its `git diff` is captured with `git add -A` (see `inspect_task.py`),
so nothing stops a capable model from weakening or rewriting held-out test assertions, or
adding a test file that changes how the suite runs (a `conftest.py`, a Go `TestMain`),
unless this is enforced server-side. A diff is independent per-file sections, so dropping a
test file's section leaves that file exactly as it is at `base_commit` without touching any
other file's hunks; the held-out `test_patch` then applies on the original tests, as for a
submission that never touched one. This used to reject the whole submission
(`"test_file_modified"`, still in older runs), which also graded an agent that wrote its own
new tests (good practice, and not something the prompt's "never modify, delete, or rename"
forbids) as failing: 5 of the 8 such rejections in campaign nist-parents-2026-11's first
round. Each discarded change is kept, by kind (added, modified, deleted, renamed), in
`ScoreResult.stripped_test_changes`, so an attempt is still visible. Uses the exact same
path heuristic (`diff_split.is_test_path`) that splits gold vs. test changes during
authoring, so "what counts as a test file" can't drift between the two.

A submission that touches a dependency manifest/lock file (`diff_split.is_dependency_path`
— Cargo.toml/Cargo.lock, go.mod/go.sum, pom.xml, package.json/package-lock.json,
requirements.txt/pyproject.toml) is rejected outright the same way. Unlike a test file, the
agent was never expected to write these itself: the harness pre-applies `gold_patch`'s own
dependency-manifest/lock hunks on its behalf, both in the agent's sandbox
(`docker/sandbox.py`) and here (`dependency_patch_text`, applied before `agent_patch_text`
in `score_patch`) — so a real fix simply never needs to touch them, and a submission that
does is either confused about what's already been done for it or attempting to smuggle in
an unvetted dependency change.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict, Field

from pqcbench.authoring.diff_split import (
    TestFileChange,
    file_change_of_block,
    file_path_of_block,
    is_dependency_path,
    is_new_file_block,
    is_test_path,
    old_path_of_block,
    split_diff_files,
)
from pqcbench.docker.client import DockerClient
from pqcbench.docker.runner import (
    HarnessStepError,
    TestRunTimeout,
    is_test_report_path,
    prepare_instance,
    run_tests,
    unique_image_tag,
)
from pqcbench.docker.surefire import parse_surefire_reports
from pqcbench.embedded_tests import EmbeddedTestRestore
from pqcbench.schema import Environment, Instance

logger = logging.getLogger(__name__)

# Which `prepare_instance` step failures count against the submission itself, and the
# `ScoreResult.rejection_reason` each maps to. Any other step (clone, checkout, start
# dockerd, apply dependency_patch) is a harness failure and re-raises — see the module
# docstring. "apply test_patch" belongs here, not with the infra steps: the held-out
# test_patch applies cleanly on top of gold_patch by construction (discover-tests measured
# it that way), so failing on top of the agent's patch means the agent's patch changed
# something test_patch depends on (e.g. a file a Rust inline test hunk targets — see
# `prepare_instance`'s docstring).
_REJECTION_BY_STEP = {
    "apply gold_patch": "patch_apply_failed",
    "apply test_patch": "test_patch_apply_failed",
    "build": "build_failed",
}

# Per-test outcomes: a test the run reported and passed, reported and failed, or never
# reported at all (its package didn't build, the runner stopped before it, ...).
TEST_OUTCOMES = ("passed", "failed", "absent")
# `ScoreResult`'s failed/absent counts, carried by that name into `Score.value` and results.
TEST_OUTCOME_COUNT_KEYS = (
    "fail_to_pass_failed",
    "fail_to_pass_absent",
    "pass_to_pass_failed",
    "pass_to_pass_absent",
)


class ScoreResult(BaseModel):
    """The outcome of scoring one submitted patch against one instance."""

    model_config = ConfigDict(frozen=True)

    correct: bool
    explanation: str
    rejection_reason: str | None = Field(
        default=None,
        description="Why the submission was scored incorrect, as a fixed category — None "
        "only when it was correct. Before any Docker work, with every F2P/N2P/P2P count "
        "reported as 0 passed (no tests ran, so these counts are not measurements): "
        "'empty_patch' (the submission changed nothing, or only test files: those changes "
        "are discarded, see `stripped_test_changes`), 'test_file_modified' (older runs "
        "only: test file changes used to reject the submission), "
        "'test_report_modified' (a file the harness reads as test results), "
        "'dependency_file_modified', 'out_of_scope_modified' (a component variant's "
        "submission modified an existing file other than the ones its stubs are in). While "
        "preparing the scoring image: "
        "'patch_apply_failed' (the submission itself didn't `git apply`), "
        "'test_patch_apply_failed' (the held-out test_patch didn't apply on top of it), "
        "'build_failed' (build_command failed). After running the tests: "
        "'tests_not_run' (the test run produced no reports at all — e.g. test sources "
        "failed to compile against the submission), 'tests_failed' (at least one "
        "fail_to_pass/pass_to_pass test was reported and failed), 'tests_missing' (none "
        "reported a failure, but at least one produced no report: e.g. its package did not "
        "build; see the `*_absent` counts), 'tests_timed_out' (the test "
        "run reached the environment's timeout_seconds and was stopped; counts are 0 passed, "
        "not measurements). A build that reaches the limit is 'build_failed'. "
        "`explanation` carries the "
        "step's actual output/failing test ids as the supporting evidence.",
    )
    stripped_test_changes: list[TestFileChange] = Field(
        default_factory=list,
        description="Each test-shaped file the submission added, modified, deleted or "
        "renamed, whose change was discarded before scoring (`strip_test_changes`). The rest "
        "of the submission was scored as usual.",
    )
    embedded_test_restores: list[EmbeddedTestRestore] = Field(
        default_factory=list,
        description="Test items inside source files (Rust `#[cfg(test)]`) that the "
        "submission changed, put back to their starting version before the tests ran "
        "(`embedded_tests`): one entry per source file, naming the items restored, the "
        "ones only the submission had (dropped) and the ones that could not go back.",
    )
    test_results: dict[str, bool] = Field(default_factory=dict)
    fail_to_pass_passed: int = 0
    fail_to_pass_total: int = 0
    none_to_pass_passed: int = 0
    none_to_pass_total: int = 0
    pass_to_pass_passed: int = 0
    pass_to_pass_total: int = 0
    fail_to_pass_failed: int | None = Field(
        default=None,
        description="fail_to_pass tests the run reported as failed. With `*_absent`, "
        "`*_passed` and `*_total` these split each list into passed/failed/absent; `None` "
        "when no test run happened (rejected before it, or timed out), so not a measurement.",
    )
    fail_to_pass_absent: int | None = Field(
        default=None,
        description="fail_to_pass tests the run never reported (no result at all).",
    )
    pass_to_pass_failed: int | None = None
    pass_to_pass_absent: int | None = None
    scoring_log: str = Field(
        default="",
        description="Every scoring-container step's command, exit code and full output "
        "(patch applies, build, warm-up, test run), in order. Empty for a submission "
        "rejected before any Docker work. Written to a `.log` file next to the saved agent "
        "patch, never into the Inspect score (it can run to thousands of build lines).",
    )


def _count_passed(results: dict[str, bool], test_ids: list[str]) -> int:
    return sum(1 for test_id in test_ids if results.get(test_id, False))


def test_outcome(results: dict[str, bool], test_id: str) -> str:
    """`test_id`'s outcome in `results`: one of `TEST_OUTCOMES`."""
    if test_id not in results:
        return "absent"
    return "passed" if results[test_id] else "failed"


def _count_outcome(results: dict[str, bool], test_ids: list[str], outcome: str) -> int:
    return sum(1 for test_id in test_ids if test_outcome(results, test_id) == outcome)


# Scratch output the environments' test commands write and wipe at the start of every run
# (e.g. rpgp's `rm -rf tmp/pqcbench-reports` before it writes cargo's JSON there). An agent
# that ran the tests in its sandbox can have it in its diff; it is never code.
HARNESS_SCRATCH_DIRS: tuple[str, ...] = ("tmp/pqcbench-reports/",)


def strip_harness_scratch(diff_text: str) -> tuple[str, list[str]]:
    """`diff_text` without the sections of files under `HARNESS_SCRATCH_DIRS`, and their
    paths. The test command deletes those files before it runs, so they could never affect
    a result; dropping them keeps them from colliding with the same files the starting
    tree's warm-up wrote (`git apply`: "already exists in working directory")."""
    kept: list[str] = []
    dropped: list[str] = []
    for block in split_diff_files(diff_text):
        path = file_path_of_block(block)
        if path.startswith(HARNESS_SCRATCH_DIRS):
            dropped.append(path)
        else:
            kept.append(block)
    return "".join(kept), dropped


def strip_test_changes(diff_text: str) -> tuple[str, list[TestFileChange]]:
    """`diff_text` without the sections of any test-shaped file (`diff_split.is_test_path`,
    the same heuristic that splits gold vs. test changes during authoring), and what each
    dropped section did (`diff_split.file_change_of_block`). A section goes when either side
    of it is a test path, so a test file renamed to a non-test path (a deletion in effect) is
    caught too; dropping it leaves the file as it was."""
    kept: list[str] = []
    stripped: list[TestFileChange] = []
    for block in split_diff_files(diff_text):
        if is_test_path(old_path_of_block(block)) or is_test_path(file_path_of_block(block)):
            stripped.append(file_change_of_block(block))
        else:
            kept.append(block)
    return "".join(kept), stripped


def _describe_change(change: TestFileChange) -> str:
    if change.old_path is not None:
        return f"{change.change} {change.old_path} -> {change.path}"
    return f"{change.change} {change.path}"


def _touched_dependency_paths(diff_text: str, extra_paths: tuple[str, ...] = ()) -> list[str]:
    """Dependency manifest/lock file paths `diff_text` touches — see the module docstring
    for why these are rejected exactly like a test file, even though (unlike a test file)
    the agent was never supposed to need to write them at all. `extra_paths` is
    `Instance.dependency_paths`, this instance's own per-instance additions to the global
    basename-matched set (see `diff_split.is_dependency_path`)."""
    return [
        path
        for block in split_diff_files(diff_text)
        if is_dependency_path(path := file_path_of_block(block), extra_paths)
    ]


def _out_of_scope_paths(diff_text: str, scope_paths: Sequence[str]) -> list[str]:
    """Existing files `diff_text` modifies, deletes or renames that are not in `scope_paths`.
    Creating a new file is never out of scope. For a component variant `scope_paths` are the
    files its hole touches: a correct implementation changes only those (they are what the
    reversed hole changes), so anything else is the agent rewriting code that was provided
    to it, which would make results on different models incomparable."""
    allowed = set(scope_paths)
    return [
        old_path_of_block(block)
        for block in split_diff_files(diff_text)
        if not is_new_file_block(block) and old_path_of_block(block) not in allowed
    ]


def _touched_test_report_paths(diff_text: str) -> list[str]:
    """Test report paths `diff_text` touches: files the harness's collector reads as test
    results (`docker.runner.is_test_report_path`). A submission may change only code, and a
    shipped report could stand in for the scoring run's own results whenever the real run
    doesn't overwrite it."""
    return [
        path
        for block in split_diff_files(diff_text)
        if is_test_report_path(path := file_path_of_block(block))
    ]


def _with_stripped(result: ScoreResult, stripped: list[TestFileChange]) -> ScoreResult:
    """`result` noting the test files whose changes `strip_test_changes` discarded."""
    if not stripped:
        return result
    note = "test file changes discarded before scoring: " + ", ".join(
        _describe_change(change) for change in stripped
    )
    return result.model_copy(
        update={"stripped_test_changes": stripped, "explanation": f"{note}\n{result.explanation}"}
    )


def _rejected(instance: Instance, explanation: str, reason: str) -> ScoreResult:
    """A `ScoreResult` for a submission disqualified before any Docker work — still
    reports the instance's full F2P/N2P/P2P totals (all with 0 passed) for a consistent
    shape in Inspect's log viewer."""
    return ScoreResult(
        correct=False,
        explanation=explanation,
        rejection_reason=reason,
        fail_to_pass_total=len(instance.fail_to_pass),
        none_to_pass_total=len(instance.none_to_pass),
        pass_to_pass_total=len(instance.pass_to_pass),
    )


def _explain(instance: Instance, results: dict[str, bool], failing: list[str]) -> str:
    f2p_passed = _count_passed(results, instance.fail_to_pass)
    p2p_passed = _count_passed(results, instance.pass_to_pass)
    parts = [f"F2P {f2p_passed}/{len(instance.fail_to_pass)}"]
    if instance.none_to_pass:
        n2p_passed = _count_passed(results, instance.none_to_pass)
        parts.append(f"(incl. N2P {n2p_passed}/{len(instance.none_to_pass)})")
    parts.append(f"P2P {p2p_passed}/{len(instance.pass_to_pass)}")
    explanation = ", ".join(parts)
    failed = [test_id for test_id in failing if test_id in results]
    absent = [test_id for test_id in failing if test_id not in results]
    if failed:
        explanation += f" — failed: {', '.join(failed)}"
    if absent:
        explanation += f" — not reported: {', '.join(absent)}"
    return explanation


def _rejection_before_docker(
    instance: Instance, agent_patch_text: str, scope_paths: Sequence[str] | None
) -> ScoreResult | None:
    """The first reason `agent_patch_text` is disqualified without any Docker work, as the
    `ScoreResult` to return, or `None` if it passes every check: empty (test file changes
    already stripped), touching a test report or a dependency manifest/lock file, or (a
    component variant, `scope_paths` given) modifying an existing file outside the stubbed
    component. See the module docstring
    for why each is enforced here and not only asked for in the prompt."""
    if not agent_patch_text.strip():
        # Always incorrect (F2P can't pass on an unchanged checkout), so no Docker run.
        # Without this, `git apply` rejects the empty text ("No valid patches in input")
        # and it's mislabelled 'patch_apply_failed', like a real but malformed patch.
        logger.info("[%s] rejected: submission is empty", instance.id)
        return _rejected(instance, "submission is empty: no changes were made", "empty_patch")

    touched_reports = _touched_test_report_paths(agent_patch_text)
    if touched_reports:
        logger.info("[%s] rejected: submission includes test report(s)", instance.id)
        return _rejected(
            instance,
            "submission includes test report file(s), rejected: "
            + ", ".join(touched_reports)
            + " — a submission may change only code",
            reason="test_report_modified",
        )

    touched_deps = _touched_dependency_paths(agent_patch_text, instance.dependency_paths)
    if touched_deps:
        logger.info("[%s] rejected: submission modifies dependency file(s)", instance.id)
        return _rejected(
            instance,
            "submission modifies dependency manifest/lock file(s), rejected: "
            + ", ".join(touched_deps)
            + " — this was already applied for you; do not edit it yourself",
            reason="dependency_file_modified",
        )

    if scope_paths is not None:
        out_of_scope = _out_of_scope_paths(agent_patch_text, scope_paths)
        if out_of_scope:
            logger.info("[%s] rejected: submission modifies files outside the scope", instance.id)
            return _rejected(
                instance,
                "submission modifies existing file(s) outside the stubbed component, rejected: "
                + ", ".join(out_of_scope)
                + " — only the files that contain the stubs may be modified (new files are fine)",
                reason="out_of_scope_modified",
            )
    return None


def score_patch(  # pylint: disable=too-many-arguments,too-many-locals
    instance: Instance,
    env: Environment,
    client: DockerClient,
    *,
    agent_patch_text: str,
    test_patch_text: str,
    github_token: str | None = None,
    dependency_patch_text: str = "",
    provided_patch_texts: Sequence[str] = (),
    scope_paths: Sequence[str] | None = None,
    starting_code_control: bool = False,
) -> ScoreResult:
    """Apply `agent_patch_text` (in place of `gold_patch`) plus the held-out `test_patch` on
    top of `base_commit`, run the instance's known `fail_to_pass`/`pass_to_pass` tests, and
    report whether every one of them passed, with an F2P/N2P/P2P breakdown.

    Discards the submission's changes to test-shaped files (`strip_test_changes`) and
    rejects it outright (no Docker work at all) if it touches a dependency-manifest/lock
    file — see the module docstring for why both have to be enforced here, not just asked
    for in the agent's prompt. `dependency_patch_text`
    (`diff_split.extract_dependency_patch(gold_patch)`, `""` if the migration touches no
    such file) is applied before `agent_patch_text`, same as it already was in the agent's
    own sandbox (`docker/sandbox.py`) — the agent's patch is rejected outright if it
    touches these files itself, so this is the only way the dependency change actually
    lands here. `provided_patch_texts` is a component variant's starting state (the parent's
    gold patch, then the hole; `authoring.validate.read_provided_patch_texts`), applied before
    `agent_patch_text` exactly as the agent's sandbox applied them before its work began, so
    the agent's diff, which is relative to that tree, applies. A failure applying them is a
    harness failure and raises: it says nothing about the submission. Empty for a
    whole-migration instance. `scope_paths`, for a component variant, are the existing files
    the submission may modify (`validate.read_scope_paths`); a submission that modifies,
    deletes or renames any other existing file is rejected outright (`out_of_scope_modified`),
    new files being fine. `None` (a whole-migration instance) applies no such limit.
    `github_token` authenticates the clone for a private mirror repo — see
    `prepare_instance`'s docstring for why it's a plain parameter, not fetched here.

    The submission and held-out tests are applied and built with the network off
    (`prepare_instance(offline_patch=True)`), after the starting tree alone was built and
    warmed up with it on. `starting_code_control=True` scores no submission at all (the tree
    the agent started from, plus the held-out tests) through the same path, for
    `pqcbench check-controls`; `agent_patch_text` must then be empty."""
    if starting_code_control and agent_patch_text.strip():
        raise ValueError(
            "starting_code_control scores no submission: agent_patch_text must be empty"
        )
    agent_patch_text, _scratch = strip_harness_scratch(agent_patch_text)
    agent_patch_text, stripped = strip_test_changes(agent_patch_text)
    if stripped:
        logger.info("[%s] discarded changes to %d test file(s)", instance.id, len(stripped))
    rejection = (
        None
        if starting_code_control
        else _rejection_before_docker(instance, agent_patch_text, scope_paths)
    )
    if rejection is not None:
        return _with_stripped(rejection, stripped)

    image_tag = unique_image_tag(f"pqcbench-score-{instance.id}")
    wanted = [*instance.fail_to_pass, *instance.pass_to_pass]

    step_log: list[str] = []
    restores: list[EmbeddedTestRestore] = []
    try:
        prepare_instance(
            instance,
            env,
            client,
            gold_patch_text=None if starting_code_control else agent_patch_text,
            test_patch_text=test_patch_text,
            image_tag=image_tag,
            github_token=github_token,
            dependency_patch_text=dependency_patch_text,
            provided_patch_texts=provided_patch_texts,
            step_log=step_log,
            embedded_restores=restores,
            offline_patch=True,
        )
    except HarnessStepError as exc:
        reason = _REJECTION_BY_STEP.get(exc.step)
        if reason is None:
            raise
        logger.info("[%s] rejected: %s", instance.id, reason)
        rejected = _rejected(instance, f"submission rejected — {exc}", reason=reason)
        return _with_stripped(
            rejected.model_copy(
                update={"scoring_log": "\n\n".join(step_log), "embedded_test_restores": restores}
            ),
            stripped,
        )

    try:
        results = parse_surefire_reports(
            run_tests(image_tag, env, client, instance, test_ids=wanted, step_log=step_log)
        )
    except TestRunTimeout as exc:
        logger.info("[%s] rejected: tests_timed_out", instance.id)
        rejected = _rejected(
            instance,
            f"submission rejected — the test run did not finish within the "
            f"{exc.timeout_seconds}s limit",
            reason="tests_timed_out",
        )
        return _with_stripped(
            rejected.model_copy(
                update={"scoring_log": "\n\n".join(step_log), "embedded_test_restores": restores}
            ),
            stripped,
        )
    finally:
        client.remove_image(image_tag)

    failing = [test_id for test_id in wanted if not results.get(test_id, False)]
    if not failing:
        reason = None
    elif not results:
        reason = "tests_not_run"
    elif any(test_id in results for test_id in failing):
        reason = "tests_failed"
    else:
        reason = "tests_missing"
    explanation = _explain(instance, results, failing)
    if reason == "tests_not_run":
        explanation = "test run produced no test reports — " + explanation
    result = ScoreResult(
        correct=not failing,
        explanation=explanation,
        rejection_reason=reason,
        test_results=results,
        fail_to_pass_passed=_count_passed(results, instance.fail_to_pass),
        fail_to_pass_total=len(instance.fail_to_pass),
        none_to_pass_passed=_count_passed(results, instance.none_to_pass),
        none_to_pass_total=len(instance.none_to_pass),
        pass_to_pass_passed=_count_passed(results, instance.pass_to_pass),
        pass_to_pass_total=len(instance.pass_to_pass),
        fail_to_pass_failed=_count_outcome(results, instance.fail_to_pass, "failed"),
        fail_to_pass_absent=_count_outcome(results, instance.fail_to_pass, "absent"),
        pass_to_pass_failed=_count_outcome(results, instance.pass_to_pass, "failed"),
        pass_to_pass_absent=_count_outcome(results, instance.pass_to_pass, "absent"),
        scoring_log="\n\n".join(step_log),
        embedded_test_restores=restores,
    )
    return _with_stripped(result, stripped)
