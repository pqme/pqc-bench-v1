"""Scoring an agent's submitted patch: extract it via `git diff` from the agent's sandbox,
save it to disk for later reference, then apply/test it in a separate harness-controlled
container via `scorer.patch_scorer.score_patch`. See `task.py` for the thin orchestrator
that wires this together with `dataset.py` into an Inspect `Task`.

`patch_scorer` is a synchronous, blocking call under the hood (it shells out to Docker and
waits on real builds/test runs) — running it directly inside an `async def score` would
block Inspect's event loop and serialize otherwise-concurrent sample scoring. It's offloaded
to a thread pool via `run_in_executor`, gated by a semaphore sized from
`EvalSettings.max_docker_concurrency` so a big run doesn't launch unbounded concurrent
Docker builds."""

from __future__ import annotations

import asyncio
import functools
import logging
import os
from collections.abc import Sequence
from typing import Any
from pathlib import Path

from inspect_ai.scorer import (
    CORRECT,
    INCORRECT,
    Score,
    ScoreReducer,
    Scorer,
    Target,
    accuracy,
    mean_score,
    score_reducer,
    scorer,
)
from inspect_ai.solver import TaskState
from inspect_ai.util import sandbox

from pqcbench.authoring.components import component_matrix, diagnose_components
from pqcbench.authoring.diff_split import TEST_FILE_CHANGE_KINDS, TestFileChange
from pqcbench.authoring.validate import load_all_instances
from pqcbench.docker.client import DockerClient
from pqcbench.docker.sandbox import GITHUB_TOKEN_ENV_VAR
from pqcbench.eval.agent_runs import AGENT_RUNS_STORE_KEY, AgentRun, runs_from_store, summarize_runs
from pqcbench.schema import Environment, Instance
from pqcbench.scorer.patch_scorer import TEST_OUTCOME_COUNT_KEYS, ScoreResult, score_patch

from .dataset import (
    _read_dependency_patch,
    _read_provided_patches,
    _read_scope_paths,
    _read_test_patch,
    _slug,
)

logger = logging.getLogger(__name__)


def test_change_counts(changes: Sequence[TestFileChange]) -> dict[str, int]:
    """`test_files_<kind>`: how many of `changes` are of each kind (`diff_split.
    TEST_FILE_CHANGE_KINDS`), every kind present, so each is a sortable column."""
    return {
        f"test_files_{kind}": sum(1 for change in changes if change.change == kind)
        for kind in TEST_FILE_CHANGE_KINDS
    }


def _pct_of_budget(used: float | None, limit: float | None) -> float | None:
    """`used/limit` as a fraction, or `None` when either side is unknown/unlimited — the
    viewer shows the raw used/limit numbers anyway, this is just for an at-a-glance ratio."""
    if used is None or not limit:
        return None
    return used / limit


def component_diagnosis(bench_root: Path, instance: Instance, result: ScoreResult) -> dict | None:
    """Which components of a whole migration this run fell short on (`diagnose_components`),
    or `None` for a variant or a parent with no measured variants. Read from the run's
    per-test results, so a rescore gives the same answer as a live run."""
    if instance.parent_id is not None or not result.test_results:
        return None
    variants = [
        loaded
        for loaded in load_all_instances(bench_root, include_variants=True)
        if loaded.parent_id == instance.id and loaded.discovery_fingerprint is not None
    ]
    if not variants:
        return None
    matrix = component_matrix(instance, variants)
    return diagnose_components(matrix, instance, result.test_results).summary()


def _explanation_with_components(explanation: str, diagnosis: dict | None) -> str:
    """Put the component verdict first in the sample's explanation, where the viewer shows it."""
    if diagnosis is None:
        return explanation
    verdict = diagnosis["verdict"]
    line = f"Components failing: {', '.join(verdict) if verdict else 'none'}"
    return f"{line}\n{explanation}"


def agent_patch_path(patches_dir: Path, agent_id: str, model: str, instance_id: str) -> Path:
    """Where `_write_agent_patch` saves (and `pqcbench.rescore` later finds) one sample's
    submitted diff."""
    return patches_dir / f"{_slug(agent_id)}__{_slug(model)}__{instance_id}.patch"


def scoring_log_path(patch_path: Path) -> Path:
    """Where the scoring container's build/test output for one sample is saved: next to
    its agent patch, same name, `.log` (`ScoreResult.scoring_log`)."""
    return patch_path.with_suffix(".log")


def write_scoring_log(patch_path: Path, result: ScoreResult) -> None:
    """Save `result.scoring_log` next to the sample's agent patch, if scoring ran any
    Docker step (a submission rejected before that has none)."""
    if result.scoring_log:
        scoring_log_path(patch_path).write_text(result.scoring_log)


def _write_agent_patch(
    patches_dir: Path, agent_id: str, model: str, instance: Instance, patch_text: str
) -> Path:
    """Save the agent's submitted diff to `patches_dir` — the same kind of artifact
    `gold_patch`/`test_patch` are for the *human* migration, but for what a given
    (agent, model) pair actually produced, for later inspection independent of
    `inspect view`'s log format. Written whether or not the patch scored correctly; an
    incorrect submission is still useful to have on hand. Not part of the frozen instance
    directory (bench/instances/) — unlike gold/test patches, this varies per run/agent/
    model, so it lives under `results/` alongside the rest of a run's output.

    Filename is keyed by (agent_id, model, instance.id) — all three, not just model+
    instance — so two agents scored against the same model+instance in the same
    `patches_dir` (a multi-agent comparison run) never collide on disk."""
    patches_dir.mkdir(parents=True, exist_ok=True)
    path = agent_patch_path(patches_dir, agent_id, model, instance.id)
    path.write_text(patch_text)
    return path


def build_score(  # pylint: disable=too-many-arguments
    result: ScoreResult,
    *,
    agent_id: str,
    stop_reason: str,
    total_tokens: int,
    total_cost_usd: float,
    max_agent_messages: int | None,
    max_per_instance_tokens: int | None,
    max_agent_cost_usd: float | None,
    agent_runs: list[AgentRun] | None = None,
    diagnosis: dict | None = None,
) -> Score:
    """The Inspect `Score` for one sample's `ScoreResult` plus its episode-level usage.
    Shared by `patch_scorer` (live, usage read off `TaskState`) and `pqcbench.rescore`
    (after the fact, usage read off the logged `EvalSample`), so a rescored sample's
    `Score.value` has exactly the same keys as one scored live.

    `agent_runs` are the build/test attempts the agent made in its own sandbox before
    submitting (`eval.agent_runs`): summary counts go in `Score.value` (sortable columns)
    and the full per-attempt list in `Score.metadata`."""
    runs = agent_runs or []
    return Score(
        value={
            "correct": CORRECT if result.correct else INCORRECT,
            "fail_to_pass": f"{result.fail_to_pass_passed}/{result.fail_to_pass_total}",
            "none_to_pass": f"{result.none_to_pass_passed}/{result.none_to_pass_total}",
            "pass_to_pass": f"{result.pass_to_pass_passed}/{result.pass_to_pass_total}",
            # The rest of each list split into failed (reported, did not pass) and absent
            # (never reported, e.g. its package did not build); None when no tests ran.
            **{key: getattr(result, key) for key in TEST_OUTCOME_COUNT_KEYS},
            # None for a normal graded outcome (whether or not it actually passed);
            # set only when the submission was disqualified before any Docker work —
            # see ScoreResult.rejection_reason's docstring for the possible values.
            "rejection_reason": result.rejection_reason,
            # Test files the submission changed, by kind: those changes were discarded
            # before scoring (patch_scorer.strip_test_changes); each file is in metadata.
            **test_change_counts(result.stripped_test_changes),
            # Test items inside source files the submission changed, put back before the
            # tests ran (embedded_tests); the per-file detail is in metadata.
            "inline_tests_restored": sum(len(r.restored) for r in result.embedded_test_restores),
            "inline_tests_dropped": sum(len(r.dropped) for r in result.embedded_test_restores),
            # Episode-level aggregates (Inspect sums these across every model call
            # already made in this sample). Per-turn usage/stop-reason — one entry per
            # individual model call — is recovered post-hoc from the run's
            # EvalLog.samples[*].events in report.py, which is where Inspect actually
            # records it; TaskState has no per-message usage to read here.
            "stop_reason": stop_reason,
            "total_tokens": total_tokens,
            "total_cost_usd": total_cost_usd,
            "agent": agent_id,
            # Whole migrations with measured variants only: every failed graded test
            # accounted for (`ComponentDiagnosis.verdict`: components with a failed isolating
            # test, `a+b` for a failed test shared by a and b, `uncovered`, `pass-to-pass`;
            # "" only when nothing failed), so it sorts as a column in `inspect view`.
            "failing_components": (
                ",".join(diagnosis["verdict"]) if diagnosis is not None else None
            ),
            # Per-instance budget limits alongside the usage above, so a "used X of
            # budget Y" column pair is available for this sample. `None` means that
            # budget axis was left unlimited for this run.
            "max_agent_messages": max_agent_messages,
            "max_per_instance_tokens": max_per_instance_tokens,
            "max_agent_cost_usd": max_agent_cost_usd,
            "tokens_pct_of_budget": _pct_of_budget(total_tokens, max_per_instance_tokens),
            "cost_pct_of_budget": _pct_of_budget(total_cost_usd, max_agent_cost_usd),
            **summarize_runs(runs),
        },
        explanation=_explanation_with_components(result.explanation, diagnosis),
        metadata={
            "test_results": result.test_results,
            "stripped_test_changes": [c.model_dump() for c in result.stripped_test_changes],
            "embedded_test_restores": [r.model_dump() for r in result.embedded_test_restores],
            "component_diagnosis": diagnosis,
            "agent_runs": [run.model_dump() for run in runs],
        },
    )


@score_reducer(name="correct_mean")
def correct_mean() -> ScoreReducer:
    """Inspect reduces every sample's score across epochs before computing metrics — even
    with one epoch — and its default `mean` reducer converts *every* key of a dict-valued
    `Score.value` to a float, logging "Unable to convert value to float" for each of the
    non-numeric ones ("16/16", "tool_calls", `None`, ...). Only `correct` feeds a metric,
    so reduce just that key and carry the rest over from the first epoch unchanged."""
    mean = mean_score()

    def reduce(scores: list[Score]) -> Score:
        first = scores[0]
        if not isinstance(first.value, dict):
            return mean(scores)
        only_correct = [
            Score(value={"correct": s.value["correct"]})
            for s in scores
            if isinstance(s.value, dict)
        ]
        reduced = mean(only_correct)
        assert isinstance(reduced.value, dict)
        return reduced.model_copy(update={"value": {**first.value, **reduced.value}})

    return reduce


@scorer(metrics={"correct": [accuracy()]})
def patch_scorer(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    instances_by_id: dict[str, Instance],
    environments_by_instance_id: dict[str, Environment],
    bench_root: Path,
    client: DockerClient,
    max_concurrency: int,
    patches_dir: Path,
    agent_id: str,
    max_agent_messages: int | None = None,
    max_per_instance_tokens: int | None = None,
    max_agent_cost_usd: float | None = None,
) -> Scorer:
    """Extract the agent's changes via `git diff` from its sandbox, save that patch to disk
    (`_write_agent_patch`) for later reference, then apply/test it in a separate
    harness-controlled container via `score_patch`. `agent_id` identifies which
    `agents.AgentConfig` produced this run — stamped into the saved patch's filename and
    into `Score.value`, since Inspect's own solver registry name isn't a reliable stand-in
    for it (see `eval/agents.py`'s module docstring).

    `Score.value` is a dict, not a bare CORRECT/INCORRECT scalar — every flat, sortable
    fact about this sample (the F2P/N2P/P2P breakdown, usage vs. budget, stop/rejection
    reason, agent id) lives there rather than in `Score.metadata`, because only
    `Score.value` entries can be surfaced as columns in Inspect's log-viewer Sample List
    grid (`TaskSamplesColumn.score(scorer, score)` — see `task.py`'s `viewer=` wiring); a
    plain `Score.metadata` field never appears there, only in the per-sample detail view.
    `@scorer(metrics={"correct": [accuracy()]})` above declares an aggregate metric for
    only the `correct` key — every other key still flows through per-sample, just with no
    run-level aggregate computed for it (confirmed live: an extra dict key with no
    matching `metrics` entry round-trips through `inspect_eval` with no error and remains
    readable off `sample.scores[...].value` — verified against a real `inspect_ai` eval
    before relying on it, per this project's own "verify third-party claims" convention).
    `test_results` (a nested `dict[str, bool]`, one entry per test id) doesn't fit
    `Score.value`'s flat `Mapping[str, scalar]` shape, so it's the one field that stays in
    `Score.metadata` instead.

    `max_agent_messages`/`max_per_instance_tokens`/`max_agent_cost_usd` are the same
    per-instance budgets already enforced as Task-level limits in `task.py` (`message_limit`/
    `token_limit`/`cost_limit`) — passed in again here purely so they land in `Score.value`
    next to the actual usage, so a "used X of budget Y" column pair is available without
    cross-referencing the run's Task-level metadata (see `task.py`'s `InspectTask(metadata=
    ...)`).

    The GitHub token that authenticates the scoring clone is read from
    `GITHUB_TOKEN_ENV_VAR` at scoring time, never taken as an argument: Inspect records a
    scorer's arguments in the log (`results.scores[].params`), and from there they reached
    every run file."""
    semaphore = asyncio.Semaphore(max_concurrency)

    async def score(state: TaskState, target: Target) -> Score:
        del target  # unused: this task has no fixed target, correctness comes from tests
        instance = instances_by_id[str(state.sample_id)]
        env = environments_by_instance_id[instance.id]

        # `git diff` alone misses brand-new files the agent created but never `git add`ed
        # (extremely common — an agent adding a new class has no reason to know it needs
        # to stage it). Stage everything first so the diff reflects the full change set.
        repo_dir = f"{env.workdir}/repo"
        await sandbox().exec(["git", "add", "-A"], cwd=repo_dir)
        diff_result = await sandbox().exec(["git", "diff", "--cached", "--binary"], cwd=repo_dir)
        agent_patch_text = diff_result.stdout
        test_patch_text = _read_test_patch(bench_root, instance)
        dependency_patch_text = _read_dependency_patch(bench_root, instance)
        provided_patch_texts = _read_provided_patches(bench_root, instance)
        scope_paths = _read_scope_paths(bench_root, instance)
        patch_path = _write_agent_patch(
            patches_dir, agent_id, str(state.model), instance, agent_patch_text
        )
        logger.info(
            "[%s] submitted patch extracted (%d bytes) -> %s; waiting for a Docker slot",
            instance.id,
            len(agent_patch_text),
            patch_path,
        )

        loop = asyncio.get_event_loop()
        async with semaphore:
            logger.info("[%s] scoring in isolated harness container", instance.id)
            result = await loop.run_in_executor(
                None,
                functools.partial(
                    score_patch,
                    instance,
                    env,
                    client,
                    agent_patch_text=agent_patch_text,
                    test_patch_text=test_patch_text,
                    github_token=os.environ.get(GITHUB_TOKEN_ENV_VAR) or None,
                    dependency_patch_text=dependency_patch_text,
                    provided_patch_texts=provided_patch_texts,
                    scope_paths=scope_paths,
                ),
            )
        write_scoring_log(patch_path, result)
        # Counts only, not result.explanation — that lists every failing test id, which
        # can run to hundreds for an instance with a large fail_to_pass.
        logger.info(
            "[%s] scored %s: F2P %d/%d, P2P %d/%d%s",
            instance.id,
            "CORRECT" if result.correct else "INCORRECT",
            result.fail_to_pass_passed,
            result.fail_to_pass_total,
            result.pass_to_pass_passed,
            result.pass_to_pass_total,
            f" (rejected: {result.rejection_reason})" if result.rejection_reason else "",
        )

        return build_score(
            result,
            agent_id=agent_id,
            stop_reason=str(state.output.stop_reason),
            total_tokens=state.token_usage,
            total_cost_usd=state.cost_usage,
            max_agent_messages=max_agent_messages,
            max_per_instance_tokens=max_per_instance_tokens,
            max_agent_cost_usd=max_agent_cost_usd,
            agent_runs=runs_from_store(state.store.get(AGENT_RUNS_STORE_KEY)),
            diagnosis=component_diagnosis(bench_root, instance, result),
        )

    return score


def scoring_inputs(bench_root: Path, instance: Instance) -> dict[str, Any]:
    """`score_patch`'s keyword arguments other than the submission itself: the held-out
    tests, the dependency patch, the provided patches and the scope, read the same way for a
    rescore and a control (`pqcbench.rescore`, `pqcbench.controls`)."""
    return {
        "test_patch_text": _read_test_patch(bench_root, instance),
        "dependency_patch_text": _read_dependency_patch(bench_root, instance),
        "provided_patch_texts": _read_provided_patches(bench_root, instance),
        "scope_paths": _read_scope_paths(bench_root, instance),
    }
