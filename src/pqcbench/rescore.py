"""Scoring an already-finished `pqcbench run` log again, without re-running the agent — the
pqcbench counterpart to `inspect score`, for the case Inspect's own tooling can't cover.

`inspect score` replays a scorer against the log with no sandbox, but `patch_scorer`'s first
step is `git diff` inside the agent's sandbox, long gone by then. `inspect eval-retry`
re-runs errored samples from scratch, agent included (checkpointing, Inspect's only
mid-sample resume, is never enabled here). Neither helps when the agent finished fine and
only scoring failed (e.g. a harness-side `HarnessStepError` like a nested dockerd not
starting) — but `patch_scorer` saves the agent's diff to disk (`agent_patch_path`) *before*
any Docker work, so that submission survives and can be scored directly via the same
`score_patch` the live scorer calls.

Everything needed to find it is already in the log: `task_args["agent"]["id"]` and
`task_args["patches_dir"]` (whose name is also the run id — `cli.eval_cmds.run` names both
`run-<id>`), and the per-instance budgets in `eval.metadata` (`task.py`). A rescored sample
gets the same `Score` a live one would (`scoring.build_score`); its original error moves to
`error_retries` rather than being dropped."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
import logging
from pathlib import Path
from typing import Any, Literal

from inspect_ai.log import EvalLog, EvalRetryError, EvalSample, recompute_metrics
from pydantic import BaseModel, ConfigDict

from pqcbench.authoring.environments import load_environment
from pqcbench.authoring.validate import load_instance
from pqcbench.campaign import campaign_results_dir, runs_dir
from pqcbench.docker.client import DockerClient
from pqcbench.eval.agent_runs import AGENT_RUNS_STORE_KEY, runs_from_store
from pqcbench.inspect_task.scoring import (
    agent_patch_path,
    build_score,
    component_diagnosis,
    scoring_inputs,
    write_scoring_log,
)
from pqcbench.report import results_entry
from pqcbench.scorer.patch_scorer import score_patch

logger = logging.getLogger(__name__)

# `patch_scorer`'s registered name — used only if a log's header somehow lists no scorer.
_DEFAULT_SCORER_NAME = "patch_scorer"


class SampleOutcome(BaseModel):
    """What `rescore_log` did with one sample. `"skipped"`: no saved patch, so nothing to
    score (the sample failed before scoring started — it needs a real rerun). `"failed"`:
    scoring itself raised again; the sample is left exactly as it was."""

    model_config = ConfigDict(frozen=True)

    instance_id: str
    status: Literal["rescored", "skipped", "failed"]
    detail: str


def _task_args(log: EvalLog) -> dict[str, Any]:
    return log.eval.task_args or {}


def log_agent_id(log: EvalLog) -> str:
    """The agent id `cli run` passed to `inspect_task.pqcbench` for this log."""
    agent = _task_args(log).get("agent")
    agent_id = agent.get("id") if isinstance(agent, dict) else None
    if not isinstance(agent_id, str):
        raise ValueError(f"{log.location}: no agent id in the log's task_args")
    return agent_id


def log_run_name(log: EvalLog) -> str:
    """`run-<id>`: the name of both this run's patches directory and its `run-*.json`."""
    patches_dir = _task_args(log).get("patches_dir")
    if not isinstance(patches_dir, str):
        raise ValueError(f"{log.location}: no patches_dir in the log's task_args")
    return Path(patches_dir).name


def run_locations(
    log: EvalLog, results_dir: Path, campaigns_root: Path | None = None
) -> tuple[Path, Path]:
    """(patches root, directory holding the run's `run-*.json`) for `log`. A plain `pqcbench
    run` keeps both under `results_dir`; a `pqcbench campaign run` keeps its patches under
    `results_dir/campaigns/<name>/` and its run files in the git-tracked campaign directory
    (the log's metadata names the campaign; see `inspect_task.pqcbench`)."""
    campaign = (log.eval.metadata or {}).get("campaign")
    if isinstance(campaign, str):
        return campaign_results_dir(results_dir, campaign) / "patches", runs_dir(
            campaign, campaigns_root
        )
    return results_dir / "patches", results_dir


def _usage(sample: EvalSample) -> tuple[int, float]:
    """(total tokens, total cost) summed over every model the sample used — the same sums
    `TaskState.token_usage`/`cost_usage` return live."""
    usages = sample.model_usage.values()
    tokens = sum(usage.total_tokens for usage in usages)
    cost = sum(usage.total_cost for usage in usages if usage.total_cost is not None)
    return tokens, cost


def _describe(score_value: Any) -> str:
    value = score_value if isinstance(score_value, dict) else {}
    rejection = value.get("rejection_reason")
    return (
        f"{value.get('correct')}: F2P {value.get('fail_to_pass')}, "
        f"P2P {value.get('pass_to_pass')}" + (f" (rejected: {rejection})" if rejection else "")
    )


def _finalize_status(log: EvalLog) -> None:
    """Flip an errored or cancelled log to `"success"` once every expected sample is present
    and none still carries an error — the state a clean run would have ended in. A cancel
    that landed during scoring (the agent already submitted) leaves the same recoverable
    state as a scoring error: the sample's error is a `CancelledError`, its patch is saved."""
    samples = log.samples or []
    expected = (log.eval.dataset.samples or 0) * (log.eval.config.epochs or 1)
    if (
        log.status in ("error", "cancelled")
        and len(samples) >= expected
        and all(sample.error is None for sample in samples)
    ):
        log.status = "success"
        log.error = None


def rescore_log(  # pylint: disable=too-many-arguments,too-many-locals
    log: EvalLog,
    *,
    bench_root: Path,
    patches_root: Path,
    client: DockerClient,
    github_token: str | None,
    rescore_all: bool = False,
    jobs: int = 1,
) -> list[SampleOutcome]:
    """Score `log`'s unscored samples (every sample, with `rescore_all`) from their saved
    patches under `patches_root/<run name>/`, mutating `log` in place: new scores, errors
    moved to `error_retries`, metrics recomputed, status finalized. Blocking — calls into
    Docker directly, `jobs` samples at a time."""
    if log.samples is None:
        raise ValueError(f"{log.location}: log has no samples")
    if (log.eval.config.epochs or 1) > 1:
        # Saved patch filenames aren't per-epoch, so each epoch overwrote the last.
        raise ValueError(f"{log.location}: logs with more than one epoch can't be rescored")

    agent_id = log_agent_id(log)
    patches_dir = patches_root / log_run_name(log)
    budgets = log.eval.metadata or {}
    scorer_name = log.eval.scorers[0].name if log.eval.scorers else _DEFAULT_SCORER_NAME

    def one(sample: EvalSample) -> SampleOutcome | None:
        if sample.scores and not rescore_all:
            return None
        instance_id = str(sample.id)
        patch_path = agent_patch_path(patches_dir, agent_id, log.eval.model, instance_id)
        if not patch_path.is_file():
            return SampleOutcome(
                instance_id=instance_id,
                status="skipped",
                detail=f"no saved patch at {patch_path} — the sample failed before "
                "scoring started, so it needs a real rerun",
            )

        logger.info("[%s] rescoring saved patch %s", instance_id, patch_path)
        instance_dir = bench_root / "instances" / instance_id
        instance = load_instance(instance_dir)
        try:
            result = score_patch(
                instance,
                load_environment(instance_dir),
                client,
                agent_patch_text=patch_path.read_text(),
                github_token=github_token,
                **scoring_inputs(bench_root, instance),
            )
        except Exception as exc:  # pylint: disable=broad-exception-caught
            # Reported, not swallowed: the caller surfaces every failure and exits non-zero,
            # but one bad sample shouldn't throw away the others already scored in this log.
            return SampleOutcome(instance_id=instance_id, status="failed", detail=repr(exc))

        write_scoring_log(patch_path, result)
        total_tokens, total_cost_usd = _usage(sample)
        score = build_score(
            result,
            agent_id=agent_id,
            stop_reason=str(sample.output.stop_reason),
            total_tokens=total_tokens,
            total_cost_usd=total_cost_usd,
            max_agent_messages=budgets.get("max_agent_messages"),
            max_per_instance_tokens=budgets.get("max_per_instance_tokens"),
            max_agent_cost_usd=budgets.get("max_agent_cost_usd"),
            agent_runs=runs_from_store(sample.store.get(AGENT_RUNS_STORE_KEY)),
            diagnosis=component_diagnosis(bench_root, instance, result),
        )
        sample.scores = {scorer_name: score}
        if sample.error is not None:
            retried = EvalRetryError(
                message=sample.error.message,
                traceback=sample.error.traceback,
                traceback_ansi=sample.error.traceback_ansi,
            )
            sample.error_retries = [*(sample.error_retries or []), retried]
            sample.error = None
        return SampleOutcome(
            instance_id=instance_id, status="rescored", detail=_describe(score.value)
        )

    if jobs > 1:
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            done = list(pool.map(one, log.samples))
    else:
        done = [one(sample) for sample in log.samples]
    outcomes = [outcome for outcome in done if outcome is not None]

    if any(outcome.status == "rescored" for outcome in outcomes):
        recompute_metrics(log)
        _finalize_status(log)
    return outcomes


def _reconstructed_metadata(log: EvalLog) -> dict[str, Any]:
    """Run metadata for a `run-*.json` the run itself never wrote (interrupted before
    `report.write_results`), rebuilt from what the log header records. Same keys as
    `report.build_run_metadata`, except `settings`: the run's full `EvalSettings` aren't in
    the log, only the per-instance budgets (`eval.metadata`), so that's what it carries.
    `reconstructed_by` marks the file as rebuilt, not written by the run."""
    return {
        "started_at": log.eval.created,
        "inspect_ai_version": (log.eval.packages or {}).get("inspect_ai"),
        "agents": [log_agent_id(log)],
        "models": [log.eval.model],
        "limit": log.eval.config.limit,
        "settings": log.eval.metadata or {},
        "reconstructed_by": "pqcbench rescore",
    }


def update_run_results(log: EvalLog, results_dir: Path) -> tuple[Path, bool]:
    """Write `log`'s fresh entry (`report.results_entry`) into its run's
    `results_dir/run-<id>.json`, so the file `merge-results` reads reflects the rescore.
    Returns the file's path and whether this call created it.

    Normally the file exists and the entry is replaced in place. An entry matches on model
    + the exact instance ids it covers + agent; the agent check also accepts `None`, since
    an entry written while every sample was still unscored has no agent recorded
    (`report._log_agent` reads it off a score). If the run was interrupted before writing
    the file at all (e.g. cancelled mid-scoring), it's created with metadata rebuilt from the
    log; rescoring another log from that same run then appends to it."""
    run_path = results_dir / f"{log_run_name(log)}.json"
    created = not run_path.is_file()
    raw: dict[str, Any] = (
        {"metadata": _reconstructed_metadata(log), "models": []}
        if created
        else json.loads(run_path.read_text())
    )
    agent_id = log_agent_id(log)
    instance_ids = [str(sample.id) for sample in log.samples or []]

    def matches(entry: dict[str, Any], agents: tuple[str | None, ...]) -> bool:
        return (
            entry.get("model") == log.eval.model
            and entry.get("agent") in agents
            and [sample.get("instance_id") for sample in entry.get("samples", [])] == instance_ids
        )

    entries: list[dict[str, Any]] = raw.setdefault("models", [])
    candidates = [i for i, entry in enumerate(entries) if matches(entry, (agent_id,))] or [
        i for i, entry in enumerate(entries) if matches(entry, (None,))
    ]
    metadata = raw.get("metadata") or {}
    if not candidates and "reconstructed_by" in metadata:
        # A file rescore itself rebuilt only holds the logs rescored so far.
        entries.append(results_entry(log))
        metadata["agents"] = sorted({*metadata.get("agents", []), agent_id})
        metadata["models"] = sorted({*metadata.get("models", []), log.eval.model})
    elif len(candidates) == 1:
        entries[candidates[0]] = results_entry(log)
    else:
        raise ValueError(
            f"{run_path}: expected exactly one entry for {agent_id}/{log.eval.model}, "
            f"found {len(candidates)}"
        )
    results_dir.mkdir(parents=True, exist_ok=True)
    run_path.write_text(json.dumps(raw, indent=2) + "\n")
    return run_path, created
