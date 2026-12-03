"""What each agent did, step by step, from a campaign's Inspect logs (`campaign analyze`).

The run files keep each trajectory's totals (turns, tokens, cost, time, the agent's own
build and test attempts); the step-by-step actions are only in the `.eval` transcripts,
which stay out of git. This reads them and writes committable views:

- `trajectory_steps.csv`: one row per tool call, with its `kind` (`STEP_KINDS`).
- `trajectories.csv`: one row per counted result: steps per kind, tool errors, when the
  agent first edited, built and tested, and whether it changed code after its last test.
- `trajectory_summary.csv`: per agent, model and outcome (resolved or not): means and
  medians of those, so resolved and unresolved trajectories can be compared.
- `agent_attempts.csv`: one row per build or test command the agent ran in its own sandbox
  (`eval.agent_runs.AgentRun`, from the sample's store): its outcome and, where the runner's
  output or reports gave them, how many of the tests it could see passed and failed.

Build and test steps are classified by `eval.agent_runs.classify_command`, the same
classifier that records the agent's own attempts; the rest by `step_kind`'s patterns.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from pathlib import Path
from statistics import mean, median
from typing import TYPE_CHECKING, Any

from pqcbench.eval.agent_runs import AGENT_RUNS_STORE_KEY, classify_command, runs_from_store

if TYPE_CHECKING:
    from inspect_ai.log import EvalLog, EvalSample

    from pqcbench.report import MergedResult

STEP_KINDS = ("explore", "edit", "build", "test", "git", "other")
_MAX_COMMAND_CHARS = 300

# A command that writes a file: a redirect into a path, in-place edits, heredocs into a
# file, patch tools, or a script that opens a file for writing.
_EDIT_RE = re.compile(
    r"(?<![<>&0-9])>{1,2}\s*(?!/dev/null|&)[\w./~-]|\btee\b|\bsed\s+(-\w*\s+)*-i|\bperl\s+-\w*i|"
    r"\bpatch\b|\bgit\s+apply\b|\bapply_patch\b|open\([^)]*['\"][wa]['\"]|write_text\(|"
    r"\bmv\b|\bcp\b|\brm\b|\bmkdir\b|\btouch\b"
)
_GIT_RE = re.compile(
    r"^\s*(cd\s+\S+\s*&&\s*)?git\s+(status|diff|log|show|add|stash|checkout|reset)\b"
)
_EXPLORE_RE = re.compile(
    r"\b(ls|cat|head|tail|grep|rg|find|tree|wc|less|more|sed\s+-n|awk|file|stat|which|"
    r"pwd|echo|nl|diff)\b"
)
# The ACI agent's own tools, by name.
_TOOL_KINDS = {
    "open": "explore",
    "goto": "explore",
    "scroll_up": "explore",
    "scroll_down": "explore",
    "search_file": "explore",
    "search_dir": "explore",
    "find_file": "explore",
    "edit": "edit",
    "create": "edit",
    "submit": "other",
}


def step_kind(function: str, command: str) -> str:
    """One of `STEP_KINDS` for a tool call: `function` is the tool's name, `command` the
    shell command for a shell tool (empty otherwise). Build and test take precedence, then
    edits (a command that writes a file), git, then exploring."""
    if function in _TOOL_KINDS:
        return _TOOL_KINDS[function]
    classified = classify_command(command) if command else None
    if classified is not None:
        return classified[1]
    if _GIT_RE.search(command):
        return "git"
    if _EDIT_RE.search(command):
        return "edit"
    if _EXPLORE_RE.search(command):
        return "explore"
    return "other"


def _command_of(arguments: Mapping[str, Any]) -> str:
    for key in ("command", "cmd", "code"):
        value = arguments.get(key)
        if isinstance(value, str):
            return value
    return ""


def sample_steps(sample: EvalSample) -> list[dict[str, Any]]:
    """Every tool call in `sample`'s transcript, in order, with its kind and whether its
    result was an error (and which: `timeout`, `parsing`, ...)."""
    errors: dict[str, str] = {}
    for message in sample.messages:
        if message.role == "tool" and message.error is not None and message.tool_call_id:
            errors[message.tool_call_id] = message.error.type
    steps: list[dict[str, Any]] = []
    for message in sample.messages:
        if message.role != "assistant" or not message.tool_calls:
            continue
        for call in message.tool_calls:
            command = _command_of(call.arguments or {})
            steps.append(
                {
                    "step": len(steps) + 1,
                    "tool": call.function,
                    "kind": step_kind(call.function, command),
                    "error": errors.get(call.id, ""),
                    "command": " ".join(command.split())[:_MAX_COMMAND_CHARS],
                }
            )
    return steps


def _first(steps: list[dict[str, Any]], kind: str) -> int | None:
    return next((s["step"] for s in steps if s["kind"] == kind), None)


def trajectory_row(steps: list[dict[str, Any]]) -> dict[str, Any]:
    """One result's step counts per kind and its milestones (`None` when never reached)."""
    last_test = max((s["step"] for s in steps if s["kind"] == "test"), default=None)
    row: dict[str, Any] = {
        "tool_calls": len(steps),
        **{f"{kind}_steps": sum(s["kind"] == kind for s in steps) for kind in STEP_KINDS},
        "tool_errors": sum(bool(s["error"]) for s in steps),
        "tool_timeouts": sum(s["error"] == "timeout" for s in steps),
        "first_edit_step": _first(steps, "edit"),
        "first_build_step": _first(steps, "build"),
        "first_test_step": _first(steps, "test"),
        "ran_tests": last_test is not None,
        "edits_after_last_test": (
            sum(s["kind"] == "edit" and s["step"] > last_test for s in steps)
            if last_test is not None
            else None
        ),
        "last_step_kind": steps[-1]["kind"] if steps else "",
    }
    return row


ROW_KEYS = ("instance_id", "agent", "model", "source_run")
TRAJECTORY_FIELDS = [
    *ROW_KEYS,
    "resolved",
    "rejection_reason",
    "turn_count",
    "total_cost_usd",
    "tool_calls",
    *(f"{kind}_steps" for kind in STEP_KINDS),
    "tool_errors",
    "tool_timeouts",
    "first_edit_step",
    "first_build_step",
    "first_test_step",
    "ran_tests",
    "edits_after_last_test",
    "last_step_kind",
]
STEP_FIELDS = [*ROW_KEYS, "step", "tool", "kind", "error", "command"]
SUMMARY_FIELDS = [
    "agent",
    "model",
    "resolved",
    "results",
    "mean_tool_calls",
    "median_tool_calls",
    *(f"share_{kind}" for kind in STEP_KINDS),
    "share_ran_tests",
    "median_first_edit_step",
    "median_first_test_step",
    "mean_edits_after_last_test",
    "mean_tool_timeouts",
    "mean_cost_usd",
]


def _keyed(row: MergedResult) -> dict[str, Any]:
    return {
        "instance_id": row.instance_id,
        "agent": row.agent,
        "model": row.model.removeprefix("openrouter/"),
        "source_run": row.source_run,
    }


def trajectory_views(
    rows: Iterable[MergedResult], samples: Mapping[tuple[str, str], EvalSample]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    """`(trajectories, steps, missing)` for `rows`, each read from `samples` keyed by
    `(source_run, instance_id)`; `missing` names the rows with no transcript found."""
    trajectories: list[dict[str, Any]] = []
    all_steps: list[dict[str, Any]] = []
    missing: list[str] = []
    for row in rows:
        sample = samples.get((row.source_run, row.instance_id))
        if sample is None:
            missing.append(f"{row.source_run}/{row.instance_id}/{row.model}")
            continue
        steps = sample_steps(sample)
        key = _keyed(row)
        all_steps.extend({**key, **step} for step in steps)
        trajectories.append(
            {
                **key,
                "resolved": row.score == "C",
                "rejection_reason": row.rejection_reason or "",
                "turn_count": row.turn_count,
                "total_cost_usd": row.total_cost_usd,
                **trajectory_row(steps),
            }
        )
    return trajectories, all_steps, missing


ATTEMPT_FIELDS = [
    *ROW_KEYS,
    "attempt",
    "kind",
    "runner",
    "outcome",
    "tests_passed",
    "tests_failed",
    "source",
]


def attempt_views(
    rows: Iterable[MergedResult], samples: Mapping[tuple[str, str], EvalSample]
) -> list[dict[str, Any]]:
    """One row per build/test attempt the agent recorded (`AGENT_RUNS_STORE_KEY`), for every
    row of `rows` with a transcript in `samples` (`trajectory_views` reports the missing
    ones). `attempt` counts from 1 in the order the agent ran them."""
    out: list[dict[str, Any]] = []
    for row in rows:
        sample = samples.get((row.source_run, row.instance_id))
        if sample is None:
            continue
        key = _keyed(row)
        for n, run in enumerate(runs_from_store(sample.store.get(AGENT_RUNS_STORE_KEY)), 1):
            out.append(
                {
                    **key,
                    "attempt": n,
                    "kind": run.kind,
                    "runner": run.runner,
                    "outcome": run.outcome,
                    "tests_passed": run.tests_passed,
                    "tests_failed": run.tests_failed,
                    "source": run.source,
                }
            )
    return out


def _avg(values: list[float]) -> float | None:
    return round(mean(values), 3) if values else None


def _mid(values: list[float]) -> float | None:
    return median(values) if values else None


def trajectory_summary(trajectories: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Per (agent, model, resolved): means/medians of `trajectories`' columns. A `share_*`
    is that kind's share of all the group's tool calls."""
    groups: dict[tuple[Any, Any, bool], list[dict[str, Any]]] = {}
    for t in trajectories:
        groups.setdefault((t["agent"], t["model"], t["resolved"]), []).append(t)
    out: list[dict[str, Any]] = []
    for (agent, model, resolved), group in sorted(groups.items(), key=lambda g: str(g[0])):
        calls = sum(t["tool_calls"] for t in group) or 1
        out.append(
            {
                "agent": agent,
                "model": model,
                "resolved": resolved,
                "results": len(group),
                "mean_tool_calls": _avg([t["tool_calls"] for t in group]),
                "median_tool_calls": _mid([t["tool_calls"] for t in group]),
                **{
                    f"share_{kind}": round(sum(t[f"{kind}_steps"] for t in group) / calls, 3)
                    for kind in STEP_KINDS
                },
                "share_ran_tests": round(sum(t["ran_tests"] for t in group) / len(group), 3),
                "median_first_edit_step": _mid(
                    [t["first_edit_step"] for t in group if t["first_edit_step"] is not None]
                ),
                "median_first_test_step": _mid(
                    [t["first_test_step"] for t in group if t["first_test_step"] is not None]
                ),
                "mean_edits_after_last_test": _avg(
                    [
                        t["edits_after_last_test"]
                        for t in group
                        if t["edits_after_last_test"] is not None
                    ]
                ),
                "mean_tool_timeouts": _avg([t["tool_timeouts"] for t in group]),
                "mean_cost_usd": _avg([t["total_cost_usd"] or 0.0 for t in group]),
            }
        )
    return out


def campaign_samples(
    logs_dir: Path, run_metadata: Mapping[str, Mapping[str, Any]]
) -> dict[tuple[str, str], EvalSample]:
    """Every sample in `logs_dir`'s `.eval` logs, keyed by `(run file name, instance id)`. A
    log belongs to the run whose patches directory it wrote (`rescore.log_run_name`), or, for
    a carried-over run, the run whose `carried_over.log` names it."""
    # pylint: disable-next=import-outside-toplevel
    from inspect_ai.log import read_eval_log

    carried = {
        str(meta.get("campaign", {}).get("carried_over", {}).get("log")): run
        for run, meta in run_metadata.items()
        if (meta.get("campaign") or {}).get("carried_over")
    }
    samples: dict[tuple[str, str], EvalSample] = {}
    for path in sorted(logs_dir.glob("*.eval")):
        log: EvalLog = read_eval_log(str(path))
        # The run's patches directory is named after its run file (`rescore.log_run_name`).
        patches_dir = (log.eval.task_args or {}).get("patches_dir")
        run = carried.get(path.name) or (Path(patches_dir).name if patches_dir else "")
        if run not in run_metadata:
            continue
        for sample in log.samples or []:
            samples[(run, str(sample.id))] = sample
    return samples
