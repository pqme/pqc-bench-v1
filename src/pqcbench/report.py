"""Summarizing `pqcbench run` results (a list of Inspect AI `EvalLog`s, one per model) into
something readable on the console and a small JSON file on disk."""

from __future__ import annotations

import csv
import hashlib
import json
import uuid
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING, Any

from inspect_ai.log import EvalLog, EvalSample
from pydantic import BaseModel, ConfigDict, Field

from pqcbench.authoring.diff_split import TEST_FILE_CHANGE_KINDS, TestFileChange
from pqcbench.embedded_tests import EmbeddedTestRestore
from pqcbench.eval.agent_runs import AGENT_RUN_SUMMARY_KEYS
from pqcbench.scorer.patch_scorer import TEST_OUTCOME_COUNT_KEYS

if TYPE_CHECKING:
    from pqcbench.config import EvalSettings


def build_run_metadata(
    settings: EvalSettings, agent_ids: list[str], model_ids: list[str], limit: int | None
) -> dict[str, Any]:
    """The config one `pqcbench run` invocation used, stamped into its `run-*.json` so results
    copied in from different machines stay traceable to the settings that produced them.
    Local filesystem paths are left out, since they'd expose the machine's username.

    `inspect_ai_version` is the installed distribution's version, read at run time rather
    than taken from `pyproject.toml`'s lower bound — an Inspect upgrade can change model-
    facing behavior (e.g. 0.3.263 changed how OpenRouter replays Gemini reasoning across
    turns), so results from different versions aren't directly comparable and each run
    needs to say which one produced it."""
    return {
        "started_at": datetime.now(timezone.utc).isoformat(),
        "inspect_ai_version": version("inspect-ai"),
        "agents": agent_ids,
        "models": model_ids,
        "limit": limit,
        "settings": settings.model_dump(mode="json", exclude={"bench_root", "results_dir"}),
    }


def _sample_turns(sample: EvalSample) -> list[dict]:
    """Per-model-call usage/stop-reason for one sample, in call order — the actual
    per-turn breakdown item 9 asks for. `EvalSample.events` is where Inspect records this
    (one `ModelEvent` per call, each carrying its own `ModelOutput.usage`/`stop_reason`);
    nothing at the `TaskState`/`Score` level exposes it per-call, only summed across the
    whole episode (see `inspect_task.patch_scorer`'s `total_tokens`/`total_cost_usd`)."""
    turns = []
    for event in sample.events:
        if event.event != "model":
            continue
        usage = event.output.usage
        turns.append(
            {
                "model": event.model,
                "stop_reason": str(event.output.stop_reason),
                "input_tokens": usage.input_tokens if usage else None,
                "output_tokens": usage.output_tokens if usage else None,
                "total_tokens": usage.total_tokens if usage else None,
                "cost_usd": usage.total_cost if usage else None,
            }
        )
    return turns


def _termination_reason(sample: EvalSample) -> str:
    """Why this sample's *episode as a whole* ended — distinct from `stop_reason` in
    `_sample_result`/`_sample_turns`, which is only the *last individual model call's*
    reason (e.g. "tool_calls") and says nothing about whether that call happened because
    the agent submitted normally or because a message/token/cost/time budget cut it off
    (see CLAUDE.md's "Budgets exist at two scopes" for what each limit maps to in
    `EvalSettings`).

    Read from `EvalSample`-level fields (`sample.error`, `sample.limit`) that Inspect only
    populates once the whole sample has finished running — neither is visible from
    `Score`/`TaskState` inside `inspect_task.patch_scorer`, which is why this can't be
    computed there and has to be recovered here instead, the same way `_sample_turns`
    recovers per-call usage from `sample.events` rather than `Score.value`."""
    if sample.error is not None:
        return f"error: {sample.error.message}"
    if sample.limit is not None:
        return f"limit_exceeded:{sample.limit.type} (limit={sample.limit.limit})"
    return "completed"


def _sample_result(sample: EvalSample) -> dict:
    """One instance's full result: final score/explanation, episode-level aggregates
    (already computed once in `inspect_task.patch_scorer`'s `Score.value` — read back from
    there rather than recomputed), and the per-turn breakdown from `_sample_turns`.
    `Score.value` is a dict keyed by fact name (`"correct"`, `"fail_to_pass"`, ...) rather
    than a bare CORRECT/INCORRECT scalar — see `scoring.py`'s docstring for why: only
    `Score.value` entries can become columns in Inspect's own log-viewer Sample List grid,
    a `Score.metadata` field never can."""
    score = next(iter(sample.scores.values())) if sample.scores else None
    value = score.value if score and isinstance(score.value, dict) else {}
    turns = _sample_turns(sample)
    return {
        "instance_id": sample.id,
        "score": value.get("correct"),
        "agent": value.get("agent"),
        # "N/D" ratio strings (e.g. "2/5"), already computed identically for every agent
        # by scorer.patch_scorer (agent-agnostic — it only ever sees a patch, never which
        # agent produced it), so these are directly comparable across agents on the same
        # instance without recomputing anything here.
        "fail_to_pass": value.get("fail_to_pass"),
        "none_to_pass": value.get("none_to_pass"),
        "pass_to_pass": value.get("pass_to_pass"),
        **{key: value.get(key) for key in TEST_OUTCOME_COUNT_KEYS},
        "stop_reason": value.get("stop_reason"),
        "termination_reason": _termination_reason(sample),
        # Why an incorrect submission was incorrect, as scorer.patch_scorer's fixed
        # category (ScoreResult.rejection_reason); None when correct or unscored.
        "rejection_reason": value.get("rejection_reason"),
        # Whole migrations with variants: components whose isolating tests failed.
        "failing_components": value.get("failing_components"),
        "stripped_test_changes": (
            (score.metadata or {}).get("stripped_test_changes", []) if score else []
        ),
        **{
            f"test_files_{kind}": value.get(f"test_files_{kind}") for kind in TEST_FILE_CHANGE_KINDS
        },
        "inline_tests_restored": value.get("inline_tests_restored"),
        "inline_tests_dropped": value.get("inline_tests_dropped"),
        "embedded_test_restores": (
            (score.metadata or {}).get("embedded_test_restores", []) if score else []
        ),
        "component_diagnosis": (score.metadata or {}).get("component_diagnosis") if score else None,
        "total_tokens": value.get("total_tokens"),
        "input_tokens": sum(t["input_tokens"] or 0 for t in turns),
        "output_tokens": sum(t["output_tokens"] or 0 for t in turns),
        "total_cost_usd": value.get("total_cost_usd"),
        "total_time_s": sample.total_time,
        "working_time_s": sample.working_time,
        "turn_count": len(turns),
        # The agent's own build/test attempts before submitting (eval.agent_runs):
        # summary counts from Score.value, the full list from Score.metadata.
        **{key: value.get(key) for key in AGENT_RUN_SUMMARY_KEYS},
        "agent_runs": (score.metadata or {}).get("agent_runs", []) if score else [],
        "turns": turns,
    }


def _log_total_cost_usd(log: EvalLog) -> float | None:
    """Actual dollar cost incurred for this log, summed across every model it used
    (`EvalLog.stats.model_usage`, which Inspect populates natively from each call's real
    usage once pricing is registered — see `cli.eval_cmds.run`). `None` when no model in
    this log ever recorded a cost (e.g. no cost budget was configured for this run, so
    Inspect never registered pricing and `ModelUsage.total_cost` stays unset)."""
    total = None
    for usage in log.stats.model_usage.values():
        if usage.total_cost is None:
            continue
        total = usage.total_cost if total is None else total + usage.total_cost
    return total


def _log_agent(log: EvalLog) -> str | None:
    """The agent that produced `log` — read from its first sample's `Score.value`
    (`inspect_task.patch_scorer` stamps `"agent"` there), since every sample in one log
    shares the same agent (one Inspect `Task` = one agent = one solver — see
    `inspect_task.pqcbench`) and Inspect's own solver registry name isn't a reliable
    stand-in for it (see `agents.py`'s module docstring). Falls back to the agent id
    `cli run` passed as a task arg when no sample was scored (e.g. every sample errored), so
    an errored run's results still say which agent they belong to."""
    for sample in log.samples or []:
        for score in (sample.scores or {}).values():
            agent = score.value.get("agent") if isinstance(score.value, dict) else None
            if isinstance(agent, str):
                return agent
    task_agent = (log.eval.task_args or {}).get("agent")
    agent_id = task_agent.get("id") if isinstance(task_agent, dict) else None
    return agent_id if isinstance(agent_id, str) else None


class ModelSummary(BaseModel):
    """Pass rate for one (agent, model) run."""

    model_config = ConfigDict(frozen=True)

    agent: str | None
    model: str
    total_samples: int
    accuracy: float
    total_cost_usd: float | None


def summarize(logs: list[EvalLog]) -> list[ModelSummary]:
    """One `ModelSummary` per successfully-completed log; logs that errored are skipped
    (their `log.error` is still visible via the raw results file `write_results` writes)."""
    summaries: list[ModelSummary] = []
    for log in logs:
        if log.status != "success" or log.results is None:
            continue
        accuracy = 0.0
        for score in log.results.scores:
            metric = score.metrics.get("accuracy")
            if metric is not None:
                accuracy = metric.value
                break
        summaries.append(
            ModelSummary(
                agent=_log_agent(log),
                model=log.eval.model,
                total_samples=log.results.total_samples,
                accuracy=accuracy,
                total_cost_usd=_log_total_cost_usd(log),
            )
        )
    return summaries


def run_timestamp() -> str:
    """A fresh run identifier in the same format `write_results` timestamps its own
    filenames with — call once per `pqcbench run` invocation and reuse it (e.g. for
    `inspect_task.pqcbench`'s `patches_dir`) so every artifact from one run groups
    together under a matching name, rather than each picking its own timestamp seconds
    apart."""
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def run_id() -> str:
    """`run_timestamp()` plus a short random suffix, so runs started in the same second on
    different machines get distinct `run-*.json` names and don't overwrite each other when
    copied into one folder. Starts with the timestamp, so it still sorts chronologically."""
    return f"{run_timestamp()}-{uuid.uuid4().hex[:6]}"


_CREDENTIAL_KEY_PARTS = ("secret", "password", "api_key")
REDACTED = "<redacted>"


def _names_credential(key: str) -> bool:
    key = key.lower()
    return key == "token" or key.endswith("_token") or any(p in key for p in _CREDENTIAL_KEY_PARTS)


def _redact_credentials(value: Any) -> Any:
    """`value` with every non-empty string under a key naming a credential (`github_token`,
    ...) replaced by `REDACTED`. Logs written before the scorer stopped taking the GitHub
    token as an argument record it in `results.scores[].params`, and `rescore` rebuilds run
    files from such logs."""
    if isinstance(value, dict):
        return {
            key: (
                REDACTED
                if isinstance(item, str) and item and _names_credential(str(key))
                else _redact_credentials(item)
            )
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_redact_credentials(item) for item in value]
    return value


def results_entry(log: EvalLog) -> dict[str, Any]:
    """One (agent, model) log's entry in a `run-*.json`'s `"models"` list — also used by
    `pqcbench.rescore` to replace a rescored log's entry in place."""
    return {
        "agent": _log_agent(log),
        "model": log.eval.model,
        "status": log.status,
        "error": str(log.error) if log.error else None,
        "total_cost_usd": _log_total_cost_usd(log),
        "results": (
            _redact_credentials(log.results.model_dump(mode="json")) if log.results else None
        ),
        "samples": [_sample_result(sample) for sample in (log.samples or [])],
    }


def write_results(
    logs: list[EvalLog],
    results_dir: Path,
    timestamp: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Write a raw per-model results JSON into `results_dir`, timestamped so repeated runs
    don't clobber each other. Returns its path.
    Pass `timestamp` (from `run_timestamp()`) to line this run's filenames up with other
    artifacts from the same run (e.g. `patches_dir`); omit to generate a fresh one. The raw
    file is `{"metadata": <build_run_metadata output>, "models": [...]}`."""
    results_dir.mkdir(parents=True, exist_ok=True)
    timestamp = timestamp or run_timestamp()
    raw_path = results_dir / f"run-{timestamp}.json"

    raw = {"metadata": metadata, "models": [results_entry(log) for log in logs]}
    raw_path.write_text(json.dumps(raw, indent=2) + "\n")

    return raw_path


class ComponentResult(BaseModel):
    """One component's share of a scored whole-migration run (`authoring.components.
    ComponentStatus`): the failed tests that implicate it, as test IDs."""

    model_config = ConfigDict(frozen=True)

    isolating_failed: list[str] = Field(
        default_factory=list,
        description="Failed tests that fail under this component's hole and no other.",
    )
    isolating_total: int = Field(default=0, description="Its isolating tests, failed or not.")
    shared_failed: list[str] = Field(
        default_factory=list,
        description="Failed tests that fail under this component's hole and other holes too.",
    )


class ComponentDiagnosisResult(BaseModel):
    """Which components a scored whole-migration run fell short on, and on which tests
    (`authoring.components.diagnose_components`), as lists. Built from the sample's
    `component_diagnosis` metadata, so `failing_components`/`shared_failed_groups` are
    derived from `components` the same way for old and new runs."""

    model_config = ConfigDict(frozen=True)

    failing_components: list[str] = Field(
        default_factory=list, description="Components with a failed isolating test, sorted."
    )
    shared_failed_groups: list[list[str]] = Field(
        default_factory=list,
        description="For the failed shared tests: each distinct set of components one of "
        "them implicates together, sorted.",
    )
    components: dict[str, ComponentResult] = {}
    uncovered_failed: list[str] = Field(
        default_factory=list,
        description="Failed fail_to_pass tests that no component's hole fails.",
    )
    regressed_failed: list[str] = Field(
        default_factory=list,
        description="Failed pass_to_pass tests that no component's hole fails.",
    )

    @classmethod
    def from_metadata(cls, data: dict[str, Any] | None) -> ComponentDiagnosisResult | None:
        """Read `Score.metadata["component_diagnosis"]` (as `ComponentDiagnosis.summary()`
        writes it), or `None` when the sample has none."""
        if not data:
            return None
        components = {
            name: ComponentResult.model_validate(status)
            for name, status in (data.get("components") or {}).items()
        }
        owners: dict[str, list[str]] = {}
        for name, status in sorted(components.items()):
            for test_id in status.shared_failed:
                owners.setdefault(test_id, []).append(name)
        return cls(
            failing_components=sorted(n for n, c in components.items() if c.isolating_failed),
            shared_failed_groups=[list(g) for g in sorted({tuple(v) for v in owners.values()})],
            components=components,
            uncovered_failed=list(data.get("uncovered_failed") or []),
            regressed_failed=list(data.get("regressed_failed") or []),
        )

    def failed_test_rows(self) -> list[dict[str, Any]]:
        """One row per (failed test, component it implicates): `kind` is `isolating`,
        `shared`, `uncovered` or `regressed` (the last two with no component), and
        `components` lists every component the test implicates."""
        owners: dict[str, list[str]] = {}
        for name, status in sorted(self.components.items()):
            for test_id in [*status.isolating_failed, *status.shared_failed]:
                owners.setdefault(test_id, []).append(name)
        rows: list[dict[str, Any]] = []
        for name, status in sorted(self.components.items()):
            for kind, tests in (
                ("isolating", status.isolating_failed),
                ("shared", status.shared_failed),
            ):
                rows.extend(
                    {"test_id": t, "kind": kind, "component": name, "components": owners[t]}
                    for t in tests
                )
        for kind, tests in (
            ("uncovered", self.uncovered_failed),
            ("regressed", self.regressed_failed),
        ):
            rows.extend(
                {"test_id": t, "kind": kind, "component": "", "components": []} for t in tests
            )
        return rows


class MergedResult(BaseModel):
    """One sample's result from one `run-*.json` — the row unit `merge_results` flattens
    results directories into (one per machine, per rerun, or per agent), with that run's
    provenance carried alongside so each row is traceable on its own."""

    model_config = ConfigDict(frozen=True)

    instance_id: str
    agent: str | None
    model: str
    score: str | int | float | bool | None
    fail_to_pass: str | None = Field(description="'passed/total' — see scorer.patch_scorer.")
    none_to_pass: str | None = Field(description="'passed/total', a subset of fail_to_pass.")
    pass_to_pass: str | None = Field(description="'passed/total' — regression guard.")
    fail_to_pass_failed: int | None = Field(
        default=None,
        description="fail_to_pass tests reported as failed. The ones short of passing are "
        "failed + absent; None when no tests ran or for runs from before this split.",
    )
    fail_to_pass_absent: int | None = Field(
        default=None,
        description="fail_to_pass tests the run never reported (e.g. their package did not "
        "build): no result at all, as opposed to a failed assertion.",
    )
    pass_to_pass_failed: int | None = Field(default=None, description="As fail_to_pass_failed.")
    pass_to_pass_absent: int | None = Field(default=None, description="As fail_to_pass_absent.")
    stop_reason: str | None
    termination_reason: str | None = Field(
        description="Why the episode ended: 'completed', 'limit_exceeded:<message|token|"
        "cost|time|...>', or 'error: ...' — see report._termination_reason."
    )
    rejection_reason: str | None = Field(
        default=None,
        description="scorer.patch_scorer's failure category for an incorrect submission "
        "(ScoreResult.rejection_reason); None when correct, or for runs recorded before "
        "it was tracked.",
    )
    test_files_added: int | None = Field(
        default=None, description="Test files the submission added (discarded before scoring)."
    )
    test_files_modified: int | None = Field(
        default=None, description="Test files the submission modified (discarded)."
    )
    test_files_deleted: int | None = Field(
        default=None, description="Test files the submission deleted (discarded)."
    )
    test_files_renamed: int | None = Field(
        default=None, description="Test files the submission renamed (discarded)."
    )
    inline_tests_restored: int | None = Field(
        default=None,
        description="Test items inside source files the submission edited or deleted, put "
        "back before the tests ran (embedded_tests); None for runs from before.",
    )
    inline_tests_dropped: int | None = Field(
        default=None,
        description="Test items the submission added inside source files, dropped before "
        "the tests ran; None for runs from before.",
    )
    embedded_test_restores: list[EmbeddedTestRestore] = Field(
        default_factory=list,
        description="Per source file: which test items were restored, dropped or could not "
        "go back (see EmbeddedTestRestore).",
    )
    stripped_test_changes: list[TestFileChange] = Field(
        default_factory=list,
        description="Each test file the submission changed, by kind, whose change was "
        "discarded before scoring (scorer.patch_scorer.strip_test_changes). The counts above "
        "and this list are None/empty for runs from before test changes were stripped.",
    )
    component_diagnosis: ComponentDiagnosisResult | None = Field(
        default=None,
        description="Whole migration with measured component variants: which components "
        "its failed tests implicate and which tests those were (see ComponentDiagnosisResult); "
        "None otherwise.",
    )
    note: str = Field(
        default="",
        description="Plain-language summary of the outcome for reports (see result_note).",
    )
    total_tokens: int | None
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_cost_usd: float | None
    turn_count: int | None = None
    agent_build_runs: int | None = Field(
        default=None, description="Build/compile commands the agent ran before submitting."
    )
    agent_build_failures: int | None = Field(
        default=None, description="Agent build/test commands that hit a compile or build error."
    )
    agent_test_runs: int | None = Field(
        default=None, description="Test commands the agent ran against the repo's visible tests."
    )
    agent_test_runs_failed: int | None = None
    agent_first_passing_test_run: int | None = Field(
        default=None, description="Index (in agent_runs) of the agent's first all-green test run."
    )
    agent_last_tests: str | None = Field(
        default=None, description="'passed/total' of the agent's last counted test run."
    )
    total_time_s: float | None = None
    working_time_s: float | None = None
    source_run: str = Field(description="run-<timestamp> this result came from, for provenance.")
    inspect_ai_version: str | None = Field(
        default=None,
        description="Inspect version that produced source_run (see build_run_metadata); "
        "None for runs recorded before it was tracked.",
    )


# `MergedResult`'s CSV columns: `component_diagnosis` is nested, so a CSV row carries its
# lists as JSON arrays (`json.loads` gives them back) and the per-test detail goes to its own
# long-format file (`component_failure_rows`).
_DIAGNOSIS_CSV_COLUMNS = (
    "failing_components",
    "shared_failed_groups",
    "uncovered_failed",
    "regressed_failed",
)


def merged_csv_fields() -> list[str]:
    """Column names of `merged_csv_row`."""
    fields = [name for name in [*MergedResult.model_fields] if name != "component_diagnosis"]
    index = fields.index("rejection_reason") + 1
    return [*fields[:index], *_DIAGNOSIS_CSV_COLUMNS, *fields[index:]]


def merged_csv_row(result: MergedResult) -> dict[str, Any]:
    """`result` as one flat CSV row: the diagnosis's lists as JSON arrays, empty when the
    result has no diagnosis (not a whole migration with measured variants)."""
    row = result.model_dump(mode="json")
    row["stripped_test_changes"] = json.dumps(row["stripped_test_changes"])
    row["embedded_test_restores"] = json.dumps(row["embedded_test_restores"])
    diagnosis = row.pop("component_diagnosis")
    for column in _DIAGNOSIS_CSV_COLUMNS:
        row[column] = json.dumps(diagnosis[column]) if diagnosis is not None else ""
    return row


COMPONENT_FAILURE_FIELDS = [
    "instance_id",
    "agent",
    "model",
    "source_run",
    "test_id",
    "kind",
    "component",
    "components",
]


def component_failure_rows(results: list[MergedResult]) -> list[dict[str, Any]]:
    """Every failed test of every diagnosed result, one row per (test, component) in
    `COMPONENT_FAILURE_FIELDS` order (`components` as a JSON array), for grouping by
    component without parsing anything."""
    rows: list[dict[str, Any]] = []
    for result in results:
        if result.component_diagnosis is None:
            continue
        for failure in result.component_diagnosis.failed_test_rows():
            rows.append(
                {
                    "instance_id": result.instance_id,
                    "agent": result.agent,
                    "model": result.model,
                    "source_run": result.source_run,
                    **failure,
                    "components": json.dumps(failure["components"]),
                }
            )
    return rows


def _run_files(results_dirs: list[Path]) -> list[Path]:
    """Every `run-*.json` `write_results` has written under any of `results_dirs` — the
    only file `merge_results` needs to read; it never touches `inspect-logs/` or
    `patches/`, since every field it reports is already in `run-*.json`'s `samples`."""
    files: list[Path] = []
    for results_dir in results_dirs:
        files.extend(sorted(results_dir.glob("run-*.json")))
    return files


_REJECTION_NOTES: dict[str, str] = {
    "empty_patch": "rejected: submitted no changes",
    "test_file_modified": "rejected: modified a test file",
    "test_report_modified": "rejected: included a test report",
    "dependency_file_modified": "rejected: modified a dependency manifest",
    "out_of_scope_modified": "rejected: modified files outside the stubbed component",
    "patch_apply_failed": "submitted patch did not apply",
    "test_patch_apply_failed": "hidden tests did not apply on top of the patch",
    "build_failed": "build failed",
    "tests_not_run": "tests did not run (e.g. test sources failed to compile)",
    "tests_timed_out": "test run reached the time limit",
}


def _ratio(value: str | None) -> tuple[int, int] | None:
    """`(passed, total)` from a `'passed/total'` string, or None if absent/malformed."""
    try:
        passed, total = (value or "").split("/")
        return int(passed), int(total)
    except ValueError:
        return None


def result_note(  # pylint: disable=too-many-arguments
    *,
    score: str | int | float | bool | None,
    termination_reason: str | None,
    rejection_reason: str | None,
    fail_to_pass: str | None,
    pass_to_pass: str | None,
    fail_to_pass_absent: int | None = None,
    pass_to_pass_absent: int | None = None,
) -> str:
    """One plain-language line explaining a result, for writing up results directly:
    whether a budget stopped the agent, why the submission was rejected, and which
    test group it fell short on (e.g. "stopped by cost budget limit; build failed" or
    "1 of 29 fail-to-pass tests failing; broke 3 of 597 pass-to-pass tests")."""
    parts: list[str] = []
    termination = termination_reason or ""
    if termination.startswith("limit_exceeded:"):
        parts.append(f"stopped by {termination.split(':', 1)[1].split(' ', 1)[0]} budget limit")
    elif termination.startswith("error"):
        parts.append(f"errored: {termination.split(':', 1)[-1].strip()[:120]}")

    if score == "C":
        return "; ".join(parts) or "passed"
    if rejection_reason in _REJECTION_NOTES:
        parts.append(_REJECTION_NOTES[rejection_reason])
        return "; ".join(parts)

    f2p, p2p = _ratio(fail_to_pass), _ratio(pass_to_pass)
    if f2p and f2p[0] < f2p[1]:
        parts.append(_short_of("fail-to-pass", f2p, fail_to_pass_absent, "failing"))
    if p2p and p2p[0] < p2p[1]:
        parts.append("broke " + _short_of("pass-to-pass", p2p, pass_to_pass_absent, ""))
    return "; ".join(parts) or "failed"


def _short_of(group: str, ratio: tuple[int, int], absent: int | None, suffix: str) -> str:
    """`"3 of 29 fail-to-pass tests failing"`, or with the never-reported ones told apart
    when known: `"3 of 29 fail-to-pass tests failing (1 failed, 2 not reported)"`."""
    passed, total = ratio
    text = f"{total - passed} of {total} {group} tests" + (f" {suffix}" if suffix else "")
    if absent:
        text += f" ({total - passed - absent} failed, {absent} not reported)"
    return text


def merge_results(results_dirs: list[Path]) -> list[MergedResult]:
    """Flatten every `run-*.json` under `results_dirs` into one `MergedResult` per sample.
    Deliberately *not* deduplicated: the same (instance, agent, model) appearing in several
    runs (a repeated trial, a rerun, overlapping machine coverage) yields one row each, told
    apart by `source_run` — dropping any would silently lose data a variance analysis needs.
    A byte-identical `run-*.json` present in two directories is read once. Each file is
    self-contained, so directories from separate machines merge with no shared state.
    Older files (a bare list, no `metadata`) still load."""
    rows: list[MergedResult] = []
    seen_contents: set[str] = set()
    for path in _run_files(results_dirs):
        source_run = path.stem
        content = path.read_text()
        digest = hashlib.sha256(content.encode()).hexdigest()
        if digest in seen_contents:
            continue
        seen_contents.add(digest)
        data = json.loads(content)
        model_entries = data if isinstance(data, list) else data.get("models", [])
        run_metadata = {} if isinstance(data, list) else (data.get("metadata") or {})
        for model_entry in model_entries:
            for sample in model_entry.get("samples", []):
                rows.append(
                    MergedResult(
                        instance_id=sample["instance_id"],
                        agent=model_entry.get("agent"),
                        model=model_entry["model"],
                        score=sample.get("score"),
                        fail_to_pass=sample.get("fail_to_pass"),
                        none_to_pass=sample.get("none_to_pass"),
                        pass_to_pass=sample.get("pass_to_pass"),
                        **{key: sample.get(key) for key in TEST_OUTCOME_COUNT_KEYS},
                        stop_reason=sample.get("stop_reason"),
                        termination_reason=sample.get("termination_reason"),
                        rejection_reason=sample.get("rejection_reason"),
                        stripped_test_changes=sample.get("stripped_test_changes") or [],
                        inline_tests_restored=sample.get("inline_tests_restored"),
                        inline_tests_dropped=sample.get("inline_tests_dropped"),
                        embedded_test_restores=sample.get("embedded_test_restores") or [],
                        **{
                            f"test_files_{kind}": sample.get(f"test_files_{kind}")
                            for kind in TEST_FILE_CHANGE_KINDS
                        },
                        component_diagnosis=ComponentDiagnosisResult.from_metadata(
                            sample.get("component_diagnosis")
                        ),
                        note=result_note(
                            score=sample.get("score"),
                            termination_reason=sample.get("termination_reason"),
                            rejection_reason=sample.get("rejection_reason"),
                            fail_to_pass=sample.get("fail_to_pass"),
                            pass_to_pass=sample.get("pass_to_pass"),
                            fail_to_pass_absent=sample.get("fail_to_pass_absent"),
                            pass_to_pass_absent=sample.get("pass_to_pass_absent"),
                        ),
                        total_tokens=sample.get("total_tokens"),
                        input_tokens=sample.get("input_tokens"),
                        output_tokens=sample.get("output_tokens"),
                        total_cost_usd=sample.get("total_cost_usd"),
                        turn_count=sample.get("turn_count"),
                        **{key: sample.get(key) for key in AGENT_RUN_SUMMARY_KEYS},
                        total_time_s=sample.get("total_time_s"),
                        working_time_s=sample.get("working_time_s"),
                        source_run=source_run,
                        inspect_ai_version=run_metadata.get("inspect_ai_version"),
                    )
                )
    return sorted(
        rows,
        key=lambda row: (row.instance_id, row.agent or "", row.model, row.source_run),
    )


def write_merged_results(
    results_dirs: list[Path], output_dir: Path, timestamp: str | None = None
) -> tuple[Path, Path]:
    """Combine `results_dirs` via `merge_results` and write every row as JSON and CSV (for
    pandas/R). Returns (raw_path, csv_path)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = timestamp or run_timestamp()
    raw_path = output_dir / f"combined-{timestamp}.json"
    csv_path = output_dir / f"combined-{timestamp}.csv"

    merged = merge_results(results_dirs)
    raw_path.write_text(
        json.dumps([result.model_dump(mode="json") for result in merged], indent=2) + "\n"
    )
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=merged_csv_fields())
        writer.writeheader()
        writer.writerows(merged_csv_row(result) for result in merged)

    return raw_path, csv_path
