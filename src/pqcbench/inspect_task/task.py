"""The thin orchestrator wiring `dataset.py` (turning `bench/instances/` into Inspect
`Sample`s) and `scoring.py` (grading a submitted patch) together into the pqc-bench Inspect
`Task`. Everything below is identical regardless of which `eval.agents.AgentConfig` is
selected — only the solver and result attribution differ; see `agents.py`'s module
docstring for how to add a new one without touching this module.

An agent works inside a Docker sandbox that already has the repo checked out at
`base_commit` (see `docker/sandbox.py`) until it submits. Scoring then extracts its changes
via `git diff` *from that same sandbox*, but applies and tests them in a **separate**,
harness-controlled container — the agent's own sandbox is never reused for scoring, so it
can't influence its own grade."""

from __future__ import annotations

import os
from typing import Any
from datetime import datetime, timezone
from pathlib import Path
from tempfile import mkdtemp

from inspect_ai import Epochs
from inspect_ai import Task as InspectTask
from inspect_ai import task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.model import GenerateConfig
from inspect_ai.solver import chain
from inspect_ai.viewer import TaskSamplesColumn, TaskSamplesView, ViewerConfig

from pqcbench.authoring.environments import load_environment
from pqcbench.authoring.gh_cli import gh_auth_token
from pqcbench.authoring.validate import load_all_instances
from pqcbench.config import EvalSettings
from pqcbench.docker.client import DockerClient, RealDockerClient
from pqcbench.eval.progress import track_agent_progress
from pqcbench.docker.sandbox import GITHUB_TOKEN_ENV_VAR, write_agent_sandbox_dockerfile
from pqcbench.eval.agents import AgentConfig, DEFAULT_AGENT
from pqcbench.schema import Environment, Instance

from .dataset import (
    _read_contract_reference,
    _read_dependency_patch,
    _read_dependency_reference,
    _read_provided_patches,
    _read_scope_paths,
    _to_sample,
)
from .scoring import correct_mean, patch_scorer

# `patch_scorer`'s registered scorer name (the function's own name, since its `@scorer(...)`
# never overrides it) — every `TaskSamplesColumn.score(...)` id below is keyed on this.
_SCORER_NAME = "patch_scorer"

# Every key `scoring.patch_scorer` puts in `Score.value`, made visible as a Sample List
# column in Inspect's log viewer (confirmed live: only Score.value entries — never
# Score.metadata — can be referenced as `TaskSamplesColumn.score(...)`, see scoring.py's
# docstring). The three budget *limits* (unlike the usage/pct columns) are the same for
# every sample in a run, not a per-sample signal, so they default to hidden but remain
# available for anyone who does want them as a column.
_VISIBLE_SCORE_COLUMNS = [
    "correct",
    "fail_to_pass",
    "none_to_pass",
    "pass_to_pass",
    "rejection_reason",
    "stop_reason",
    "total_tokens",
    "total_cost_usd",
    "tokens_pct_of_budget",
    "cost_pct_of_budget",
    "agent",
]
_HIDDEN_SCORE_COLUMNS = ["max_agent_messages", "max_per_instance_tokens", "max_agent_cost_usd"]

_SAMPLES_VIEW = TaskSamplesView(
    name="pqcbench",
    columns=[
        TaskSamplesColumn(id="sampleId"),
        TaskSamplesColumn(id="input"),
        *(TaskSamplesColumn.score(_SCORER_NAME, key) for key in _VISIBLE_SCORE_COLUMNS),
        *(
            TaskSamplesColumn.score(_SCORER_NAME, key, visible=False)
            for key in _HIDDEN_SCORE_COLUMNS
        ),
        TaskSamplesColumn(id="error"),
        TaskSamplesColumn(id="limit"),
    ],
)


def _task_name(instances: list[Instance], paths: list[str] | None, agent_id: str) -> str:
    """Distinguish this run in the Inspect viewer's log list, where every log otherwise
    shows the same registered task name ("pqcbench") no matter which agent or instance(s)
    it covered — the model column alone can't tell apart either a multi-machine, one-
    instance-per-machine split (item 3/7 in todo.md) or a multi-agent comparison run (both
    `react` and some future agent scored against the same model+instances would otherwise
    be indistinguishable in the run list). Always prefixed with `agent_id`, since that's a
    real axis of comparison now, not just an edge case; instance scoping is appended only
    when `--path` actually restricts the run. Sample-level detail is unaffected either way
    — each `Sample.id` is already the instance id (see `dataset._to_sample`), so drilling
    into one run always shows per-instance results regardless of what the run itself is
    named."""
    name = f"pqcbench-{agent_id}"
    if not paths:
        return name
    if len(instances) == 1:
        return f"{name}-{instances[0].id}"
    if len(instances) <= 4:
        return name + "-" + "-".join(sorted(instance.id for instance in instances))
    return f"{name}-{len(instances)}-instances"


@task
def pqcbench(  # pylint: disable=too-many-locals,too-many-arguments,too-many-positional-arguments
    paths: list[str] | None = None,
    bench_root: Path | None = None,
    docker_client: DockerClient | None = None,
    patches_dir: Path | None = None,
    agent: AgentConfig | None = None,
    campaign: str | None = None,
    pinned_settings: dict[str, Any] | None = None,
) -> InspectTask:
    """The pqc-bench classical->PQC migration benchmark as an Inspect Task.

    `paths` restricts the run to one or more instance ids; omit for every fully-valid
    whole-migration instance under `bench_root/instances/` (see `authoring.validate.
    load_all_instances` — a draft instance someone's still authoring is silently excluded,
    not an error). A component variant runs only when its id is named in `paths`.

    `docker_client` defaults to `RealDockerClient`; overridable for tests. `patches_dir` is
    where each sample's submitted diff gets saved (`scoring._write_agent_patch`); defaults
    to a fresh timestamped directory under `EvalSettings.results_dir` so an ad-hoc call (a
    test, a one-off script) doesn't need to know about `cli run`'s run-level timestamp —
    pass it explicitly to group every model's patches from one `pqcbench run` invocation
    together (see `cli`, which does exactly that). `agent` selects which
    `eval.agents.AgentConfig` scaffolding runs (defaults to `eval.agents.DEFAULT_AGENT`) —
    call this once per agent (see `cli`, which builds one `Task` per `--agent`) to compare
    agents: everything below (dataset, sandboxing, scoring) is identical regardless of
    which agent is selected, only the solver and result attribution differ. `campaign` is
    the `pqcbench campaign` this run belongs to, if any; it's recorded in the log's metadata
    so `pqcbench rescore` can find the campaign's patches and run files.

    `pinned_settings` (`campaign.PINNED_SETTINGS` values) override `.env`'s: the per-sample
    limits and the agent's settings are built here, so a campaign's pinned values must reach
    this point, not only the caller (a campaign pinning a $5 cap once ran under `.env`'s $2).
    Recorded in the log's task arguments.
    """
    settings = EvalSettings()
    if pinned_settings:
        settings = settings.model_copy(update=pinned_settings)
    agent = agent or DEFAULT_AGENT
    root = bench_root or settings.bench_root
    client: DockerClient = docker_client or RealDockerClient()
    patches_dir = patches_dir or (
        settings.results_dir / "patches" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    )

    # Component variants are only ever run when named: a default run (no `paths`) is the
    # whole-migration track, and an `--all-instances` campaign must not pick them up.
    instances = load_all_instances(root, include_variants=bool(paths))
    if paths:
        wanted = set(paths)
        instances = [instance for instance in instances if instance.id in wanted]
    if not instances:
        raise ValueError(f"no valid instances under {root}/instances (or --path matched none)")

    # Fetched once and reused for both the agent's sandbox and scoring. patch_scorer reads it
    # back from the environment rather than taking it as an argument, since Inspect records
    # scorer arguments in the log. The same credential authenticates every clone this run does.
    github_token = gh_auth_token()

    # Compose's `secrets: {environment: ...}` source reads this from the environment of
    # the `docker compose` subprocess Inspect launches, which inherits ours — set once
    # (possibly to "") so a private mirror repo (mirror.py's `--private` default) still
    # clones inside the agent's sandbox. See docker/sandbox.py's render_agent_compose.
    os.environ[GITHUB_TOKEN_ENV_VAR] = github_token or ""

    environments_by_instance_id: dict[str, Environment] = {}
    sandbox_root = Path(mkdtemp(prefix="pqcbench-sandboxes-"))
    samples: list[Sample] = []
    for instance in instances:
        env = load_environment(root / "instances" / instance.id)
        environments_by_instance_id[instance.id] = env
        sandbox_config_path = write_agent_sandbox_dockerfile(
            instance,
            env,
            client,
            sandbox_root / instance.id,
            _read_dependency_patch(root, instance),
            _read_provided_patches(root, instance),
        )
        contract_reference = _read_contract_reference(root, instance)
        samples.append(
            _to_sample(
                instance,
                env,
                sandbox_config_path,
                contract_reference,
                _read_dependency_reference(root, instance),
                scope_paths=_read_scope_paths(root, instance),
            )
        )

    instances_by_id = {instance.id: instance for instance in instances}
    dataset = MemoryDataset(samples=samples)
    task_name = _task_name(instances, paths, agent.id)

    return InspectTask(
        dataset=dataset,
        name=task_name,
        display_name=task_name,
        # track_agent_progress first, for every agent alike: it marks the sample so
        # eval.progress logs each agent model call (turn, tokens/cost vs. budget).
        solver=chain(track_agent_progress(), agent.build_solver(settings)),
        # message_limit/token_limit/cost_limit are Task-level sample scopes (applied the
        # same way regardless of which agent's solver is running), not passed to the
        # solver itself — agent.build_solver's own eval/agents.py docstring covers why.
        # cost_limit requires every selected model to have registered cost data (Inspect
        # preflight-checks this before any sample runs) — cli's run command populates
        # it via pqcbench.model_config.resolve_model_config before calling inspect_eval.
        # Task-level, not per-model (ModelConfig/models.yaml): tool output is truncated
        # inside Inspect's execute_tools() against the *active* generate config, which is
        # the Task's config merged with inspect_eval's kwargs (inspect_ai/_eval/task/run.py
        # init_task_context) — a model's own GenerateConfig.max_tool_output is only
        # consulted by Inspect's built-in generate_loop, which react()/basic_agent don't
        # use. Confirmed live: set only on the model, bash results still came back at
        # Inspect's 16 KiB default.
        config=GenerateConfig(max_tool_output=settings.max_tool_output_bytes),
        # See scoring.correct_mean: keeps the default mean reducer from warning about
        # every non-numeric Score.value key.
        epochs=Epochs(1, correct_mean()),
        message_limit=settings.max_agent_messages,
        token_limit=settings.max_per_instance_tokens,
        cost_limit=settings.max_agent_cost_usd,
        # Surfaced in Inspect's log viewer Info panel for the whole run — the per-sample
        # equivalents (usage vs. these same limits) live in each Score.value instead, as
        # columns (see _SAMPLES_VIEW above), since Task-level metadata doesn't vary per
        # sample. `None` means that budget axis was left unlimited for this run.
        metadata={
            "max_agent_messages": settings.max_agent_messages,
            "max_per_instance_tokens": settings.max_per_instance_tokens,
            "max_agent_cost_usd": settings.max_agent_cost_usd,
            "max_run_tokens": settings.max_run_tokens,
            "max_run_cost_usd": settings.max_run_cost_usd,
            "campaign": campaign,
        },
        # Promotes Score.value's dict keys (see scoring.py's docstring for why the score
        # is a dict at all) to visible Sample List columns by default — without this, the
        # data is still on disk/in the log but only visible per-sample in the detail view,
        # never as a sortable/scannable column across every sample in the run.
        viewer=ViewerConfig(task_samples_view=_SAMPLES_VIEW),
        scorer=patch_scorer(
            instances_by_id,
            environments_by_instance_id,
            root,
            client,
            settings.max_docker_concurrency,
            patches_dir,
            agent.id,
            max_agent_messages=settings.max_agent_messages,
            max_per_instance_tokens=settings.max_per_instance_tokens,
            max_agent_cost_usd=settings.max_agent_cost_usd,
        ),
    )
