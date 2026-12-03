"""Agents this harness can run against the benchmark, alongside `models.py`'s roster of
models — "agent" and "model" are orthogonal axes (which scaffolding vs. which LLM), each
selectable independently on `pqcbench run`.

`pqcbench run` runs the agent named `--agent <id>` (repeatable) if given, else just
`DEFAULT_AGENT` — unlike `--model` (omit = every registered model), omitting `--agent`
does **not** run every registered agent: adding a second entry to `EVAL_AGENTS` must never
silently double the cost/runtime of an existing `pqcbench run` invocation that never asked
for a multi-agent comparison in the first place.

Add an agent by writing a new `build_solver` factory and registering an `AgentConfig` for
it in `EVAL_AGENTS` — nothing about an existing agent's entry needs to change, and nothing
downstream (dataset construction, sandboxing, scoring, reporting) needs to change either;
`inspect_task.pqcbench` treats `agent` as just another parameter alongside `model`.

Inspect's own solver registry name isn't a reliable stand-in for this identity: two
different `AgentConfig`s could both be built from `inspect_ai.agent.react()` with different
tools/prompts and Inspect would register both as the same underlying name (confirmed via
`inspect_ai._util.registry.registry_info` — `as_solver(react(...))` reports
`"inspect_ai/react"` regardless of how it's configured). So `agent.id` is threaded through
explicitly wherever results need to be attributed to a specific agent (patch filenames,
`Score.metadata`, the Inspect task's own display name) rather than inferred from Inspect's
internal bookkeeping.

**Task info vs. tool-usage instructions — two different things, owned by two different
places.** `inspect_task._system_prompt` supplies task/environment facts (repo path,
network status, build commands, budget) — identical for every agent, since a fair
comparison requires holding the task description constant and only varying the agent.
*How to use this agent's own tools* is a separate concern that belongs with the agent, not
the task — the same split Inspect's own built-in `agent.deepagent()` makes (its docstring:
"an opinionated system prompt" the agent supplies itself, with a caller-provided
`instructions` param only for task-specific additions). `react()`'s own `prompt=` argument
is exactly this hook: passing `AgentPrompt(instructions=<tool guidance>)` inserts that as
a system message *ahead of* the task-level one already in the Sample (`react()`'s own
`_prompt_to_system_message` does `state.messages.insert(0, ...)`), so the model sees
"how I work" before "what the job is." `react`/`basic-agent` don't set this (`bash` needs
no explanation — every model's training data is saturated with it); `swe-agent-aci` does
(`aci_tools.ACI_USAGE_INSTRUCTIONS` — the windowed open/edit-by-line-range interface is
far less standard, so leaving it unexplained would bias the comparison against it, not
keep it neutral).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from inspect_ai.agent import AgentPrompt, AgentSubmit, as_solver, react
from inspect_ai.model import CompactionSummary
from inspect_ai.solver import Solver, basic_agent

from pqcbench.config import EvalSettings
from pqcbench.eval.aci_tools import ACI_USAGE_INSTRUCTIONS, aci_tools
from pqcbench.eval.agent_runs import observed_bash
from pqcbench.eval.agent_ids import BASIC_AGENT_ID, REACT_ID, SWE_AGENT_ACI_ID

_SUBMIT_DESCRIPTION = (
    "Call this once you believe the classical-to-post-quantum migration is complete, "
    "with a short summary of what you changed."
)


@dataclass(frozen=True)
class AgentConfig:
    """One agent this harness can run: a stable `id` (used for `--agent` selection and for
    attributing results to this agent) plus a factory building the actual Inspect
    `Solver`."""

    id: str
    description: str
    build_solver: Callable[[EvalSettings], Solver]

    def _repr_params_(self) -> dict[str, str]:
        """Inspect's own extension point (`inspect_ai._util.registry.extract_named_params`
        — "callables are not serializable so use their names") for a task parameter that
        isn't itself JSON-serializable: without this, `pqcbench()`'s `agent: AgentConfig`
        parameter — passed straight through by `cli.py run` — showed up in `inspect view`'s
        config panel as the bare literal string `"AgentConfig"` (Inspect's own fallback for
        an unrecognized type it can't serialize, confirmed live), not which agent was
        actually run. `build_solver` (a live function reference) is dropped; `id`/
        `description` are what's actually useful to see in a run's config."""
        return {"id": self.id, "description": self.description}


def _build_react_solver(settings: EvalSettings) -> Solver:
    """ReAct tool-loop (`inspect_ai.agent.react`) restricted to a single `bash` tool —
    deliberately not also Inspect's built-in `text_editor` (see `inspect_task.py`'s module
    docstring for why: its JSON schema breaks OpenAI's strict function-calling mode).

    `prompt=None` means `react()` injects no system message of its own — confirmed via
    `inspect_ai.agent._react._prompt_to_system_message`, which returns `None` (so nothing
    gets inserted into `state.messages`) when `prompt` itself is `None`. The harness's own
    tailored system prompt is already in each `Sample`'s input
    (`inspect_task._to_sample`/`_system_prompt`); a second, generic one appended on top
    would be pure duplication — this bit the harness for real under the old `basic_agent`
    solver before it was fixed (todo.md item 10), and `react()` needs the same care.

    `observed_bash` is Inspect's own `bash` tool exactly as the model sees it, plus
    recording of the agent's build/test attempts (`agent_runs.py`).
    `observed_bash(timeout=settings.bash_timeout_seconds, background=True)` — the timeout is real
    Inspect-level enforcement (`SandboxEnvironment.exec(timeout=...)`), not a shell-level
    `timeout <n> <cmd>` wrapper; `background=True` only changes the tool's model-facing
    description (see `inspect_ai.tool._tools._execute`), nudging the model to background
    anything that might run long (`nohup ... &`) rather than just getting killed silently.

    `compaction` is off unless `settings.enable_compaction` (`PQCBENCH_ENABLE_COMPACTION`)
    is set — see `_REACT_COMPACTION` for the strategy it enables. `truncation="auto"`
    (Inspect's `trim_messages()`) is always on, as the fallback if a request overflows
    the model's context window."""
    return as_solver(
        react(
            prompt=None,
            tools=[observed_bash(timeout=settings.bash_timeout_seconds, background=True)],
            submit=AgentSubmit(description=_SUBMIT_DESCRIPTION),
            compaction=_REACT_COMPACTION if settings.enable_compaction else None,
            truncation="auto",
        )
    )


# Opt-in (EvalSettings.enable_compaction, off by default). When the conversation nears
# the model's context window (Inspect's default threshold:
# 0.9 of it), the model summarizes its own progress and the history sent to it is
# replaced with system prompt + task input + that summary (Inspect's CompactionSummary).
# Only the *input* is compacted — the full transcript, and every message/token/cost limit
# counted against it, is unaffected. This is an overflow guard, not a cost lever: an
# earlier absolute threshold (64K tokens) compacted so often mid-task that it hurt more
# than it saved, and before that CompactionEdit (clear old tool results only) failed
# outright ("Compaction insufficient") because its post-compaction floor kept growing.
# cli run registers OpenRouter's context_length for models Inspect doesn't know, so the
# 0.9 fraction resolves against each model's real window rather than a 128K fallback.
_COMPACTION_INSTRUCTIONS = (
    "Preserve exact file paths, class/method names, what has already been edited (and "
    "how), the latest build/test errors verbatim, and the remaining steps."
)
_REACT_COMPACTION = CompactionSummary(instructions=_COMPACTION_INSTRUCTIONS)


def _build_basic_agent_solver(settings: EvalSettings) -> Solver:
    """`inspect_ai.solver.basic_agent` — this harness's original agent, kept as a
    registered baseline (not the default — see `DEFAULT_AGENT`) specifically so it can be
    run side by side with `react` for comparison. Same `bash`-only toolset and submit
    wording as `react`, so a difference in results reflects the two loops' own behavior
    (message formatting, continue-prompting, retry handling), not a different task setup.

    `init=[]` skips `basic_agent`'s own default system message for the same reason
    `react`'s `prompt=None` does (see `_build_react_solver`'s docstring) — both read from
    the same tailored prompt already in each `Sample`'s input.

    `token_limit` is passed explicitly (`_effective_token_limit`, below) to work around a
    `basic_agent`-specific quirk verified directly against Inspect's own source (see
    CLAUDE.md's "verify third-party claims" convention), not assumed from its docstring:
    `inspect_ai.solver._basic_agent.basic_agent_loop` silently defaults
    `state.message_limit` to 50 the *first time its own loop body runs*, whenever both its
    own `message_limit` constructor param and its own `token_limit` constructor param are
    left unset — checking only those two, never the Task's `cost_limit`
    (`inspect_task.pqcbench` sets exactly that from `settings.max_agent_cost_usd`). A run
    configured with only `PQCBENCH_MAX_AGENT_COST_USD` set — a deliberate, valid single-
    backstop configuration per `EvalSettings.max_agent_cost_usd`'s own docstring, and the
    exact case `cli.py run`'s "at least one budget axis" check accepts — was silently
    capped at 50 messages anyway, contradicting that budget's own doc comment ("Inspect
    treats unset the same as no limit natively"), which is true of the Task-level scopes
    themselves but not of this one solver's internal fallback. `message_limit` is still
    left to the Task-level scope (`state.message_limit`, which `basic_agent` reads via its
    own `message_limit or state.message_limit` fallback) since that part of the docstring's
    claim holds; only the `token_limit` half needed a workaround.

    See `_build_react_solver`'s docstring for what `bash(timeout=..., background=True)`
    actually does here — real Inspect-level enforcement, plus a model-facing nudge to
    background long-running commands rather than getting killed silently."""
    return basic_agent(
        init=[],
        tools=[observed_bash(timeout=settings.bash_timeout_seconds, background=True)],
        token_limit=_effective_token_limit(settings),
        submit_description=_SUBMIT_DESCRIPTION,
    )


# Stands in for "no limit from the token axis" only to defeat basic_agent's own silent-50
# fallback (see _build_basic_agent_solver's docstring) when message/token are both
# genuinely unconfigured — no real model/budget combination gets remotely close to this
# many tokens before a configured cost_limit (the actual intended backstop in that case)
# or message_limit cuts the episode off first.
_UNBOUNDED_TOKEN_LIMIT = 10**12


def _effective_token_limit(settings: EvalSettings) -> int | None:
    if (
        settings.max_agent_messages is None
        and settings.max_per_instance_tokens is None
        and settings.max_agent_cost_usd is not None
    ):
        return _UNBOUNDED_TOKEN_LIMIT
    return settings.max_per_instance_tokens


def _build_swe_agent_aci_solver(settings: EvalSettings) -> Solver:
    """SWE-Agent-style Agent-Computer Interface: the windowed open/goto/scroll/edit/
    search/find/create tools plus a generic `run` command (`aci_tools.aci_tools()`), in
    place of a single raw `bash` tool — see `aci_tools.py`'s module docstring for what's
    adapted vs. reimplemented from upstream SWE-Agent, and why (its own `SWEEnv` owns its
    Docker container lifecycle, conflicting with this harness owning sandboxing). Same
    `react()` loop and submit wording as `_build_react_solver`, so a difference in results
    reflects the tool surface itself, not a different task setup — but unlike that
    function, this one *does* set `prompt`: `assistant_prompt`/`submit_prompt`/
    `handoff_prompt` stay `None` (no Inspect-generated boilerplate, same reasoning as
    `_build_react_solver`), but `instructions` carries `ACI_USAGE_INSTRUCTIONS` — this
    agent's own explanation of its own tools, owned here rather than in the harness's
    shared, agent-agnostic task prompt (`inspect_task._system_prompt`). See this module's
    docstring for why: the ACI interface is far less standard than `bash`, so leaving it
    unexplained would bias a comparison against this agent, not keep one neutral."""
    del settings
    return as_solver(
        react(
            prompt=AgentPrompt(
                instructions=ACI_USAGE_INSTRUCTIONS,
                handoff_prompt=None,
                assistant_prompt=None,
                submit_prompt=None,
            ),
            tools=aci_tools(),
            submit=AgentSubmit(description=_SUBMIT_DESCRIPTION),
        )
    )


REACT = AgentConfig(
    id=REACT_ID,
    description="ReAct tool-loop (Inspect's agent.react()) with a single bash tool, and "
    "DEFAULT_AGENT (see below) — the newer of the two Inspect-native ReAct loops here: "
    "built on Inspect's Agent protocol, so it delegates message/token/cost limits "
    "entirely to the Task-level scopes rather than tracking any of its own, and supports "
    "compaction/truncation/retry_refusals/approval/handoff, none of which `basic-agent` "
    "has.",
    build_solver=_build_react_solver,
)

BASIC_AGENT = AgentConfig(
    id=BASIC_AGENT_ID,
    description="Inspect's original basic_agent ReAct loop with a single bash tool — kept "
    "as a baseline to compare against `react` (not the default — see `DEFAULT_AGENT`). "
    "Predates Inspect's Agent protocol: it tracks its own message_limit inside its own "
    "loop rather than delegating that fully to the Task-level scopes the way `react` "
    "does — see `_build_basic_agent_solver`'s docstring for the one real consequence of "
    "that (a silent 50-message fallback it has to be worked around for).",
    build_solver=_build_basic_agent_solver,
)

SWE_AGENT_ACI = AgentConfig(
    id=SWE_AGENT_ACI_ID,
    description="SWE-Agent-style Agent-Computer Interface: windowed open/goto/scroll/edit/"
    "search/find/create tools plus a generic run command, in place of raw bash.",
    build_solver=_build_swe_agent_aci_solver,
)

EVAL_AGENTS: tuple[AgentConfig, ...] = (REACT, BASIC_AGENT, SWE_AGENT_ACI)

DEFAULT_AGENT = REACT
"""Used when `--agent` is omitted — see the module docstring for why this is deliberately
not "every registered agent" the way `--model`'s omitted-default is."""


def resolve_agents(names: list[str] | None) -> list[AgentConfig]:
    """Validate `--agent` values against `EVAL_AGENTS` ids; `[DEFAULT_AGENT]` if `names` is
    empty/`None` (contrast `models.resolve_models`, which defaults to every registered
    model). Raises `ValueError` naming any id that isn't listed."""
    by_id = {agent.id: agent for agent in EVAL_AGENTS}
    if not names:
        return [DEFAULT_AGENT]

    unknown = [name for name in names if name not in by_id]
    if unknown:
        raise ValueError(f"unknown agent(s): {', '.join(unknown)}. Allowed: {', '.join(by_id)}")

    return [by_id[name] for name in names]
