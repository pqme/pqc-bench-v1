"""Progress logging during the agent phase: one info line per model call, tagged
`[instance-id]`, with the turn number and the sample's tokens/cost so far against its
budgets. pqcbench's own log lines otherwise only start at scoring, so a long agent run
showed nothing but Inspect's per-request HTTP lines (`INSPECT_LOG_LEVEL=info`).

Works the same for every agent (`eval.agents`): `track_agent_progress()` runs before the
agent's solver (`inspect_task.task`) and marks the sample in a context variable, and an
Inspect hook on `on_model_usage` logs each call. Inspect awaits that hook inside the model
call, within the sample's own context, so the hook sees the marker; it does nothing for a
model call outside a pqcbench sample. Usage comes from Inspect's public `sample_limits()`.
A hook that raises is logged and ignored by Inspect, so this can't fail a sample.
"""

from __future__ import annotations

import logging
from contextvars import ContextVar
from dataclasses import dataclass

from inspect_ai.hooks import Hooks, ModelUsageData, hooks
from inspect_ai.solver import Generate, Solver, TaskState, solver
from inspect_ai.util import sample_limits

logger = logging.getLogger(__name__)


@dataclass
class _SampleProgress:
    instance_id: str
    turns: int = 0


_CURRENT: ContextVar[_SampleProgress | None] = ContextVar("pqcbench_agent_progress", default=None)


def _usage_against(usage: tuple[float, float | None], fmt: str, prefix: str = "") -> str:
    """`(used, limit)` as `used` formatted with `fmt`, plus its share of `limit` when there
    is one."""
    used, limit = usage
    text = f"{prefix}{format(used, fmt)}"
    if limit:
        text += f" ({used / limit:.0%} of {prefix}{format(limit, fmt)})"
    return text


def format_progress(
    instance_id: str,
    turn: int,
    tokens: tuple[float, float | None],
    cost_usd: tuple[float, float | None],
) -> str:
    """The log line for one agent model call; `tokens`/`cost_usd` are `(used, limit)`."""
    return (
        f"[{instance_id}] agent turn {turn}: "
        f"{_usage_against(tokens, ',.0f')} tokens, "
        f"{_usage_against(cost_usd, '.4f', prefix='$')}"
    )


@solver
def track_agent_progress() -> Solver:
    """Mark the current sample for `AgentProgressHooks`; changes nothing else."""

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        del generate  # unused: this solver only marks the sample
        _CURRENT.set(_SampleProgress(instance_id=str(state.sample_id)))
        return state

    return solve


@hooks(name="pqcbench_agent_progress", description="Logs each agent model call's usage.")
class AgentProgressHooks(Hooks):
    """Logs one line per model call made inside a sample marked by `track_agent_progress`."""

    async def on_model_usage(self, data: ModelUsageData) -> None:
        del data  # the sample's running totals come from sample_limits() instead
        progress = _CURRENT.get()
        if progress is None:
            return
        progress.turns += 1
        limits = sample_limits()
        logger.info(
            format_progress(
                progress.instance_id,
                progress.turns,
                (limits.token.usage, limits.token.limit),
                (limits.cost.usage, limits.cost.limit),
            )
        )
