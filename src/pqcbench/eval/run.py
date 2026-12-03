"""Running agents x models over instances: the steps `pqcbench run` and `pqcbench campaign
run` share, from the pre-flight checks to the `inspect_eval` call itself."""

from __future__ import annotations

from pathlib import Path

from inspect_ai import eval as inspect_eval
from inspect_ai.log import EvalLog

from pqcbench.campaign import PINNED_SETTINGS
from pqcbench.config import EvalSettings
from pqcbench.eval.agents import AgentConfig
from pqcbench.inspect_task import pqcbench as pqcbench_task
from pqcbench.model_config import (
    ModelCapabilities,
    missing_pricing,
    register_with_inspect,
    resolve_model_config,
)
from pqcbench.models import ModelConfig


def check_budget_configured(settings: EvalSettings) -> None:
    """All three budget axes (message/token/cost) default to unlimited for consistency, but
    a run with every one of them disabled has no backstop at all against a genuinely
    runaway episode. Raises `ValueError` unless at least one is set."""
    if (
        settings.max_agent_messages is None
        and settings.max_per_instance_tokens is None
        and settings.max_agent_cost_usd is None
    ):
        raise ValueError(
            "No budget is configured: max_agent_messages, max_per_instance_tokens and "
            "max_agent_cost_usd are all unset (PQCBENCH_MAX_AGENT_MESSAGES, "
            "PQCBENCH_MAX_PER_INSTANCE_TOKENS, PQCBENCH_MAX_AGENT_COST_USD). Set at least one "
            "so a stuck or looping episode has something to stop it."
        )


def prepare_models(
    models: list[ModelConfig], settings: EvalSettings, refresh_pricing: bool
) -> dict[str, ModelCapabilities]:
    """Resolve each model's capabilities and pricing and register them with Inspect.

    Resolved unconditionally, not just when a cost budget is set: `to_inspect_model` needs
    each model's `supports_temperature` regardless, and `model_config.py`'s one fetch covers
    both that and pricing together (see that module's docstring for why they're unified).
    `refresh_pricing` forces a re-fetch of everything, not just pricing fields.

    `cost_limit` (Task-level per-instance, and the whole-run one) requires every model in
    the run to have registered cost data before Inspect will even start. Raises
    `ValueError` with an actionable message when a model has none, rather than Inspect's
    own less specific PrerequisiteError deep inside task resolution."""
    model_ids = [m.id for m in models]
    capabilities = resolve_model_config(model_ids, force_refresh=refresh_pricing)
    cost_budget_set = (
        settings.max_agent_cost_usd is not None or settings.max_run_cost_usd is not None
    )
    if cost_budget_set:
        missing = missing_pricing(model_ids, capabilities)
        if missing:
            raise ValueError(
                "A per-instance or whole-run cost budget is set, but no pricing was found "
                f"(OpenRouter listing or override) for: {', '.join(missing)}. Add them to "
                "model_config.override.yaml, or unset both cost budgets to run without one."
            )
    register_with_inspect(model_ids, capabilities, include_cost=cost_budget_set)
    return capabilities


def run_batch(  # pylint: disable=too-many-arguments
    agents: list[AgentConfig],
    models: list[ModelConfig],
    *,
    settings: EvalSettings,
    capabilities: dict[str, ModelCapabilities],
    bench_root: Path,
    patches_dir: Path,
    log_dir: Path,
    paths: list[str] | None = None,
    limit: int | None = None,
    campaign: str | None = None,
) -> list[EvalLog]:
    """One `inspect_eval` call over every (agent, model) pair on `paths` (every valid
    instance when `None`). Whole-run budgets are the caller's to open around this, so they
    can span several calls."""
    # One Task per agent (each with its own solver/name — see inspect_task.pqcbench),
    # all sharing the same dataset/scoring; Inspect runs the full (task x model) grid,
    # i.e. every (agent, model) pair, in this one eval() call.
    tasks = [
        pqcbench_task(
            paths=paths,
            bench_root=bench_root,
            patches_dir=patches_dir,
            agent=cfg,
            campaign=campaign,
            # The caller's settings, not `.env`'s, set the per-sample limits.
            pinned_settings={name: getattr(settings, name) for name in PINNED_SETTINGS},
        )
        for cfg in agents
    ]
    return inspect_eval(
        tasks,
        model=[m.to_inspect_model(settings, capabilities.get(m.id)) for m in models],
        max_connections=settings.max_concurrent_completions,
        max_samples=limit,
        log_dir=str(log_dir),
        # Inspect's own compact zip format. Convert any log to plain JSON when needed
        # with `inspect log convert --to json --output-dir <dir> <log>`.
        log_format="eval",
        # `pqcbench view` runs as its own process, so it only ever sees what's on
        # disk — it has no control-channel link back into this run. Inspect's
        # default log_buffer batches 10 completed samples (for local runs) before
        # writing, with a 60s stale-flush fallback in between; a pqcbench run is
        # usually far fewer than 10 samples (each one a slow Docker build+test
        # cycle), so without this the viewer would show nothing until the whole
        # run finished. Flushing after every sample keeps it live.
        log_buffer=1,
        # Inspect's default fails the whole eval (one model's every sample, cancelled
        # mid-run) on the first sample error. An errored sample isn't a result: it gets
        # no score, `campaign run` refills it and `rescore` can score a saved patch. So
        # one provider refusal or harness step failure must not take every other sample
        # of that model down with it (first campaign round of nist-parents-2026-11).
        fail_on_error=False,
    )
