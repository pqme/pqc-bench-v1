"""Runtime configuration for pqcbench, loaded from environment variables and `.env`."""

from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BENCH_ROOT = PROJECT_ROOT / "bench"
CAMPAIGNS_DIR = PROJECT_ROOT / "campaigns"


class AuthoringSettings(BaseSettings):
    """Tunables for instance authoring (`pqcbench mirror`)."""

    model_config = SettingsConfigDict(env_prefix="PQCBENCH_", env_file=".env", extra="ignore")

    github_org: str = Field(
        default="pqme",
        description="Your GitHub org/user that `pqcbench mirror` pushes mirrored repos to, "
        "and (see use_registry_cache) that ghcr.io images get pushed to/pulled from.",
    )
    use_registry_cache: bool = Field(
        default=False,
        description="Whether docker/image.py::ensure_env_image and docker/runner.py::"
        "ensure_base_checkout_image should try pulling a prebuilt image from "
        "ghcr.io/<github_org>/... before building locally, instead of always building "
        "locally (the only behavior before this setting existed). Off by default while the "
        "dataset is still actively being authored: a stale or half-pushed registry copy "
        "could otherwise silently stand in for a local environment.yaml/repo change that "
        "hasn't been re-pushed yet, and every ensure_*/prepare_instance call site (run, "
        "discover-tests, check-contract, scoring, the agent's own sandbox) shares this one "
        "flag rather than needing to be told individually. Flip to true once the dataset "
        "stops changing day to day, so a plain `pqcbench run` benefits from `pqcbench "
        "push-images`-published images automatically, without every caller needing "
        "`pqcbench pull-images` run by hand first. See `docker/registry.py::"
        "resolve_default_namespace`.",
    )
    registry_package: str = Field(
        default="pqc-bench-v1",
        description="The one ghcr.io package under ghcr.io/<github_org>/ that holds every "
        "environment and base-checkout image, each as its own tag (env-<env id>-<hash>, "
        "checkout-<instance id>-<hash>). One package means one visibility setting and one "
        "repository link instead of one per image.",
    )


class EvalSettings(BaseSettings):
    """Tunables for a `pqcbench run` evaluation."""

    model_config = SettingsConfigDict(env_prefix="PQCBENCH_", env_file=".env", extra="ignore")

    bench_root: Path = Field(
        default=DEFAULT_BENCH_ROOT, description="Path to the bench/ directory to evaluate."
    )
    results_dir: Path = Field(
        default=PROJECT_ROOT / "results",
        description="Where run summaries, raw results, Inspect logs, and saved agent "
        "patches get written.",
    )
    max_concurrent_completions: int = Field(
        default=4, gt=0, description="Max simultaneous in-flight model completion requests."
    )
    max_docker_concurrency: int = Field(
        default=2, gt=0, description="Max simultaneous container builds/scoring runs."
    )
    request_timeout_seconds: float = Field(
        default=180.0, gt=0, description="Per-request timeout for a model completion call."
    )
    docker_timeout_seconds: float = Field(default=1800.0, gt=0)
    bash_timeout_seconds: int = Field(
        default=300,
        gt=0,
        description="Per-call timeout for the agent's bash tool (react/basic-agent), "
        "enforced by Inspect's own sandbox exec (SandboxEnvironment.exec(timeout=...)), "
        "not a shell-level `timeout <n> <cmd>` wrapper. Passed with background=True so the "
        "tool's model-facing description also tells the model to background anything that "
        "might run longer (nohup ... &) rather than just silently getting killed.",
    )
    max_output_tokens_per_turn: int = Field(
        default=8_192,
        gt=0,
        description="PER-TURN cap: default max output tokens for a single model completion "
        "call (one turn of the agent loop), for any model that doesn't set its own "
        "ModelConfig.max_tokens override. Deliberately a *budget* choice, not a capability "
        "ceiling — every EVAL_MODELS entry can technically produce far more (Claude Sonnet "
        "4.5 supports up to 64,000, Claude Sonnet 5 up to 128,000, per OpenRouter's own "
        "listing) but a smaller per-turn cap keeps individual turns concise, fast, and "
        "cheap; it isn't meant to be raised to match a model's real maximum. Contrast "
        "max_per_instance_tokens, the OVERALL budget (input+output, summed across every "
        "turn in the episode) — independent axes: a low max_output_tokens_per_turn here "
        "only bounds one turn's output, not how many turns run or how large the "
        "accumulating conversation history (resent as input every turn) gets across the "
        "whole episode.",
    )
    max_tool_output_bytes: int = Field(
        default=4_096,
        gt=0,
        description="Max bytes of a single tool call's output shown to the model — longer "
        "output is truncated by Inspect with a note saying so. Set on the Task's "
        "GenerateConfig (inspect_task.pqcbench), not per model — see the comment there "
        "for why a per-model value is ignored. Inspect's own default when unset is 16 "
        "KiB; a noisy build/test log that size is resent as input on every later turn, so "
        "a smaller cap directly shrinks the accumulating conversation history. Applies "
        "to every agent and model.",
    )
    enable_compaction: bool = Field(
        default=False,
        description="Opt-in context compaction for the react agent: when the conversation "
        "nears 0.9 of the model's context window, the model summarizes its progress and "
        "the history sent to it is replaced with system prompt + task + that summary "
        "(Inspect's CompactionSummary — see eval/agents.py's _REACT_COMPACTION). Off by "
        "default: live trials with it on went worse, not better. Doesn't affect any "
        "message/token/cost limit — those count the full transcript and every model call, "
        "the summary call included.",
    )
    temperature: float = Field(
        default=0.0,
        ge=0.0,
        le=2.0,
        description="Default sampling temperature, for any model that doesn't set its own "
        "ModelConfig.temperature override.",
    )
    max_agent_messages: int | None = Field(
        default=None,
        gt=0,
        description="Message-count budget for the agent's tool-call loop. Unset "
        "(unlimited) by default — see max_agent_cost_usd's description for why all three "
        "budget axes (this, max_per_instance_tokens, max_agent_cost_usd) share that "
        "default, and why cli.py run requires at least one of them to actually be set.",
    )
    max_per_instance_tokens: int | None = Field(
        default=None,
        gt=0,
        description="OVERALL budget: total token usage (input+output, summed across every "
        "turn in the episode) for the agent's tool-call loop — contrast "
        "max_output_tokens_per_turn, the PER-TURN cap on one completion call's output "
        "alone. Unset (unlimited) by default — see max_agent_cost_usd's description.",
    )
    max_agent_cost_usd: float | None = Field(
        default=None,
        gt=0,
        description="Dollar-cost budget per instance (summed across every model call in "
        "that sample), enforced via Inspect's own cost_limit (Task-level, in "
        "inspect_task.pqcbench). Requires every evaluated model to have registered "
        "$/million-token pricing — cli.py's run command handles this automatically via "
        "pqcbench.model_config, which fetches current prices (and capability data) from "
        "OpenRouter's public listing and caches them to model_config.generated.yaml "
        "(refreshed with --refresh-pricing; model_config.override.yaml layers manual "
        "overrides on top, for models OpenRouter doesn't list or prices you want to "
        "pin).\n\n"
        "This, max_agent_messages, and max_per_instance_tokens are three independent "
        "backstops against three different failure modes — a cheap model can loop for a "
        "very long time on a very small budget, so cost alone doesn't bound runtime/API "
        "load, and per-token price varies by 10x+ across EVAL_MODELS, so a token/message "
        "budget sized for a cheap model doesn't bound spend on an expensive one. All three "
        "are unset (unlimited) by default for consistency, but cli.py run requires at "
        "least one of the three to actually be set before starting — a run with every "
        "backstop disabled has no protection against a genuinely runaway episode at all.",
    )
    max_run_tokens: int | None = Field(
        default=None,
        gt=0,
        description="WHOLE-RUN budget: total token usage (input+output) summed across "
        "every sample in one `pqcbench run` invocation — every (agent, model, instance) "
        "combination being evaluated together, not just one episode. Contrast "
        "max_per_instance_tokens, which resets per sample. Unset (unlimited) by default. "
        "Enforced via Inspect's own stackable inspect_ai.util.token_limit context manager, "
        "opened once around cli.py run's whole inspect_eval(...) call — the same "
        "mechanism every per-sample Task-level token_limit already uses, just at a wider "
        "scope, so it applies identically to every agent (react/basic-agent/swe-agent-aci "
        "all call Inspect's own generate() directly, so this accounting covers them "
        "uniformly with no per-agent wiring).",
    )
    max_run_cost_usd: float | None = Field(
        default=None,
        gt=0,
        description="WHOLE-RUN budget: total dollar cost summed across every sample in one "
        "`pqcbench run` invocation. Contrast max_agent_cost_usd, which resets per sample. "
        "Unset (unlimited) by default. Enforced the same way as max_run_tokens (see its "
        "description) via inspect_ai.util.cost_limit, and shares max_agent_cost_usd's "
        "requirement that every evaluated model have registered $/million-token pricing "
        "(cli.py run's pricing-resolution step covers both once either is set).",
    )
