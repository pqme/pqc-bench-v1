"""Shell-completion helpers for `pqcbench`'s CLI, plus a real bug workaround in `typer`'s
own zsh completion generator — a wholly separate concern from any command's own business
logic, so it lives on its own rather than at the top of a command module."""

from __future__ import annotations

from typing import Any

import typer
import yaml
from typer import _completion_classes

from pqcbench.authoring.draft import list_instance_ids
from pqcbench.campaign import CAMPAIGN_FILENAME, campaign_dir, list_campaigns, list_runs
from pqcbench.cli._app import DEFAULT_BENCH_ROOT
from pqcbench.eval.agent_ids import EVAL_AGENT_IDS
from pqcbench.model_ids import EVAL_MODEL_IDS


def _patch_typer_zsh_complete_to_avoid_describe_gap_fill() -> None:
    """Work around a real bug in `typer`'s own zsh completion generator (not oh-my-zsh, not
    a `pqcbench` completion-data bug — confirmed by tracing zsh's completion system live via
    `_complete_debug` and by bisecting against a from-scratch `zsh -f` shell with none of
    this user's config loaded).

    `typer._completion_classes.ZshComplete.complete` unconditionally wraps every candidate
    in `_arguments '*: :((...))'`, regardless of whether any candidate has help text. zsh's
    own `_arguments` (see `/usr/share/zsh/functions/Completion/Base/_arguments`) routes that
    specific `((...))` action form through `_describe`, and — independent of any fuzzy
    matcher-list — `_describe` has a real quirk: when multiple matches share both a common
    prefix and a common suffix (e.g. `google/gemini-3.6-flash` / `google/gemini-3.7-flash`,
    common prefix `google/gemini-3.`, common suffix `-flash`), one Tab press inserts *both*
    pieces and leaves the cursor parked in the ambiguous gap between them — the raw buffer
    literally reads `google/gemini-3.-flash` with the cursor sitting right after the `3.`,
    not a typo or a corrupted candidate string. A previous attempt at this fix (superseded
    by this one) diagnosed it as oh-my-zsh's fuzzy `matcher-list` merging candidates and
    tried to scope that off per-command — verified live via `_complete_debug` that this
    never actually took effect (`_main_complete` reads `matcher-list` *before* command
    dispatch resolves which command is completing, at a curcontext that has no command name
    in it yet, so no command-scoped zstyle pattern for `matcher-list` can ever match that
    read — a structural property of zsh's completion system, not specific to this project)
    and, separately, that fuzzy matching was never the actual cause: the same garbled
    gap-fill reproduces from a `zsh -f` shell with oh-my-zsh entirely absent, and switching
    to plain zsh `compadd` (see below) stays clean even with oh-my-zsh's real fuzzy
    `matcher-list` still active.

    None of `pqcbench`'s own completions (`_complete_model`/`_complete_agent`/
    `_complete_path`) ever attach help text to a candidate, so the `_describe` path buys
    them nothing — the fix is to skip it and go straight to `_arguments '*: :(...)'`
    (single-paren, no descriptions), which `_arguments` instead routes through plain
    `compadd` and which does not have this gap-fill behavior (confirmed the same way).
    Candidates that *do* carry help text still go through `typer`'s original `_describe`
    path unchanged, so a future completion with real per-candidate descriptions keeps
    that behavior.

    Monkeypatching this specific classmethod, rather than editing the shared zsh template
    (as the superseded matcher-list attempt did), because the bug lives in `format_completion
    `/`complete`'s Python logic, not in the zsh script `--install-completion` writes out —
    there's nothing in the static template to patch."""
    zsh_complete_cls = _completion_classes.ZshComplete
    original_format_completion = zsh_complete_cls.format_completion

    def _escape_for_plain_compadd(value: str) -> str:
        # Same escaping as typer's own `format_completion`, minus the colon escape it
        # only needs for `_describe`'s prefix:description splitting — the single-paren
        # `(...)` action form `_arguments` uses here evals each entry as a plain quoted
        # array element, with no colon-splitting, so a literal `:` needs no escaping.
        return value.replace('"', '""').replace("'", "''").replace("$", "\\$").replace("`", "\\`")

    def _complete_without_describe_gap_fill(self: Any) -> str:
        args, incomplete = self.get_completion_args()
        completions = self.get_completions(args, incomplete)
        if not completions:
            return "_files"
        if any(item.help for item in completions):
            res = [original_format_completion(self, item) for item in completions]
            args_str = "\n".join(res)
            return f"_arguments '*: :(({args_str}))'"
        quoted = [f'"{_escape_for_plain_compadd(item.value)}"' for item in completions]
        return f"_arguments '*: :({' '.join(quoted)})'"

    zsh_complete_cls.complete = _complete_without_describe_gap_fill


_patch_typer_zsh_complete_to_avoid_describe_gap_fill()


def _complete_path(ctx: typer.Context, incomplete: str) -> list[str]:
    """Shell completion for a `--path`/instance-id argument: every instance id under
    `--bench-root` (if already typed) or `DEFAULT_BENCH_ROOT` otherwise that starts with
    what's typed so far. Uses `list_instance_ids`'s cheap filename scan, not full schema
    validation — a shell blocks on this every time a user hits Tab, so it has to stay fast."""
    root = ctx.params.get("bench_root") or DEFAULT_BENCH_ROOT
    return [
        instance_id for instance_id in list_instance_ids(root) if instance_id.startswith(incomplete)
    ]


def _complete_model(incomplete: str) -> list[str]:
    # pqcbench.model_ids has zero heavy imports, unlike pqcbench.models (whose
    # ModelConfig subclasses inspect_ai's GenerateConfig — measured ~1.2s to import,
    # which would make every --model Tab-press noticeably laggy). See its docstring.
    return [model_id for model_id in EVAL_MODEL_IDS if model_id.startswith(incomplete)]


def _complete_agent(incomplete: str) -> list[str]:
    # Same rationale as _complete_model: pqcbench.eval.agent_ids has none of agents.py's
    # inspect_ai.agent/solver/tool imports.
    return [agent_id for agent_id in EVAL_AGENT_IDS if agent_id.startswith(incomplete)]


def _complete_campaign(incomplete: str) -> list[str]:
    return [name for name in list_campaigns() if name.startswith(incomplete)]


def _campaign_name(ctx: typer.Context) -> str | None:
    """The campaign named by the command's `name` argument. While an option's value is being
    completed (`campaign run <name> -i <Tab>`), click 8.5 leaves the positional argument
    unparsed in `ctx.args` rather than `ctx.params`, so look there too."""
    name = ctx.params.get("name")
    if name:
        return name
    known = set(list_campaigns())
    return next((arg for arg in getattr(ctx, "args", []) if arg in known), None)


def _campaign_list(ctx: typer.Context, key: str) -> list[str] | None:
    """The `key` list from the `campaign.yaml` named by the command's `name` argument, read
    as plain YAML (no validation, so a half-edited file still completes), or `None` if
    there's no such campaign yet."""
    name = _campaign_name(ctx)
    path = campaign_dir(name) / CAMPAIGN_FILENAME if name else None
    if path is None or not path.is_file():
        return None
    try:
        values = (yaml.safe_load(path.read_text()) or {}).get(key)
    except yaml.YAMLError:
        return None
    return [str(value) for value in values] if isinstance(values, list) else None


def _complete_campaign_run(ctx: typer.Context, incomplete: str) -> list[str]:
    name = _campaign_name(ctx)
    runs = list_runs(name) if name else []
    return [run for run in runs if run.startswith(incomplete)]


def _complete_campaign_instance(ctx: typer.Context, incomplete: str) -> list[str]:
    instances = _campaign_list(ctx, "instances")
    if instances is None:
        return _complete_path(ctx, incomplete)
    return [instance for instance in instances if instance.startswith(incomplete)]


def _complete_campaign_agent(ctx: typer.Context, incomplete: str) -> list[str]:
    agents = _campaign_list(ctx, "agents")
    if agents is None:
        return _complete_agent(incomplete)
    return [agent for agent in agents if agent.startswith(incomplete)]


def _complete_campaign_model(ctx: typer.Context, incomplete: str) -> list[str]:
    models = _campaign_list(ctx, "models")
    if models is None:
        return _complete_model(incomplete)
    return [model for model in models if model.startswith(incomplete)]
