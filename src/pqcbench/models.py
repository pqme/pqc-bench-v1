"""Models this harness is configured to evaluate.

`pqcbench run` runs every model in `EVAL_MODELS` when `--model` is omitted, or the subset
named via `--model <id>` (repeatable), matched on `ModelConfig.id`.

`EVAL_MODELS` is loaded from `models.yaml` at the project root, not hand-written as Python
subclasses (an earlier version of this module was one `ModelConfig` subclass per model —
replaced because every fact a subclass *could* express beyond an id (pricing, whether a
model supports temperature/function calling/reasoning) was either duplicated auto-fetched
data or dead weight, and every real model actually being evaluated only ever set `id`
anyway). `models.yaml`'s own header comment documents its schema — add a model by adding
its id there, not by writing Python.

`ModelConfig` still extends Inspect AI's own `GenerateConfig`, so any generation setting it
exposes (`temperature`, `max_tokens`, `reasoning_effort`, `top_p`, ...) can still be set per
model in `models.yaml` directly, without a bespoke wrapper field for each one — pydantic
validates a YAML entry's keys against `GenerateConfig`'s real fields the same way it would
have validated a subclass's overrides. `supports_temperature` no longer lives on
`ModelConfig` at all — it's now sourced from `model_config.py`'s auto-fetched `ModelCapabilities`
(passed into `to_inspect_model` by the caller — `cli.py run` resolves it once per run, the
same way it already resolves pricing), a real per-model fact an OpenRouter fetch can report
accurately, that hand-maintaining in this file would only let go stale. `context_window`
is gone outright, not replaced by anything: it was never actually read anywhere even
before this file stopped being hand-written (`ModelCapabilities.context_length` is fetched
from OpenRouter and available if something ends up needing it, but nothing does yet).

`model_ids.py`'s `EVAL_MODEL_IDS` reads the same `models.yaml` (see that module's own
docstring for why it's split out at all — so `cli.py`'s `--model` shell completion can list
ids without paying `inspect_ai`'s ~1.2s import cost); both derive from one file now, so
there's no separate "keep two lists in sync" concern to test for.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from inspect_ai.model import GenerateConfig, Model, get_model
from pydantic import ConfigDict, Field

from pqcbench.config import PROJECT_ROOT, EvalSettings
from pqcbench.model_config import ModelCapabilities

MODELS_YAML_PATH = PROJECT_ROOT / "models.yaml"


class ModelConfig(GenerateConfig):
    """Per-model generation config, loaded from one `models.yaml` entry."""

    model_config = ConfigDict(frozen=True)

    id: str
    # Passed straight through to `get_model()` as provider-level model args (e.g.
    # OpenRouter's `reasoning_enabled`) — a provider arg, not a `GenerateConfig` field.
    model_args: dict[str, Any] = Field(default_factory=dict)

    def to_inspect_model(
        self, settings: EvalSettings, capabilities: ModelCapabilities | None = None
    ) -> Model:
        """Build the Inspect AI `Model`, layering harness defaults onto this model's
        `GenerateConfig` overrides. `capabilities` — this model's auto-fetched `model_
        config.ModelCapabilities`, pre-resolved by the caller (`cli.py run`, once per run,
        not fetched here) — supplies `supports_temperature`; `None` (no capability data
        available, e.g. a model OpenRouter doesn't list) assumes `True`, the same default
        the old hand-maintained field used to have."""
        supports_temperature = capabilities.supports_temperature if capabilities else True
        temperature = self.temperature if supports_temperature else None
        if supports_temperature and temperature is None:
            temperature = settings.temperature
        overrides = self.model_dump(include=set(GenerateConfig.model_fields))
        overrides.update(
            max_tokens=self.max_tokens or settings.max_output_tokens_per_turn,
            timeout=int(self.timeout or settings.request_timeout_seconds),
            temperature=temperature,
        )
        config = GenerateConfig(**overrides)
        return get_model(f"openrouter/{self.id}", config=config, **self.model_args)


def load_eval_models(path: Path = MODELS_YAML_PATH) -> tuple[ModelConfig, ...]:
    """Parse `models.yaml` into `ModelConfig` instances — one per roster entry."""
    raw = yaml.safe_load(path.read_text()) or []
    return tuple(ModelConfig(**entry) for entry in raw)


EVAL_MODELS: tuple[ModelConfig, ...] = load_eval_models()


def resolve_models(names: list[str] | None) -> list[ModelConfig]:
    """Validate `--model` values against `EVAL_MODELS` ids; all of them if `names` is
    empty/`None`. Raises `ValueError` naming any id that isn't listed."""
    by_id = {model.id: model for model in EVAL_MODELS}
    if not names:
        return list(EVAL_MODELS)

    unknown = [name for name in names if name not in by_id]
    if unknown:
        raise ValueError(f"unknown model(s): {', '.join(unknown)}. Allowed: {', '.join(by_id)}")

    return [by_id[name] for name in names]
