"""Unit tests for OpenRouter model configuration."""

from pathlib import Path

import pytest

from pqcbench.config import EvalSettings
from pqcbench.model_config import ModelCapabilities
from pqcbench.model_ids import EVAL_MODEL_IDS
from pqcbench.models import EVAL_MODELS, ModelConfig, load_eval_models, resolve_models


def test_resolve_models_defaults_to_all() -> None:
    assert resolve_models(None) == list(EVAL_MODELS)
    assert resolve_models([]) == list(EVAL_MODELS)


def test_resolve_models_filters_by_id() -> None:
    wanted = [EVAL_MODELS[0].id]
    assert resolve_models(wanted) == [EVAL_MODELS[0]]


def test_resolve_models_rejects_unknown_id() -> None:
    with pytest.raises(ValueError, match="unknown model"):
        resolve_models(["not-a-real-model"])


def test_eval_models_have_unique_ids() -> None:
    ids = [model.id for model in EVAL_MODELS]
    assert len(ids) == len(set(ids))


def test_eval_model_ids_matches_eval_models() -> None:
    # model_ids.EVAL_MODEL_IDS exists so cli.py's --model shell completion can list model
    # ids without importing this (inspect_ai-dependent, ~1.2s) module. Both now parse the
    # same models.yaml, so this is really a sanity check that the two loaders read that
    # file the same way — not a "kept manually in sync" concern the way it used to be
    # when EVAL_MODEL_IDS was a separately hand-written tuple.
    assert EVAL_MODEL_IDS == tuple(model.id for model in EVAL_MODELS)


def test_to_inspect_model_builds_openrouter_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-v1-test")
    settings = EvalSettings()
    model = EVAL_MODELS[0].to_inspect_model(settings)
    assert str(model).startswith("openrouter/")


def test_to_inspect_model_disables_temperature_when_capabilities_say_unsupported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-v1-test")
    settings = EvalSettings()
    capabilities = ModelCapabilities(supports_temperature=False)

    model = EVAL_MODELS[0].to_inspect_model(settings, capabilities)

    assert model.config.temperature is None


def test_to_inspect_model_defaults_to_supporting_temperature_when_capabilities_unknown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # No capability data at all (e.g. a model OpenRouter's listing doesn't cover) — assume
    # temperature works, the same default the old hand-maintained field used to have.
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-v1-test")
    settings = EvalSettings()

    model = EVAL_MODELS[0].to_inspect_model(settings, capabilities=None)

    assert model.config.temperature == settings.temperature


def test_load_eval_models_parses_models_yaml(tmp_path: Path) -> None:
    path = tmp_path / "models.yaml"
    path.write_text(
        "- id: anthropic/claude-sonnet-5\n" "- id: openai/gpt-4o-mini\n" "  temperature: 0.2\n"
    )

    models = load_eval_models(path)

    assert models == (
        ModelConfig(id="anthropic/claude-sonnet-5"),
        ModelConfig(id="openai/gpt-4o-mini", temperature=0.2),
    )


def test_load_eval_models_empty_file_yields_no_models(tmp_path: Path) -> None:
    path = tmp_path / "models.yaml"
    path.write_text("")

    assert load_eval_models(path) == ()
