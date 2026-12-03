"""Unit tests for the on-disk cache/override layer built on top of `model_config.py`'s
OpenRouter parsing (see `test_model_config_parsing.py`): YAML round-tripping, `resolve_
model_config`'s fetch/refresh/override-merge behavior, and `missing_pricing`."""

from __future__ import annotations

import io
import json
from pathlib import Path
from unittest.mock import patch

import pytest
from inspect_ai.model import ModelCost

from pqcbench.model_config import (
    ModelCapabilities,
    load_model_config_yaml,
    missing_pricing,
    resolve_model_config,
    write_model_config_yaml,
)


def _fake_urlopen(payload: dict) -> io.BytesIO:
    return io.BytesIO(json.dumps(payload).encode())


def test_write_and_load_model_config_yaml_round_trips(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    entry = ModelCapabilities(
        pricing=ModelCost(input=3.0, output=15.0, input_cache_write=3.75, input_cache_read=0.3),
        function_calling=True,
    )

    write_model_config_yaml({"anthropic/claude-sonnet-4.5": entry}, path, header="# generated\n")

    assert path.read_text().startswith("# generated\n")
    loaded = load_model_config_yaml(path)
    assert loaded == {"anthropic/claude-sonnet-4.5": entry}


def test_load_model_config_yaml_empty_when_file_missing(tmp_path: Path) -> None:
    assert load_model_config_yaml(tmp_path / "nonexistent.yaml") == {}


def test_resolve_model_config_fetches_when_no_cache_exists(tmp_path: Path) -> None:
    generated_path = tmp_path / "generated.yaml"
    override_path = tmp_path / "override.yaml"
    payload = {
        "data": [
            {
                "id": "openai/gpt-4o-mini",
                "pricing": {"prompt": "0.00000015", "completion": "0.0000006"},
                "supported_parameters": ["temperature"],
            }
        ]
    }
    with patch("pqcbench.model_config.urllib.request.urlopen") as mock_urlopen:
        mock_urlopen.return_value.__enter__.return_value = _fake_urlopen(payload)
        config = resolve_model_config(
            ["openai/gpt-4o-mini"],
            force_refresh=False,
            generated_path=generated_path,
            override_path=override_path,
        )

    assert generated_path.is_file()
    pricing = config["openai/gpt-4o-mini"].pricing
    assert pricing is not None
    assert pricing.input == pytest.approx(0.15)
    assert config["openai/gpt-4o-mini"].supports_temperature is True


def test_resolve_model_config_reuses_cache_without_refetching(tmp_path: Path) -> None:
    generated_path = tmp_path / "generated.yaml"
    override_path = tmp_path / "override.yaml"
    write_model_config_yaml(
        {"openai/gpt-4o-mini": ModelCapabilities(function_calling=True)}, generated_path
    )

    with patch("pqcbench.model_config.urllib.request.urlopen") as mock_urlopen:
        config = resolve_model_config(
            ["openai/gpt-4o-mini"],
            force_refresh=False,
            generated_path=generated_path,
            override_path=override_path,
        )
        mock_urlopen.assert_not_called()

    assert config["openai/gpt-4o-mini"].function_calling is True


def test_resolve_model_config_fetches_a_model_missing_from_an_existing_cache(
    tmp_path: Path,
) -> None:
    # Regression coverage (mirrors the equivalent model_pricing.py-era test): a cache from
    # a previous run (covering different models) must not silently omit a newly-requested
    # model just because *some* cache file already existed.
    generated_path = tmp_path / "generated.yaml"
    override_path = tmp_path / "override.yaml"
    write_model_config_yaml(
        {"openai/gpt-4o-mini": ModelCapabilities(function_calling=True)}, generated_path
    )
    payload = {
        "data": [
            {
                "id": "anthropic/claude-sonnet-4.5",
                "pricing": {"prompt": "0.000003", "completion": "0.000015"},
                "supported_parameters": ["tools"],
            }
        ]
    }

    with patch("pqcbench.model_config.urllib.request.urlopen") as mock_urlopen:
        mock_urlopen.return_value.__enter__.return_value = _fake_urlopen(payload)
        config = resolve_model_config(
            ["openai/gpt-4o-mini", "anthropic/claude-sonnet-4.5"],
            force_refresh=False,
            generated_path=generated_path,
            override_path=override_path,
        )
        mock_urlopen.assert_called_once()

    assert config["openai/gpt-4o-mini"].function_calling is True
    assert config["anthropic/claude-sonnet-4.5"].function_calling is True
    # The previously-cached model's entry survives the fetch — not wholesale-replaced.
    assert load_model_config_yaml(generated_path)["openai/gpt-4o-mini"].function_calling is True


def test_resolve_model_config_force_refresh_refetches_even_with_cache(tmp_path: Path) -> None:
    generated_path = tmp_path / "generated.yaml"
    override_path = tmp_path / "override.yaml"
    write_model_config_yaml(
        {"openai/gpt-4o-mini": ModelCapabilities(function_calling=False)}, generated_path
    )
    payload = {
        "data": [
            {
                "id": "openai/gpt-4o-mini",
                "pricing": {"prompt": "0.00000015", "completion": "0.0000006"},
                "supported_parameters": ["tools"],
            }
        ]
    }

    with patch("pqcbench.model_config.urllib.request.urlopen") as mock_urlopen:
        mock_urlopen.return_value.__enter__.return_value = _fake_urlopen(payload)
        config = resolve_model_config(
            ["openai/gpt-4o-mini"],
            force_refresh=True,
            generated_path=generated_path,
            override_path=override_path,
        )
        mock_urlopen.assert_called_once()

    assert config["openai/gpt-4o-mini"].function_calling is True


def test_resolve_model_config_override_wins_over_generated(tmp_path: Path) -> None:
    generated_path = tmp_path / "generated.yaml"
    override_path = tmp_path / "override.yaml"
    write_model_config_yaml(
        {"deepseek/deepseek-v4-flash": ModelCapabilities(function_calling=True)}, generated_path
    )
    # Overriding a value OpenRouter itself reports as supported — the whole reason this
    # module's docstring warns "tools accepted" isn't the same as "reliably well-behaved".
    write_model_config_yaml(
        {"deepseek/deepseek-v4-flash": ModelCapabilities(function_calling=False)}, override_path
    )

    config = resolve_model_config(
        ["deepseek/deepseek-v4-flash"],
        force_refresh=False,
        generated_path=generated_path,
        override_path=override_path,
    )

    assert config["deepseek/deepseek-v4-flash"].function_calling is False


def test_resolve_model_config_merges_a_partial_pricing_override(tmp_path: Path) -> None:
    # Regression test: pricing is itself a nested object (ModelCost's four sub-fields) — a
    # flat (non-recursive) per-model merge would let overriding just `pricing.input` wipe
    # out output/input_cache_write/input_cache_read from the fetched value, the identical
    # bug the top-level per-model merge had before it was fixed, one level deeper.
    generated_path = tmp_path / "generated.yaml"
    override_path = tmp_path / "override.yaml"
    write_model_config_yaml(
        {
            "deepseek/deepseek-v4-pro": ModelCapabilities(
                pricing=ModelCost(
                    input=1.44, output=2.88, input_cache_write=1.44, input_cache_read=0.12
                )
            )
        },
        generated_path,
    )
    # Written as raw partial YAML, not via write_model_config_yaml (which always dumps
    # every ModelCost sub-field) — a real hand-edited override correcting just one price.
    override_path.write_text("deepseek/deepseek-v4-pro:\n  pricing:\n    input: 2.0\n")

    config = resolve_model_config(
        ["deepseek/deepseek-v4-pro"],
        force_refresh=False,
        generated_path=generated_path,
        override_path=override_path,
    )

    pricing = config["deepseek/deepseek-v4-pro"].pricing
    assert pricing is not None
    assert pricing.input == 2.0  # the overridden field
    assert pricing.output == 2.88  # everything else survives from the fetched value
    assert pricing.input_cache_write == 1.44
    assert pricing.input_cache_read == 0.12


def test_resolve_model_config_fetches_even_for_an_overridden_model_on_a_fresh_cache(
    tmp_path: Path,
) -> None:
    # Regression test for a real bug: the previous implementation skipped fetching for any
    # model with an override entry at all, on the assumption an override always fully
    # covers that model. That's wrong for a *partial* override (e.g. just correcting
    # function_calling) — on a fresh cache, skipping the fetch left every other field
    # (including pricing) stuck at ModelCapabilities' bare defaults instead of the real
    # fetched values, silently breaking PQCBENCH_MAX_AGENT_COST_USD for that model.
    generated_path = tmp_path / "generated.yaml"
    override_path = tmp_path / "override.yaml"
    # Written as genuinely partial raw YAML (just the one field), not via
    # write_model_config_yaml — that always dumps every ModelCapabilities field, which
    # would silently turn this into a full override and defeat the point of this test,
    # the same way a real hand-edited override.yaml entry is partial.
    override_path.write_text("deepseek/deepseek-v4-pro:\n  function_calling: false\n")
    payload = {
        "data": [
            {
                "id": "deepseek/deepseek-v4-pro",
                "pricing": {"prompt": "0.00000144", "completion": "0.00000288"},
                "supported_parameters": ["tools"],
            }
        ]
    }

    with patch("pqcbench.model_config.urllib.request.urlopen") as mock_urlopen:
        mock_urlopen.return_value.__enter__.return_value = _fake_urlopen(payload)
        config = resolve_model_config(
            ["deepseek/deepseek-v4-pro"],
            force_refresh=False,
            generated_path=generated_path,
            override_path=override_path,
        )
        mock_urlopen.assert_called_once()

    entry = config["deepseek/deepseek-v4-pro"]
    assert entry.pricing is not None
    assert entry.pricing.input == pytest.approx(1.44)
    # The one field the override actually set still wins over the fetched value.
    assert entry.function_calling is False


def test_resolve_model_config_caches_a_placeholder_for_an_override_only_model(
    tmp_path: Path,
) -> None:
    # A model OpenRouter doesn't list at all, entirely covered by an override: the first
    # call has to attempt a fetch (it can't yet know OpenRouter won't have it), but a
    # second call shouldn't re-fetch forever just because this model can never appear in
    # OpenRouter's response.
    generated_path = tmp_path / "generated.yaml"
    override_path = tmp_path / "override.yaml"
    write_model_config_yaml(
        {
            "openai/gpt-5.6-luna-pro": ModelCapabilities(
                pricing=ModelCost(input=5, output=15, input_cache_write=5, input_cache_read=5)
            )
        },
        override_path,
    )

    with patch("pqcbench.model_config.urllib.request.urlopen") as mock_urlopen:
        mock_urlopen.return_value.__enter__.return_value = _fake_urlopen({"data": []})
        config = resolve_model_config(
            ["openai/gpt-5.6-luna-pro"],
            force_refresh=False,
            generated_path=generated_path,
            override_path=override_path,
        )
        mock_urlopen.assert_called_once()

    pricing = config["openai/gpt-5.6-luna-pro"].pricing
    assert pricing is not None
    assert pricing.input == 5.0

    with patch("pqcbench.model_config.urllib.request.urlopen") as mock_urlopen:
        config = resolve_model_config(
            ["openai/gpt-5.6-luna-pro"],
            force_refresh=False,
            generated_path=generated_path,
            override_path=override_path,
        )
        mock_urlopen.assert_not_called()

    pricing = config["openai/gpt-5.6-luna-pro"].pricing
    assert pricing is not None
    assert pricing.input == 5.0


def test_resolve_model_config_omits_unrequested_models(tmp_path: Path) -> None:
    generated_path = tmp_path / "generated.yaml"
    override_path = tmp_path / "override.yaml"
    write_model_config_yaml(
        {
            "openai/gpt-4o-mini": ModelCapabilities(),
            "anthropic/claude-sonnet-4.5": ModelCapabilities(),
        },
        generated_path,
    )

    config = resolve_model_config(
        ["openai/gpt-4o-mini"],
        force_refresh=False,
        generated_path=generated_path,
        override_path=override_path,
    )

    assert set(config) == {"openai/gpt-4o-mini"}


def test_missing_pricing_names_unpriced_models() -> None:
    config = {
        "openai/gpt-4o-mini": ModelCapabilities(
            pricing=ModelCost(input=1, output=2, input_cache_write=1, input_cache_read=1)
        ),
        "openai/gpt-5.6-luna-pro": ModelCapabilities(),
    }

    assert missing_pricing(["openai/gpt-4o-mini", "openai/gpt-5.6-luna-pro"], config) == [
        "openai/gpt-5.6-luna-pro"
    ]


def test_missing_pricing_names_a_model_absent_from_config_entirely() -> None:
    assert missing_pricing(["openai/gpt-5.6-luna-pro"], {}) == ["openai/gpt-5.6-luna-pro"]


def test_missing_pricing_empty_when_all_present() -> None:
    config = {
        "openai/gpt-4o-mini": ModelCapabilities(
            pricing=ModelCost(input=1, output=2, input_cache_write=1, input_cache_read=1)
        )
    }

    assert missing_pricing(["openai/gpt-4o-mini"], config) == []
