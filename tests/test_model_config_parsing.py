"""Unit tests for parsing raw OpenRouter data into `ModelCapabilities` — merge helpers,
pricing conversion, and the top-level `fetch_openrouter_model_config` call (HTTP mocked via
`_fake_urlopen`). See `test_model_config_cache.py` for the on-disk cache/override layer built
on top of this."""

from __future__ import annotations

import io
import json
from unittest.mock import patch

import pytest
from inspect_ai.model import ModelCost

from pqcbench.model_config import (
    _deep_merge,
    _parse_model_capabilities,
    _parse_pricing,
    _price_per_million,
    fetch_openrouter_model_config,
)


def test_deep_merge_recurses_into_nested_dicts() -> None:
    base = {"pricing": {"input": 1.44, "output": 2.88}, "function_calling": True}
    override = {"pricing": {"input": 2.0}}

    assert _deep_merge(base, override) == {
        "pricing": {"input": 2.0, "output": 2.88},
        "function_calling": True,
    }


def test_deep_merge_replaces_non_dict_values_wholesale() -> None:
    base = {"input_modalities": ["text", "image"], "function_calling": True}
    override = {"input_modalities": ["text"], "function_calling": False}

    assert _deep_merge(base, override) == {
        "input_modalities": ["text"],
        "function_calling": False,
    }


def test_deep_merge_adds_new_keys_from_override() -> None:
    assert _deep_merge({"a": 1}, {"b": 2}) == {"a": 1, "b": 2}


def test_price_per_million_converts_per_token_string() -> None:
    assert _price_per_million("0.000003") == pytest.approx(3.0)


def test_price_per_million_accepts_numeric_types() -> None:
    assert _price_per_million(0.000015) == pytest.approx(15.0)


def test_price_per_million_none_when_missing() -> None:
    assert _price_per_million(None) is None


def test_price_per_million_none_when_not_numeric() -> None:
    assert _price_per_million("not-a-number") is None


def test_parse_pricing_reads_base_and_cache_prices() -> None:
    raw = {
        "prompt": "0.000003",
        "completion": "0.000015",
        "input_cache_write": "0.00000375",
        "input_cache_read": "0.0000003",
    }
    assert _parse_pricing(raw) == ModelCost(
        input=3.0, output=15.0, input_cache_write=3.75, input_cache_read=0.3
    )


def test_parse_pricing_falls_back_to_prompt_price_for_missing_cache_fields() -> None:
    raw = {"prompt": "0.000003", "completion": "0.000015"}
    assert _parse_pricing(raw) == ModelCost(
        input=3.0, output=15.0, input_cache_write=3.0, input_cache_read=3.0
    )


def test_parse_pricing_none_when_base_prices_missing() -> None:
    assert _parse_pricing({"web_search": "0.01"}) is None


def test_parse_model_capabilities_reads_supported_parameters_and_architecture() -> None:
    entry = {
        "pricing": {"prompt": "0.000003", "completion": "0.000015"},
        "supported_parameters": ["temperature", "tools", "reasoning"],
        "architecture": {"input_modalities": ["text", "image"], "output_modalities": ["text"]},
        "context_length": 200000,
        "top_provider": {"max_completion_tokens": 64000},
    }

    capabilities = _parse_model_capabilities(entry)

    assert capabilities.pricing is not None
    assert capabilities.supports_temperature is True
    assert capabilities.function_calling is True
    assert capabilities.reasoning is True
    assert capabilities.input_modalities == ["text", "image"]
    assert capabilities.output_modalities == ["text"]
    assert capabilities.context_length == 200000
    assert capabilities.max_completion_tokens == 64000


def test_parse_model_capabilities_defaults_when_fields_missing() -> None:
    # Not the same as ModelCapabilities()'s own bare default (supports_temperature=True,
    # used when a partial override doesn't set it) — an OpenRouter entry with no evidence
    # at all correctly parses to "unknown, assume unsupported", not "assume supported".
    capabilities = _parse_model_capabilities({})

    assert capabilities.pricing is None
    assert capabilities.supports_temperature is False
    assert capabilities.function_calling is False
    assert capabilities.reasoning is False
    assert capabilities.input_modalities == ["text"]
    assert capabilities.output_modalities == ["text"]


def _fake_urlopen(payload: dict) -> io.BytesIO:
    return io.BytesIO(json.dumps(payload).encode())


def test_fetch_openrouter_model_config_parses_the_models_listing() -> None:
    payload = {
        "data": [
            {
                "id": "anthropic/claude-sonnet-4.5",
                "pricing": {"prompt": "0.000003", "completion": "0.000015"},
                "supported_parameters": ["temperature", "tools"],
            },
            {"id": "some/malformed-entry"},
        ]
    }
    with patch("pqcbench.model_config.urllib.request.urlopen") as mock_urlopen:
        mock_urlopen.return_value.__enter__.return_value = _fake_urlopen(payload)
        config = fetch_openrouter_model_config()

    assert set(config) == {"anthropic/claude-sonnet-4.5", "some/malformed-entry"}
    pricing = config["anthropic/claude-sonnet-4.5"].pricing
    assert pricing is not None
    assert pricing.input == pytest.approx(3.0)
    assert config["anthropic/claude-sonnet-4.5"].function_calling is True
    assert config["some/malformed-entry"].pricing is None
