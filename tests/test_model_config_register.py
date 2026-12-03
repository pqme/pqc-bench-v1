"""Unit tests for `model_config.register_with_inspect` — what gets registered with
Inspect's model-info registry before `cli run` calls `inspect_eval`."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from inspect_ai.model import ModelCost, get_model_info
from inspect_ai.model._model_info import _custom_models, _result_cache

from pqcbench.model_config import ModelCapabilities, register_with_inspect

_UNKNOWN_ID = "pqcbench-test/not-in-inspects-database"
_PRICING = ModelCost(input=1.0, output=2.0, input_cache_write=1.25, input_cache_read=0.1)


@pytest.fixture(autouse=True)
def _clean_registry() -> Iterator[None]:
    yield
    _custom_models.pop(f"openrouter/{_UNKNOWN_ID}", None)
    _result_cache.clear()


def test_unknown_model_gets_context_length_even_without_a_cost_budget() -> None:
    # The react agent's compaction threshold is a fraction of this — without it, Inspect
    # falls back to a hardcoded 128K for any model it doesn't know.
    config = {_UNKNOWN_ID: ModelCapabilities(context_length=1_048_576, pricing=_PRICING)}

    register_with_inspect([_UNKNOWN_ID], config, include_cost=False)

    info = get_model_info(f"openrouter/{_UNKNOWN_ID}")
    assert info is not None
    assert info.context_length == 1_048_576
    assert info.cost is None


def test_unknown_model_gets_pricing_under_a_cost_budget() -> None:
    config = {_UNKNOWN_ID: ModelCapabilities(context_length=200_000, pricing=_PRICING)}

    register_with_inspect([_UNKNOWN_ID], config, include_cost=True)

    info = get_model_info(f"openrouter/{_UNKNOWN_ID}")
    assert info is not None
    assert info.cost == _PRICING
    assert info.context_length == 200_000
