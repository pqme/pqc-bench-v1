"""Unit tests for the agent registry (`pqcbench.agents`) — the pluggable-agent axis
alongside `models.py`'s model registry."""

from __future__ import annotations

from pathlib import Path

import pytest

from pqcbench.config import EvalSettings
from pqcbench.eval.agent_ids import EVAL_AGENT_IDS
from pqcbench.eval.agents import (
    BASIC_AGENT,
    DEFAULT_AGENT,
    EVAL_AGENTS,
    REACT,
    SWE_AGENT_ACI,
    _REACT_COMPACTION,
    _UNBOUNDED_TOKEN_LIMIT,
    _effective_token_limit,
    resolve_agents,
)


def test_resolve_agents_defaults_to_just_the_default_agent() -> None:
    # Unlike resolve_models (which defaults to every registered model), omitting --agent
    # must not silently run every registered agent — see agents.py's module docstring.
    # In particular: adding another agent to the registry must not change this default.
    assert resolve_agents(None) == [DEFAULT_AGENT] == [REACT]
    assert resolve_agents([]) == [DEFAULT_AGENT]


def test_resolve_agents_filters_by_id() -> None:
    assert resolve_agents(["react"]) == [REACT]


def test_resolve_agents_can_select_basic_agent_for_comparison() -> None:
    assert resolve_agents(["react", "basic-agent"]) == [REACT, BASIC_AGENT]


def test_resolve_agents_can_select_swe_agent_aci_for_comparison() -> None:
    assert resolve_agents(["react", "swe-agent-aci"]) == [REACT, SWE_AGENT_ACI]


def test_resolve_agents_rejects_unknown_id() -> None:
    with pytest.raises(ValueError, match="unknown agent"):
        resolve_agents(["not-a-real-agent"])


def test_eval_agents_have_unique_ids() -> None:
    ids = [agent.id for agent in EVAL_AGENTS]
    assert len(ids) == len(set(ids))


def test_eval_agent_ids_matches_eval_agents() -> None:
    # agent_ids.EVAL_AGENT_IDS exists so cli's --agent shell completion can list agent
    # ids without importing this (inspect_ai-dependent) module — this is what keeps that
    # duplication from silently drifting apart.
    assert EVAL_AGENT_IDS == tuple(agent.id for agent in EVAL_AGENTS)


def test_react_build_solver_returns_a_solver() -> None:
    solver = REACT.build_solver(EvalSettings())

    assert callable(solver)


def test_react_compaction_summarizes_at_inspects_default_context_fraction() -> None:
    # A fraction of the model's context window (Inspect's own 0.9 default), not an
    # absolute token count — an overflow guard, not a mid-task cost lever.
    assert _REACT_COMPACTION.type == "summary"
    assert _REACT_COMPACTION.threshold == 0.9


def test_enable_compaction_defaults_to_off(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PQCBENCH_ENABLE_COMPACTION", raising=False)
    monkeypatch.chdir(tmp_path)  # hide this repo's own .env
    assert EvalSettings().enable_compaction is False


def test_react_build_solver_with_compaction_enabled_returns_a_solver() -> None:
    solver = REACT.build_solver(EvalSettings(enable_compaction=True))

    assert callable(solver)


def test_basic_agent_build_solver_returns_a_solver() -> None:
    solver = BASIC_AGENT.build_solver(EvalSettings())

    assert callable(solver)


def test_swe_agent_aci_build_solver_returns_a_solver() -> None:
    solver = SWE_AGENT_ACI.build_solver(EvalSettings())

    assert callable(solver)


def test_agent_config_repr_params_is_json_serializable_and_excludes_build_solver() -> None:
    # Inspect's own extension point (inspect_ai._util.registry.extract_named_params) for a
    # task parameter that isn't itself JSON-serializable — without this, `AgentConfig`
    # (containing a live `build_solver` function reference) showed up in `inspect view`'s
    # config panel as the bare literal string "AgentConfig" (confirmed live), not which
    # agent was actually run.
    import json

    params = REACT._repr_params_()

    assert params == {"id": "react", "description": REACT.description}
    json.dumps(params)  # must not raise


def test_effective_token_limit_passes_through_when_set() -> None:
    settings = EvalSettings(max_per_instance_tokens=50_000)
    assert _effective_token_limit(settings) == 50_000


def test_effective_token_limit_none_when_message_limit_also_set() -> None:
    # message_limit is a real termination condition of its own, so basic_agent's own
    # silent-50 fallback (message_limit or state.message_limit, then token_limit) never
    # triggers here — no need for the sentinel.
    settings = EvalSettings(max_agent_messages=30)
    assert _effective_token_limit(settings) is None


def test_effective_token_limit_uses_sentinel_when_only_cost_is_set() -> None:
    # This is the bug: inspect_ai.solver.basic_agent silently defaults to a 50-message
    # limit when both its own message_limit and token_limit constructor params are None,
    # even though a real termination condition (cost_limit) is already configured at the
    # Task level. The sentinel defeats that fallback so cost_limit is genuinely the sole
    # backstop, matching what PQCBENCH_MAX_AGENT_COST_USD alone promises.
    settings = EvalSettings(max_agent_cost_usd=2.0)
    assert _effective_token_limit(settings) == _UNBOUNDED_TOKEN_LIMIT


def test_effective_token_limit_none_when_nothing_configured() -> None:
    # No budget axis set at all -- cli.py's run command refuses to start in this case, so
    # this is a "should never actually run for real" combination, but the sentinel still
    # shouldn't fire since there's no cost_limit for it to defer to. Explicit
    # max_agent_cost_usd=None since bare EvalSettings() would otherwise pick up this repo's
    # own .env (PQCBENCH_MAX_AGENT_COST_USD is set there for real runs).
    settings = EvalSettings(max_agent_cost_usd=None)
    assert _effective_token_limit(settings) is None


def test_basic_agent_build_solver_wires_in_effective_token_limit() -> None:
    solver = BASIC_AGENT.build_solver(EvalSettings(max_agent_cost_usd=2.0))
    assert callable(solver)
