"""`carry_over`: when another campaign's run may be rescored into this one."""

from __future__ import annotations

from pqcbench.carry_over import (
    fingerprint_problems,
    model_entry,
    settings_problems,
    unknown_skipped,
)

PINNED = {"temperature": 0.0, "max_agent_cost_usd": 5.0, "max_agent_messages": None}


def test_equal_settings_carry_over() -> None:
    assert not settings_problems(PINNED, dict(PINNED), ["completed"])


def test_a_raised_budget_no_sample_reached_carries_over() -> None:
    recorded = {**PINNED, "max_agent_cost_usd": 2.0}
    assert not settings_problems(PINNED, recorded, ["completed", None])


def test_a_raised_budget_a_sample_reached_does_not() -> None:
    recorded = {**PINNED, "max_agent_cost_usd": 2.0}
    (problem,) = settings_problems(PINNED, recorded, ["limit_exceeded:cost (2.0)"])
    assert "1 sample(s) stopped" in problem


def test_a_lowered_or_newly_imposed_budget_does_not() -> None:
    assert settings_problems(PINNED, {**PINNED, "max_agent_cost_usd": 9.0}, [])
    assert settings_problems({**PINNED, "max_agent_messages": 50}, PINNED, [])


def test_any_other_setting_must_be_equal() -> None:
    assert settings_problems(PINNED, {**PINNED, "temperature": 0.7}, [])


def test_every_instance_must_still_have_its_recorded_fingerprint() -> None:
    current: dict[str, str | None] = {"a": "1", "b": "2"}
    assert fingerprint_problems({"a": "1", "b": "old"}, current, ["a", "b"]) == ["b"]
    assert fingerprint_problems({}, current, ["a"]) == ["a"]


def test_model_entries_are_compared_per_model() -> None:
    text = "- id: z-ai/glm-5.3-flash\n- id: openai/x\n  temperature: 1.0\n"
    assert model_entry(text, "openai/x") == {"id": "openai/x", "temperature": 1.0}
    assert model_entry(text, "missing") is None


def test_skipping_an_instance_the_run_has_is_fine() -> None:
    assert not unknown_skipped(["a"], ["a", "b"])


def test_skipping_an_instance_the_run_lacks_is_reported() -> None:
    assert unknown_skipped(["a", "typo"], ["a", "b"]) == ["typo"]
