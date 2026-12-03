"""Scoring an agent's submitted patch against an instance's fail_to_pass/pass_to_pass
tests, in the isolated Docker harness. `patch_scorer.py` holds the pure, Inspect-AI-free
logic; `pqcbench.inspect_task` wraps it as an Inspect `@scorer`."""
