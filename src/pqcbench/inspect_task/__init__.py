"""Wires the pqc-bench instance/harness pipeline into Inspect AI.

Dataset construction (from `bench/instances/`, `dataset.py`), agent sandboxing
(`docker/sandbox.py`), and scoring (`scorer/patch_scorer.py`, wrapped as an Inspect
`@scorer` in `scoring.py`) are unchanged from the rest of the package — this package only
adapts that pipeline to Inspect's dataset/solver/scorer model, so that model calling, the
agentic tool-call loop, and (model x task) orchestration come from Inspect AI instead of a
hand-rolled client (same split of responsibility as the sibling `quantum-lean-eval` repo's
`qlean_eval.inspect_task`).

Which agent scaffolding runs (the tool-call loop itself — ReAct, or any future addition) is
a pluggable `eval.agents.AgentConfig`, not hardcoded here: `task.pqcbench` below takes an
`agent` parameter and calls `agent.build_solver(settings)` for the actual `Solver`. This
package stays the same regardless of which agent is selected — see `eval/agents.py`'s
module docstring for how to add one without touching an existing agent's code path.

See `task.py`'s own docstring for the sandbox/scoring separation this package enforces."""

from __future__ import annotations

from .scoring import patch_scorer
from .task import pqcbench

__all__ = ["pqcbench", "patch_scorer"]
