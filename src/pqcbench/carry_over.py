"""Carrying one campaign's agent run into another, rescored by the current scorer
(`pqcbench campaign carry-over`).

A result is the agent's trajectory (what it saw and did) plus the grade of the patch it
submitted. When only the grading has changed since a run, its saved patches can be scored
again by the current scorer instead of paying for the agent again — but only if nothing
that shaped the trajectory differs from what the destination campaign would run:

- **the agent side of the harness**: `AGENT_FACING_PATHS` are identical between the
  run's harness commit and the current one, except files a human reviewed and accepted
  (`accepted`, recorded with the reason in the new run file);
- **the model's configuration** in `models.yaml`;
- **the instances**: every discovery fingerprint the run recorded is the current one;
- **the pinned settings**: equal, except a per-instance budget the destination raises (or
  keeps), which no sample of the run reached. A budget the agent never reached never
  changed what it did: the prompt doesn't state it (`inspect_task.dataset`), only the
  limit stops a sample;
- every sample belongs to one of the destination's cells.

Instances left out with `--skip-instance` (e.g. re-measured since the run, to be run again
in the destination) are dropped from the carried run and its log before any check, and
named in the new run's `carried_over` block.

The new run file records the destination's harness revision (the scorer that graded it),
so `campaign_problems`' one-commit rule holds, and a `carried_over` block naming the
source campaign, run, harness revision and settings.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import yaml

# What the agent sees and does: the prompt and dataset, its sandbox, the agents and their
# tools, the Task (limits, solver), model configuration code, and the instances.
AGENT_FACING_PATHS: tuple[str, ...] = (
    "src/pqcbench/inspect_task/dataset.py",
    "src/pqcbench/inspect_task/task.py",
    "src/pqcbench/docker/sandbox.py",
    "src/pqcbench/docker/image.py",
    "src/pqcbench/eval",
    "src/pqcbench/models.py",
    "src/pqcbench/model_config.py",
    "model_config.override.yaml",
    "bench",
)

# A per-instance budget setting, and the Inspect limit name in `termination_reason`
# (`limit_exceeded:<name> ...`) a sample stopped by it records.
BUDGET_LIMITS: dict[str, str] = {
    "max_agent_cost_usd": "cost",
    "max_per_instance_tokens": "token",
    "max_agent_messages": "message",
}


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=True, check=True
    ).stdout


def agent_side_changes(repo: Path, from_commit: str, to_commit: str = "HEAD") -> list[str]:
    """Files under `AGENT_FACING_PATHS` that differ between the two commits."""
    out = _git(repo, "diff", "--name-only", from_commit, to_commit, "--", *AGENT_FACING_PATHS)
    return [line for line in out.splitlines() if line]


def model_entry(models_yaml_text: str, model_id: str) -> dict[str, Any] | None:
    """`model_id`'s entry in a `models.yaml` text, or None."""
    for entry in yaml.safe_load(models_yaml_text) or []:
        if isinstance(entry, dict) and entry.get("id") == model_id:
            return entry
    return None


def model_entry_changes(repo: Path, from_commit: str, model_ids: list[str]) -> list[str]:
    """The models whose `models.yaml` entry differs between `from_commit` and the tree."""
    before = _git(repo, "show", f"{from_commit}:models.yaml")
    now = (repo / "models.yaml").read_text()
    return [m for m in model_ids if model_entry(before, m) != model_entry(now, m)]


def _limit_reached(termination_reason: str | None, limit: str) -> bool:
    return (termination_reason or "").startswith(f"limit_exceeded:{limit}")


def settings_problems(
    pinned: dict[str, Any], recorded: dict[str, Any], terminations: list[str | None]
) -> list[str]:
    """Why a run with `recorded` settings and these per-sample `terminations` can't count
    under `pinned` (see the module docstring); empty when it can."""
    problems: list[str] = []
    for key, value in pinned.items():
        if key not in recorded or recorded[key] == value:
            continue
        if key not in BUDGET_LIMITS:
            problems.append(f"{key}={recorded[key]!r} (campaign: {value!r})")
            continue
        old = recorded[key]
        if old is None or (value is not None and value < old):
            problems.append(f"{key}={old!r} is more than the campaign's {value!r}")
            continue
        reached = sum(_limit_reached(t, BUDGET_LIMITS[key]) for t in terminations)
        if reached:
            problems.append(
                f"{key}: {reached} sample(s) stopped at the run's {old!r}, so a larger "
                f"budget ({value!r}) could have changed them"
            )
    return problems


def fingerprint_problems(
    recorded: dict[str, str | None], current: dict[str, str | None], instance_ids: list[str]
) -> list[str]:
    """Instances of the run whose recorded discovery fingerprint isn't the current one."""
    return [
        instance_id
        for instance_id in instance_ids
        if recorded.get(instance_id) is None
        or recorded.get(instance_id) != current.get(instance_id)
    ]


def unknown_skipped(skipped: list[str], instance_ids: list[str]) -> list[str]:
    """Instances named to leave out of a carried-over run (`--skip-instance`) that the run
    has no sample of: almost always a typo, which would otherwise carry the whole run."""
    present = set(instance_ids)
    return sorted({instance_id for instance_id in skipped if instance_id not in present})
