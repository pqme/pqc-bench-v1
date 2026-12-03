"""Positive and negative controls through the exact scoring path (`score_patch`).

Before a campaign is frozen, every instance's reference solution must be scored correct
and the code the agent starts from must be scored incorrect, by the same code that will
score the agents (`pqcbench check-controls`):

- **reference**: the gold patch as a submission (without its dependency-manifest hunks,
  which the harness pre-applies itself, as for an agent); for a component variant, its own
  solution (the reversed hole). Expected: correct.
- **starting code**: no submission at all, only the held-out tests on the tree the agent
  started from (`score_patch(starting_code_control=True)`). Expected: no fail_to_pass test
  passes, whether they fail, are absent, or can't apply or compile without the migration
  (`test_patch_apply_failed`, `build_failed`).

Discovery measured `fail_to_pass`/`pass_to_pass` along a different path (one
network-enabled container, `prepare_instance(offline_patch=False)`); these controls show
the scoring path reproduces that measurement.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from pqcbench.authoring.diff_split import file_path_of_block, is_dependency_path, split_diff_files
from pqcbench.docker.client import DockerClient
from pqcbench.inspect_task.scoring import scoring_inputs
from pqcbench.schema import Environment, Instance
from pqcbench.scorer.patch_scorer import ScoreResult, score_patch

ControlKind = Literal["reference", "starting_code"]


class ControlResult(BaseModel):
    """One control's outcome. `ok` is whether it came out as expected."""

    model_config = ConfigDict(extra="forbid")

    instance_id: str
    control: ControlKind
    ok: bool
    correct: bool
    rejection_reason: str | None
    fail_to_pass: str
    pass_to_pass: str
    fail_to_pass_failed: int | None
    fail_to_pass_absent: int | None
    pass_to_pass_failed: int | None
    pass_to_pass_absent: int | None
    explanation: str


def reference_submission(instance: Instance, gold_patch_text: str) -> str:
    """`gold_patch_text` as an agent would submit it: without the dependency-file sections,
    which the scorer applies itself and rejects in a submission."""
    if instance.parent_id is not None:
        return gold_patch_text  # a variant's solution never touches a dependency file
    return "".join(
        block
        for block in split_diff_files(gold_patch_text)
        if not is_dependency_path(file_path_of_block(block), instance.dependency_paths)
    )


def control_ok(control: ControlKind, result: ScoreResult) -> bool:
    """Whether `result` is what `control` should produce (see the module docstring)."""
    if control == "reference":
        return result.correct
    # Any outcome in which no fail_to_pass test passes, including held-out tests that can't
    # apply or compile without the migration (test_patch_apply_failed, build_failed).
    return not result.correct and result.fail_to_pass_passed == 0


def _summary(instance: Instance, control: ControlKind, result: ScoreResult) -> ControlResult:
    return ControlResult(
        instance_id=instance.id,
        control=control,
        ok=control_ok(control, result),
        correct=result.correct,
        rejection_reason=result.rejection_reason,
        fail_to_pass=f"{result.fail_to_pass_passed}/{result.fail_to_pass_total}",
        pass_to_pass=f"{result.pass_to_pass_passed}/{result.pass_to_pass_total}",
        fail_to_pass_failed=result.fail_to_pass_failed,
        fail_to_pass_absent=result.fail_to_pass_absent,
        pass_to_pass_failed=result.pass_to_pass_failed,
        pass_to_pass_absent=result.pass_to_pass_absent,
        explanation=result.explanation[:2000],
    )


def run_control(  # pylint: disable=too-many-arguments
    instance: Instance,
    env: Environment,
    client: DockerClient,
    bench_root: Path,
    control: ControlKind,
    *,
    github_token: str | None = None,
) -> ControlResult:
    """Score one control for `instance` through `score_patch`, as an agent's run would be."""
    instance_dir = bench_root / "instances" / instance.id
    if control == "reference":
        submission = reference_submission(
            instance, (instance_dir / instance.gold_patch_path).read_text()
        )
    else:
        submission = ""
    result = score_patch(
        instance,
        env,
        client,
        agent_patch_text=submission,
        github_token=github_token,
        **scoring_inputs(bench_root, instance),
        starting_code_control=control == "starting_code",
    )
    return _summary(instance, control, result)
