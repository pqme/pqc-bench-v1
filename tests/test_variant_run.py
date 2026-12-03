"""Running a component variant: the agent's sandbox starts from the parent's gold patch with
the component stubbed out, scoring applies the same two patches before the agent's, and a
variant only runs when it is named. Against a synthetic bench and a fake DockerClient."""

from __future__ import annotations

from pathlib import Path

import pytest
from inspect_ai.model import ChatMessageUser
from inspect_ai.util import SandboxEnvironmentSpec

from pqcbench.authoring.environments import load_environment
from pqcbench.authoring.validate import load_instance, load_instance_for_discovery
from pqcbench.authoring.variant import derive_variant
from pqcbench.docker.client import ExecResult
from pqcbench.authoring.validate import read_scope_paths
from pqcbench.inspect_task.dataset import (
    _read_dependency_patch,
    _read_dependency_reference,
    _read_provided_patches,
    _read_scope_paths,
)
from pqcbench.inspect_task.task import pqcbench
from pqcbench.scorer.patch_scorer import score_patch
from tests.docker_fakes import FakeDockerClient
from tests.docker_runner_fixtures import COLLECT_CMD, exec_cmds
from tests.variant_fixtures import GOLD, HOLE, finish_variant, write_parent

PARENT = "lib-1234abcd"
VARIANT = f"{PARENT}-x-keygen"

_MANIFEST = (
    "diff --git a/Cargo.toml b/Cargo.toml\n"
    "--- a/Cargo.toml\n"
    "+++ b/Cargo.toml\n"
    "@@ -1 +1,2 @@\n"
    " [package]\n"
    '+aws-lc-rs = "1"\n'
)


def _bench(tmp_path: Path, *, manifest: bool = False) -> Path:
    parent_dir = write_parent(tmp_path)
    if manifest:
        (parent_dir / "gold.patch").write_text(GOLD + _MANIFEST)
    variant_dir = derive_variant(tmp_path, PARENT, "keygen")
    finish_variant(variant_dir)
    return tmp_path


def _sandbox_dir(inspect_task, index: int = 0) -> Path:  # type: ignore[no-untyped-def]
    sandbox = inspect_task.dataset[index].sandbox
    assert isinstance(sandbox, SandboxEnvironmentSpec)
    return Path(str(sandbox.config)).parent


def test_a_default_run_leaves_variants_out(tmp_path: Path) -> None:
    bench = _bench(tmp_path)
    inspect_task = pqcbench(bench_root=bench, docker_client=FakeDockerClient())
    assert [sample.id for sample in inspect_task.dataset] == [PARENT]


def test_a_named_variant_runs_alone_or_next_to_its_parent(tmp_path: Path) -> None:
    bench = _bench(tmp_path)
    alone = pqcbench(paths=[VARIANT], bench_root=bench, docker_client=FakeDockerClient())
    both = pqcbench(paths=[PARENT, VARIANT], bench_root=bench, docker_client=FakeDockerClient())
    assert [sample.id for sample in alone.dataset] == [VARIANT]
    assert sorted(str(sample.id) for sample in both.dataset) == [PARENT, VARIANT]


def test_naming_only_an_unknown_id_still_fails(tmp_path: Path) -> None:
    bench = _bench(tmp_path)
    with pytest.raises(ValueError, match="matched none"):
        pqcbench(paths=["nope"], bench_root=bench, docker_client=FakeDockerClient())


def test_the_variants_sandbox_applies_the_parents_gold_then_the_hole(tmp_path: Path) -> None:
    bench = _bench(tmp_path)
    inspect_task = pqcbench(paths=[VARIANT], bench_root=bench, docker_client=FakeDockerClient())

    sandbox_dir = _sandbox_dir(inspect_task)
    dockerfile = (sandbox_dir / "Dockerfile").read_text()
    assert (sandbox_dir / "provided-1.patch").read_text() == GOLD
    assert (sandbox_dir / "provided-2.patch").read_text() == HOLE
    first = dockerfile.index("source=provided-1.patch")
    second = dockerfile.index("source=provided-2.patch")
    assert dockerfile.index("git checkout") < first < second < dockerfile.index("rm -rf .git")
    # Mounted, never COPYed: a COPY would leave the parent's gold patch in an image layer.
    assert "COPY provided" not in dockerfile
    assert "type=bind" in dockerfile
    assert "dependency.patch" not in dockerfile


def test_a_whole_migration_sandbox_has_no_provided_patches(tmp_path: Path) -> None:
    bench = _bench(tmp_path)
    inspect_task = pqcbench(paths=[PARENT], bench_root=bench, docker_client=FakeDockerClient())
    sandbox_dir = _sandbox_dir(inspect_task)
    assert "provided" not in (sandbox_dir / "Dockerfile").read_text()
    assert not list(sandbox_dir.glob("provided-*.patch"))


def test_the_variants_prompt_has_the_task_and_none_of_the_answer(tmp_path: Path) -> None:
    bench = _bench(tmp_path)
    inspect_task = pqcbench(paths=[VARIANT], bench_root=bench, docker_client=FakeDockerClient())

    (user,) = [m for m in inspect_task.dataset[0].input if isinstance(m, ChatMessageUser)]
    prompt = str(user.content)
    assert "`keygen` part" in prompt
    for secret in ("fn keygen() { real() }", "todo!()", "provided-1"):
        assert secret not in prompt


def test_the_variants_prompt_shows_the_parents_dependency_change_as_already_applied(
    tmp_path: Path,
) -> None:
    bench = _bench(tmp_path, manifest=True)
    inspect_task = pqcbench(paths=[VARIANT], bench_root=bench, docker_client=FakeDockerClient())

    (user,) = [m for m in inspect_task.dataset[0].input if isinstance(m, ChatMessageUser)]
    prompt = str(user.content)
    assert "DEPENDENCY CHANGE (already applied" in prompt
    assert 'aws-lc-rs = "1"' in prompt
    assert "fn keygen() { real() }" not in prompt  # only the manifest hunks, never source


def test_the_readers_hand_a_variant_provided_patches_and_no_separate_dependency_patch(
    tmp_path: Path,
) -> None:
    bench = _bench(tmp_path, manifest=True)
    variant = load_instance(bench / "instances" / VARIANT)
    parent = load_instance(bench / "instances" / PARENT)

    assert _read_provided_patches(bench, variant) == (GOLD + _MANIFEST, HOLE)
    assert _read_dependency_patch(bench, variant) == ""
    assert 'aws-lc-rs = "1"' in _read_dependency_reference(bench, variant)
    # a whole migration is unchanged
    assert _read_provided_patches(bench, parent) == ()
    assert 'aws-lc-rs = "1"' in _read_dependency_patch(bench, parent)
    assert _read_dependency_reference(bench, parent) == _read_dependency_patch(bench, parent)


_PASS_XML = (
    '<testsuite><testcase classname="t" name="t_keygen"/>'
    '<testcase classname="t" name="t_both"/>'
    '<testcase classname="t" name="t_encaps"/>'
    '<testcase classname="t" name="t_other"/></testsuite>'
)


def test_score_patch_applies_the_provided_patches_before_the_agents(tmp_path: Path) -> None:
    bench = _bench(tmp_path)
    variant = load_instance_for_discovery(bench / "instances" / VARIANT).model_copy(
        update={"fail_to_pass": ["t#t_keygen", "t#t_both"], "pass_to_pass": ["t#t_encaps"]}
    )
    client = FakeDockerClient()
    client.exec_responses[COLLECT_CMD] = ExecResult(0, _PASS_XML)
    agent_patch = (
        "diff --git a/src/kem.rs b/src/kem.rs\n--- a/src/kem.rs\n+++ b/src/kem.rs\n"
        "@@ -2 +2 @@\n-fn keygen() { todo!() }\n+fn keygen() { mine() }\n"
    )

    result = score_patch(
        variant,
        load_environment(bench / "instances" / VARIANT),
        client,
        agent_patch_text=agent_patch,
        test_patch_text="TEST",
        provided_patch_texts=(GOLD, HOLE),
    )

    applies = [cmd for cmd in exec_cmds(client) if cmd[:2] == ("git", "apply")]
    assert applies == [
        ("git", "apply", "__pqcbench_provided_1.patch"),
        ("git", "apply", "__pqcbench_provided_2.patch"),
        ("git", "apply", "__pqcbench_gold.patch"),  # the agent's patch
        ("git", "apply", "__pqcbench_test.patch"),
    ]
    written = {c[1][2]: c[1][3] for c in client.calls if c[0] == "put_text_file"}
    assert written["__pqcbench_provided_1.patch"] == GOLD
    assert written["__pqcbench_provided_2.patch"] == HOLE
    assert written["__pqcbench_gold.patch"] == agent_patch
    assert result.correct is True


def test_score_patch_discards_a_variant_agent_patch_that_touches_only_a_test(
    tmp_path: Path,
) -> None:
    bench = _bench(tmp_path)
    variant = load_instance_for_discovery(bench / "instances" / VARIANT)
    client = FakeDockerClient()
    cheat = "diff --git a/tests/kem.rs b/tests/kem.rs\n--- a/tests/kem.rs\n+++ b/tests/kem.rs\n"

    result = score_patch(
        variant,
        load_environment(bench / "instances" / VARIANT),
        client,
        agent_patch_text=cheat,
        test_patch_text="TEST",
        provided_patch_texts=(GOLD, HOLE),
    )

    assert result.rejection_reason == "empty_patch"
    assert [(c.path, c.change) for c in result.stripped_test_changes] == [
        ("tests/kem.rs", "modified")
    ]
    assert not exec_cmds(client)  # nothing left to score, so no Docker work


def test_a_variants_scope_is_the_files_its_hole_touches(tmp_path: Path) -> None:
    bench = _bench(tmp_path)
    variant = load_instance(bench / "instances" / VARIANT)
    parent = load_instance(bench / "instances" / PARENT)

    assert _read_scope_paths(bench, variant) == ("src/kem.rs",)
    assert read_scope_paths(variant, bench / "instances" / VARIANT) == ("src/kem.rs",)
    assert _read_scope_paths(bench, parent) is None  # a whole migration has no limit


def test_the_variants_prompt_lists_the_files_it_may_modify(tmp_path: Path) -> None:
    bench = _bench(tmp_path)
    variant_task = pqcbench(paths=[VARIANT], bench_root=bench, docker_client=FakeDockerClient())
    parent_task = pqcbench(paths=[PARENT], bench_root=bench, docker_client=FakeDockerClient())

    (user,) = [m for m in variant_task.dataset[0].input if isinstance(m, ChatMessageUser)]
    prompt = str(user.content)
    assert "SCOPE" in prompt and "- src/kem.rs" in prompt
    assert "rejected" in prompt and "add new files" in prompt
    (parent_user,) = [m for m in parent_task.dataset[0].input if isinstance(m, ChatMessageUser)]
    assert "SCOPE" not in str(parent_user.content)


def test_the_variants_scope_never_leaks_hole_content_into_the_prompt(tmp_path: Path) -> None:
    bench = _bench(tmp_path)
    task = pqcbench(paths=[VARIANT], bench_root=bench, docker_client=FakeDockerClient())
    (user,) = [m for m in task.dataset[0].input if isinstance(m, ChatMessageUser)]
    assert "todo!()" not in str(user.content) and "real()" not in str(user.content)


def test_pinned_settings_set_the_tasks_limits_not_the_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A campaign's pinned cap must reach the Task's cost_limit, not `.env`'s (a campaign
    pinning $5 once ran under `.env`'s $2)."""
    monkeypatch.setenv("PQCBENCH_MAX_AGENT_COST_USD", "2.0")
    bench = _bench(tmp_path)
    from_env = pqcbench(bench_root=bench, docker_client=FakeDockerClient())
    pinned = pqcbench(
        bench_root=bench,
        docker_client=FakeDockerClient(),
        pinned_settings={"max_agent_cost_usd": 5.0},
    )
    assert (from_env.cost_limit, pinned.cost_limit) == (2.0, 5.0)
    assert pinned.metadata is not None and pinned.metadata["max_agent_cost_usd"] == 5.0
