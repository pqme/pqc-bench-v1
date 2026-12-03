"""Unit tests for `pqcbench.inspect_task.task`: naming a run in the Inspect viewer, and
building the pqcbench Inspect Task itself against a synthetic bench_root and a fake
DockerClient — no real Docker/model calls needed."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from inspect_ai.model import ChatMessageSystem
from inspect_ai.util import SandboxEnvironmentSpec
from inspect_ai.viewer import TaskSamplesView

from pqcbench.inspect_task.task import _task_name, pqcbench
from pqcbench.schema import Instance, MigrationBucket
from tests.docker_fakes import FakeDockerClient

_SHA_A = "a" * 40
_SHA_B = "b" * 40


def _write_bench(bench_root: Path, *, instance_id: str = "some-id") -> None:
    instance_dir = bench_root / "instances" / instance_id
    instance_dir.mkdir(parents=True)
    (instance_dir / "environment.yaml").write_text(
        "id: java17-maven\n"
        "description: Java 17 + Maven\n"
        "base_image: maven:3.9-eclipse-temurin-17\n"
        "build_command: mvn -q install\n"
        "test_command: mvn -q test\n"
    )
    (instance_dir / "instance.json").write_text(
        json.dumps(
            {
                "id": instance_id,
                "repo_url": "https://github.com/o/r",
                "languages": ["java"],
                "base_commit": _SHA_A,
                "gold_commit": _SHA_B,
                "gold_patch_path": "gold.patch",
                "test_patch_path": "test.patch",
                "problem_statement": "Add ML-KEM support.",
                "bucket": "assisted",
                "expect_declined": False,
                "fail_to_pass": ["org.example.FooTest#testBar"],
                "pass_to_pass": [],
                "crypto_change": {"before": ["RSA"], "after": ["ML-KEM"]},
                "source_url": "https://github.com/o/r/commit/" + _SHA_B,
            }
        )
    )
    (instance_dir / "gold.patch").write_text("diff --git a/x b/x\n")
    (instance_dir / "test.patch").write_text("diff --git a/y b/y\n")


def _instance(
    id: str = "some-id",  # pylint: disable=redefined-builtin
) -> Instance:
    from pydantic import HttpUrl

    return Instance(
        id=id,
        repo_url=HttpUrl("https://github.com/o/r"),
        languages=["java"],
        base_commit=_SHA_A,
        gold_commit=_SHA_B,
        gold_patch_path="gold.patch",
        test_patch_path="test.patch",
        problem_statement="Add ML-KEM support.",
        bucket=MigrationBucket.ASSISTED,
        fail_to_pass=["x"],
    )


def test_task_name_defaults_to_just_the_agent_for_a_full_sweep() -> None:
    assert _task_name([_instance()], paths=None, agent_id="react") == "pqcbench-react"


def test_task_name_is_the_agent_and_instance_id_for_a_single_path() -> None:
    assert _task_name(
        [_instance(id="keycloak-akp-jwk")], paths=["keycloak-akp-jwk"], agent_id="react"
    ) == ("pqcbench-react-keycloak-akp-jwk")


def test_task_name_joins_a_few_instance_ids() -> None:
    instances = [_instance(id="b"), _instance(id="a")]
    assert _task_name(instances, paths=["a", "b"], agent_id="react") == "pqcbench-react-a-b"


def test_task_name_summarizes_many_instance_ids() -> None:
    instances = [_instance(id=str(i)) for i in range(5)]
    assert (
        _task_name(instances, paths=[str(i) for i in range(5)], agent_id="react")
        == "pqcbench-react-5-instances"
    )


def test_pqcbench_task_names_the_run_after_a_single_restricted_instance(tmp_path: Path) -> None:
    _write_bench(tmp_path)

    inspect_task = pqcbench(
        paths=["some-id"], bench_root=tmp_path, docker_client=FakeDockerClient()
    )

    assert inspect_task.name == "pqcbench-react-some-id"


def test_pqcbench_task_builds_one_sample_per_valid_instance(tmp_path: Path) -> None:
    _write_bench(tmp_path)

    inspect_task = pqcbench(bench_root=tmp_path, docker_client=FakeDockerClient())

    assert len(inspect_task.dataset) == 1
    sample = inspect_task.dataset[0]
    assert sample.id == "some-id"
    assert sample.metadata is not None
    assert sample.metadata["instance_id"] == "some-id"
    assert sample.description == "Add ML-KEM support."
    assert isinstance(sample.sandbox, SandboxEnvironmentSpec)
    assert sample.sandbox.type == "docker"
    system_message = next(m for m in sample.input if isinstance(m, ChatMessageSystem))
    assert "/workspace/repo" in str(system_message.content)
    assert "mvn -q install" in str(system_message.content)


def test_pqcbench_task_sandbox_dockerfile_references_repo(tmp_path: Path) -> None:
    _write_bench(tmp_path)

    inspect_task = pqcbench(bench_root=tmp_path, docker_client=FakeDockerClient())

    sandbox = inspect_task.dataset[0].sandbox
    assert isinstance(sandbox, SandboxEnvironmentSpec)
    # config must point at the compose.yaml (not the sibling Dockerfile, and not the
    # directory): Inspect auto-wraps a bare Dockerfile path with its own template that has
    # no `secrets:` support, silently discarding a compose.yaml written alongside it — see
    # docker/sandbox.py's render_agent_compose docstring. It also reads `config` directly
    # rather than ever falling back to directory-scanning, so a directory here would break
    # with IsADirectoryError.
    compose_path = Path(str(sandbox.config))
    assert compose_path.name == "compose.yaml"
    assert "github_token" in compose_path.read_text()
    dockerfile = (compose_path.parent / "Dockerfile").read_text()
    assert "git clone https://github.com/o/r repo" in dockerfile
    assert f"git checkout {_SHA_A}" in dockerfile


def test_pqcbench_task_filters_by_paths(tmp_path: Path) -> None:
    _write_bench(tmp_path, instance_id="instance-a")
    _write_bench(tmp_path, instance_id="instance-b")

    inspect_task = pqcbench(
        paths=["instance-a"], bench_root=tmp_path, docker_client=FakeDockerClient()
    )

    assert len(inspect_task.dataset) == 1
    assert inspect_task.dataset[0].id == "instance-a"


def test_pqcbench_task_defaults_cost_limit_to_unlimited(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # pydantic-settings reads PQCBENCH_MAX_AGENT_COST_USD from a relative ./.env file, not
    # just os.environ — deleting the env var alone doesn't hide a real .env (e.g. this
    # repo's own, which sets it as a local example value). chdir somewhere with no .env so
    # this "no override" test actually gets the built-in default.
    monkeypatch.delenv("PQCBENCH_MAX_AGENT_COST_USD", raising=False)
    monkeypatch.chdir(tmp_path)
    _write_bench(tmp_path)

    inspect_task = pqcbench(bench_root=tmp_path, docker_client=FakeDockerClient())

    assert inspect_task.cost_limit is None


def test_pqcbench_task_reads_cost_limit_from_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Task-level cost_limit requires every selected model to have registered cost data —
    # cli's run command populates that via pqcbench.model_config before calling
    # inspect_eval; see that module's docstring.
    monkeypatch.setenv("PQCBENCH_MAX_AGENT_COST_USD", "2.5")
    _write_bench(tmp_path)

    inspect_task = pqcbench(bench_root=tmp_path, docker_client=FakeDockerClient())

    assert inspect_task.cost_limit == 2.5


def test_pqcbench_task_sets_max_tool_output_on_task_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Must be on the Task's config, not the model's: Inspect truncates tool output against
    # the active (Task-level) generate config, and react() never consults the model's own.
    monkeypatch.setenv("PQCBENCH_MAX_TOOL_OUTPUT_BYTES", "2048")
    _write_bench(tmp_path)

    inspect_task = pqcbench(bench_root=tmp_path, docker_client=FakeDockerClient())

    assert inspect_task.config.max_tool_output == 2048


def test_pqcbench_task_viewer_surfaces_score_columns(tmp_path: Path) -> None:
    # Only Score.value entries (not Score.metadata) can become Sample List columns in
    # Inspect's log viewer — see scoring.py's docstring. Check the wiring actually points
    # at the scorer's real registered name and a representative sample of the dict keys
    # scoring.patch_scorer puts in Score.value.
    _write_bench(tmp_path)

    inspect_task = pqcbench(bench_root=tmp_path, docker_client=FakeDockerClient())

    assert inspect_task.viewer is not None
    view = inspect_task.viewer.task_samples_view
    assert isinstance(view, TaskSamplesView)
    assert view.columns is not None
    column_ids = {column.id for column in view.columns}
    for key in ["correct", "fail_to_pass", "total_cost_usd", "tokens_pct_of_budget", "agent"]:
        assert f"score__patch_scorer__{key}" in column_ids


def test_pqcbench_task_metadata_surfaces_budget_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Task-level metadata is what Inspect's log viewer Info panel shows for the whole run —
    # unlike cost_limit/token_limit/message_limit, there's no dedicated Inspect field for
    # "what were the configured budgets", so this is stamped in by hand.
    monkeypatch.setenv("PQCBENCH_MAX_AGENT_COST_USD", "2.5")
    monkeypatch.setenv("PQCBENCH_MAX_RUN_TOKENS", "100000")
    _write_bench(tmp_path)

    inspect_task = pqcbench(bench_root=tmp_path, docker_client=FakeDockerClient())

    assert inspect_task.metadata == {
        "max_agent_messages": None,
        "max_per_instance_tokens": None,
        "max_agent_cost_usd": 2.5,
        "max_run_tokens": 100000,
        "max_run_cost_usd": None,
        "campaign": None,
    }


def test_pqcbench_task_metadata_names_its_campaign(tmp_path: Path) -> None:
    _write_bench(tmp_path)

    inspect_task = pqcbench(bench_root=tmp_path, docker_client=FakeDockerClient(), campaign="camp")

    assert inspect_task.metadata is not None
    assert inspect_task.metadata["campaign"] == "camp"


def test_pqcbench_task_accepts_explicit_patches_dir(tmp_path: Path) -> None:
    _write_bench(tmp_path)
    patches_dir = tmp_path / "custom-patches"

    inspect_task = pqcbench(
        bench_root=tmp_path, docker_client=FakeDockerClient(), patches_dir=patches_dir
    )

    assert len(inspect_task.dataset) == 1
    # Constructing the task must not itself create the directory (nothing to write yet) —
    # only an actual scored sample does, via _write_agent_patch.
    assert not patches_dir.exists()


def test_pqcbench_task_ignores_draft_instances(tmp_path: Path) -> None:
    _write_bench(tmp_path, instance_id="frozen")
    draft_dir = tmp_path / "instances" / "draft"
    draft_dir.mkdir(parents=True)
    (draft_dir / "instance.json").write_text(
        json.dumps({"id": "draft", "_todo": ["environment", "bucket"]})
    )

    inspect_task = pqcbench(bench_root=tmp_path, docker_client=FakeDockerClient())

    assert len(inspect_task.dataset) == 1
    assert inspect_task.dataset[0].id == "frozen"
