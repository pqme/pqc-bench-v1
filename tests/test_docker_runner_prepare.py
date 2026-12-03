"""Unit tests for `prepare_instance` (clone/checkout/patch/build, the cached-checkout-image
optimization, and opt-in docker-in-docker setup) against a fake DockerClient. See
`test_docker_runner_run_tests.py` for the separate, network-disabled test-execution phase."""

from __future__ import annotations

import pytest

from pqcbench.docker.client import ExecResult
from pqcbench.docker.image import dind_volume_name
from pqcbench.docker.runner import HarnessStepError, prepare_instance
from tests.docker_fakes import FakeDockerClient
from tests.docker_runner_fixtures import (
    SHA_A,
    exec_cmds,
    make_dind_env,
    make_env,
    make_instance,
    run_container_calls,
)


def test_prepare_instance_clones_checks_out_applies_and_builds() -> None:
    client = FakeDockerClient()

    tag = prepare_instance(
        make_instance(),
        make_env(),
        client,
        gold_patch_text=None,
        test_patch_text="TESTPATCH",
        image_tag="img:1",
    )

    assert tag == "img:1"
    cmds = exec_cmds(client)
    assert ("git", "clone", "https://github.com/keycloak/keycloak", "repo") in cmds
    assert ("git", "checkout", SHA_A) in cmds
    assert ("git", "apply", "__pqcbench_test.patch") in cmds
    assert ("sh", "-c", "mvn -q -DskipTests install") in cmds
    assert ("git", "apply", "__pqcbench_gold.patch") not in cmds

    # Two commits: the cached base-checkout image (built once, see
    # test_prepare_instance_reuses_cached_checkout_across_calls) and this call's own final
    # image, on top of it.
    commit_calls = [call for call in client.calls if call[0] == "commit"]
    assert len(commit_calls) == 2
    assert commit_calls[-1][1][1] == "img:1"
    assert len([call for call in client.calls if call[0] == "remove_container"]) == 2


def test_prepare_instance_applies_gold_patch_when_given() -> None:
    client = FakeDockerClient()

    prepare_instance(
        make_instance(),
        make_env(),
        client,
        gold_patch_text="GOLD",
        test_patch_text="TEST",
        image_tag="img:2",
    )

    assert ("git", "apply", "__pqcbench_gold.patch") in exec_cmds(client)


def test_prepare_instance_skips_build_when_no_build_command() -> None:
    client = FakeDockerClient()

    prepare_instance(
        make_instance(),
        make_env(build_command=None),
        client,
        gold_patch_text=None,
        test_patch_text="TEST",
        image_tag="img:3",
    )

    # The build step is skipped, but the test-dependency warm-up run still happens.
    assert exec_cmds(client).count(("sh", "-c", "mvn -q test")) == 1


def test_prepare_instance_warms_test_dependency_cache() -> None:
    client = FakeDockerClient()

    prepare_instance(
        make_instance(),
        make_env(),
        client,
        gold_patch_text=None,
        test_patch_text="TEST",
        image_tag="img:5",
    )

    cmds = exec_cmds(client)
    build_index = cmds.index(("sh", "-c", "mvn -q -DskipTests install"))
    warmup_index = cmds.index(("sh", "-c", "mvn -q test"))
    commit_calls = [call for call in client.calls if call[0] == "commit"]
    assert build_index < warmup_index
    assert len(commit_calls) == 2


def test_prepare_instance_raises_on_failed_step_and_still_removes_container() -> None:
    client = FakeDockerClient()
    client.exec_responses[("git", "clone", "https://github.com/keycloak/keycloak", "repo")] = (
        ExecResult(1, "boom")
    )

    with pytest.raises(RuntimeError, match="clone failed"):
        prepare_instance(
            make_instance(),
            make_env(),
            client,
            gold_patch_text=None,
            test_patch_text="TEST",
            image_tag="img:4",
        )

    assert len([call for call in client.calls if call[0] == "remove_container"]) == 1


def test_prepare_instance_reuses_cached_checkout_across_calls() -> None:
    client = FakeDockerClient()

    prepare_instance(
        make_instance(),
        make_env(),
        client,
        gold_patch_text=None,
        test_patch_text="TEST",
        image_tag="img:a",
    )
    prepare_instance(
        make_instance(),
        make_env(),
        client,
        gold_patch_text="GOLD",
        test_patch_text="TEST",
        image_tag="img:b",
    )

    # Only the first call actually clones/checks out; the second reuses the cached image.
    assert (
        exec_cmds(client).count(("git", "clone", "https://github.com/keycloak/keycloak", "repo"))
        == 1
    )
    assert exec_cmds(client).count(("git", "checkout", SHA_A)) == 1
    # One commit for the shared checkout image, plus one final image per call.
    assert len([call for call in client.calls if call[0] == "commit"]) == 3


def test_prepare_instance_raises_on_failed_checkout_and_removes_only_that_container() -> None:
    client = FakeDockerClient()
    client.exec_responses[("git", "checkout", SHA_A)] = ExecResult(1, "no such commit")

    with pytest.raises(RuntimeError, match="checkout failed"):
        prepare_instance(
            make_instance(),
            make_env(),
            client,
            gold_patch_text=None,
            test_patch_text="TEST",
            image_tag="img:c",
        )

    assert len([call for call in client.calls if call[0] == "remove_container"]) == 1
    assert len([call for call in client.calls if call[0] == "commit"]) == 0


def test_prepare_instance_keeps_network_enabled_through_checkout_and_build() -> None:
    """The checkout-cache container (clone) and the build container (patch/build/warm-up)
    both need network — only run_tests()'s separate container disables it. Pins the
    two-stage network/no-network split so the checkout-caching refactor can't silently
    collapse it back into one container or flip a flag."""
    client = FakeDockerClient()

    prepare_instance(
        make_instance(),
        make_env(),
        client,
        gold_patch_text=None,
        test_patch_text="TEST",
        image_tag="img:net",
    )

    run_calls = [call for call in client.calls if call[0] == "run_container"]
    assert len(run_calls) == 2
    assert all(call[1][1] is False for call in run_calls)  # network_disabled=False, both


def test_prepare_instance_never_bakes_a_build_into_the_shared_checkout_image() -> None:
    """The cached checkout image must contain nothing beyond clone+checkout — no build, no
    dependency resolution — so a gold_patch that bumps a package version resolves that
    version in its own build step, never inherited from (or fighting with) some other
    checkpoint's build baked into the shared cache."""
    client = FakeDockerClient()

    prepare_instance(
        make_instance(),
        make_env(),
        client,
        gold_patch_text=None,
        test_patch_text="TEST",
        image_tag="img:base",
    )

    checkout_commit = next(call for call in client.calls if call[0] == "commit")
    checkout_container = checkout_commit[1][0]
    cmds_before_checkout_commit = []
    for call in client.calls:
        if call == checkout_commit:
            break
        if call[0] == "exec_run" and call[1][0] == checkout_container:
            cmds_before_checkout_commit.append(call[1][1])
    assert cmds_before_checkout_commit == [
        ("git", "clone", "https://github.com/keycloak/keycloak", "repo"),
        ("git", "checkout", SHA_A),
    ]


def test_prepare_instance_skips_dind_setup_by_default() -> None:
    """Regression guard: a non-docker_in_docker env (the common case, every existing
    environment) must never create a volume, request a privileged container, or start
    dockerd — this is opt-in only."""
    client = FakeDockerClient()

    prepare_instance(
        make_instance(),
        make_env(),
        client,
        gold_patch_text=None,
        test_patch_text="TEST",
        image_tag="img:x",
    )

    assert not any(call[0] in ("volume_exists", "create_volume") for call in client.calls)
    assert all(not call[2] and call[3] is None for call in run_container_calls(client))
    assert not any("dockerd" in cmd[-1] for cmd in exec_cmds(client) if cmd and cmd[0] == "sh")


def test_prepare_instance_creates_dind_volume_and_starts_dockerd() -> None:
    instance = make_instance()
    env = make_dind_env()
    client = FakeDockerClient()

    prepare_instance(
        instance, env, client, gold_patch_text=None, test_patch_text="TEST", image_tag="img:dind"
    )

    volume_name = dind_volume_name(instance, env)
    assert ("create_volume", (volume_name,)) in client.calls
    run_calls = run_container_calls(client)
    # The checkout-cache container never needs Docker (it only clones/checks out); only the
    # build/warm-up container does.
    assert not run_calls[0][2]
    assert run_calls[1][2] is True  # privileged
    assert run_calls[1][3] == {volume_name: "/var/lib/docker"}
    assert any(cmd[0] == "sh" and "dockerd" in cmd[-1] for cmd in exec_cmds(client))


def test_prepare_instance_reuses_existing_dind_volume() -> None:
    instance = make_instance()
    env = make_dind_env()
    client = FakeDockerClient(existing_volumes={dind_volume_name(instance, env)})

    prepare_instance(
        instance, env, client, gold_patch_text=None, test_patch_text="TEST", image_tag="img:dind2"
    )

    assert not any(call[0] == "create_volume" for call in client.calls)


def test_prepare_instance_applies_dependency_patch_before_gold_and_test() -> None:
    client = FakeDockerClient()

    prepare_instance(
        make_instance(),
        make_env(),
        client,
        gold_patch_text="GOLD",
        test_patch_text="TESTPATCH",
        image_tag="img:dep",
        dependency_patch_text="DEP",
    )

    cmds = exec_cmds(client)
    assert ("git", "apply", "__pqcbench_dependency.patch") in cmds
    assert cmds.index(("git", "apply", "__pqcbench_dependency.patch")) < cmds.index(
        ("git", "apply", "__pqcbench_gold.patch")
    )
    assert cmds.index(("git", "apply", "__pqcbench_gold.patch")) < cmds.index(
        ("git", "apply", "__pqcbench_test.patch")
    )


def test_prepare_instance_skips_dependency_patch_when_empty() -> None:
    client = FakeDockerClient()

    prepare_instance(
        make_instance(),
        make_env(),
        client,
        gold_patch_text=None,
        test_patch_text="TESTPATCH",
        image_tag="img:nodep",
    )

    assert ("git", "apply", "__pqcbench_dependency.patch") not in exec_cmds(client)


def test_prepare_instance_applies_each_provided_patch_in_order_before_gold_and_test() -> None:
    client = FakeDockerClient()

    prepare_instance(
        make_instance(),
        make_env(),
        client,
        gold_patch_text="AGENT",
        test_patch_text="TEST",
        image_tag="img:provided",
        provided_patch_texts=("PARENT-GOLD", "HOLE"),
    )

    applies = [cmd for cmd in exec_cmds(client) if cmd[:2] == ("git", "apply")]
    assert applies == [
        ("git", "apply", "__pqcbench_provided_1.patch"),
        ("git", "apply", "__pqcbench_provided_2.patch"),
        ("git", "apply", "__pqcbench_gold.patch"),
        ("git", "apply", "__pqcbench_test.patch"),
    ]
    written = {call[1][2]: call[1][3] for call in client.calls if call[0] == "put_text_file"}
    assert written["__pqcbench_provided_1.patch"] == "PARENT-GOLD"
    assert written["__pqcbench_provided_2.patch"] == "HOLE"


def test_prepare_instance_applies_provided_patches_after_the_dependency_patch() -> None:
    client = FakeDockerClient()

    prepare_instance(
        make_instance(),
        make_env(),
        client,
        gold_patch_text=None,
        test_patch_text="TEST",
        image_tag="img:provided-dep",
        dependency_patch_text="DEP",
        provided_patch_texts=("PARENT-GOLD",),
    )

    cmds = exec_cmds(client)
    assert cmds.index(("git", "apply", "__pqcbench_dependency.patch")) < cmds.index(
        ("git", "apply", "__pqcbench_provided_1.patch")
    )


def test_prepare_instance_applies_no_provided_patch_by_default() -> None:
    client = FakeDockerClient()
    prepare_instance(
        make_instance(),
        make_env(),
        client,
        gold_patch_text=None,
        test_patch_text="TEST",
        image_tag="img:none",
    )
    assert not [cmd for cmd in exec_cmds(client) if "provided" in " ".join(cmd)]


def test_prepare_instance_names_the_failing_provided_patch_step() -> None:
    client = FakeDockerClient()
    client.exec_responses[("git", "apply", "__pqcbench_provided_2.patch")] = ExecResult(
        1, "does not apply"
    )

    with pytest.raises(HarnessStepError) as excinfo:
        prepare_instance(
            make_instance(),
            make_env(),
            client,
            gold_patch_text=None,
            test_patch_text="TEST",
            image_tag="img:bad-hole",
            provided_patch_texts=("PARENT-GOLD", "HOLE"),
        )

    assert excinfo.value.step == "apply provided_patch 2"
    assert len([call for call in client.calls if call[0] == "remove_container"]) == 2


def test_prepare_instance_warms_up_with_warmup_command_when_set() -> None:
    client = FakeDockerClient()
    env = make_env().model_copy(update={"warmup_command": "mvn -q test -Dtest=NoSuchTest"})

    prepare_instance(
        make_instance(),
        env,
        client,
        gold_patch_text=None,
        test_patch_text="TEST",
        image_tag="img:6",
    )

    cmds = exec_cmds(client)
    assert ("sh", "-c", "mvn -q test -Dtest=NoSuchTest") in cmds
    assert ("sh", "-c", "mvn -q test") not in cmds
