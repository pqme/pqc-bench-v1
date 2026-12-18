"""Unit tests for pushing/pulling images to/from a registry (docker/registry.py)."""

from pathlib import Path

import pytest

from pqcbench.config import AuthoringSettings
from pqcbench.docker.registry import (
    GHCR_HOST,
    pull_image_if_available,
    push_image,
    registry_tag,
    remote_tag_exists,
    resolve_default_namespace,
    try_pull_before_build,
)
from tests.docker_fakes import FakeDockerClient


def _isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PQCBENCH_USE_REGISTRY_CACHE", raising=False)
    monkeypatch.delenv("PQCBENCH_GITHUB_ORG", raising=False)
    monkeypatch.chdir(tmp_path)


def test_registry_tag_rewrites_under_namespace() -> None:
    assert (
        registry_tag("pqcbench-env-keycloak:abc123", "pqme")
        == f"{GHCR_HOST}/pqme/pqc-bench-v1:env-keycloak-abc123"
    )


def test_registry_tag_puts_checkout_images_in_the_same_package() -> None:
    assert (
        registry_tag("pqcbench-checkout-keycloak-df76eea1:def456", "pqme", package="pkg")
        == f"{GHCR_HOST}/pqme/pkg:checkout-keycloak-df76eea1-def456"
    )


def test_registry_tag_package_comes_from_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _isolated(tmp_path, monkeypatch)
    monkeypatch.setenv("PQCBENCH_REGISTRY_PACKAGE", "other")
    assert registry_tag("pqcbench-env-a:1", "pqme") == f"{GHCR_HOST}/pqme/other:env-a-1"


def test_push_image_tags_then_pushes_when_missing_remotely() -> None:
    client = FakeDockerClient(existing_images={"pqcbench-env-keycloak:abc123"})
    remote_tag, pushed = push_image(client, "pqcbench-env-keycloak:abc123", "pqme")
    assert pushed
    assert remote_tag == f"{GHCR_HOST}/pqme/pqc-bench-v1:env-keycloak-abc123"
    assert remote_tag in client.remote_images
    assert remote_tag in client.existing_images


def test_push_image_skips_when_already_up_to_date() -> None:
    remote = f"{GHCR_HOST}/pqme/pqc-bench-v1:env-keycloak-abc123"
    client = FakeDockerClient(
        existing_images={"pqcbench-env-keycloak:abc123"}, remote_images={remote}
    )
    remote_tag, pushed = push_image(client, "pqcbench-env-keycloak:abc123", "pqme")
    assert not pushed
    assert remote_tag == remote
    assert not [call for call in client.calls if call[0] == "push_image"]


def test_push_image_updates_latest_alias_when_pushed() -> None:
    client = FakeDockerClient(existing_images={"pqcbench-env-keycloak:abc123"})
    push_image(client, "pqcbench-env-keycloak:abc123", "pqme")
    latest = f"{GHCR_HOST}/pqme/pqc-bench-v1:env-keycloak-latest"
    assert latest in client.remote_images


def test_push_image_skips_latest_alias_when_not_pushed() -> None:
    remote = f"{GHCR_HOST}/pqme/pqc-bench-v1:env-keycloak-abc123"
    client = FakeDockerClient(
        existing_images={"pqcbench-env-keycloak:abc123"}, remote_images={remote}
    )
    push_image(client, "pqcbench-env-keycloak:abc123", "pqme")
    latest = f"{GHCR_HOST}/pqme/pqc-bench-v1:env-keycloak-latest"
    assert latest not in client.remote_images


def test_push_image_update_latest_false_skips_alias() -> None:
    client = FakeDockerClient(existing_images={"pqcbench-env-keycloak:abc123"})
    push_image(client, "pqcbench-env-keycloak:abc123", "pqme", update_latest=False)
    latest = f"{GHCR_HOST}/pqme/pqc-bench-v1:env-keycloak-latest"
    assert latest not in client.remote_images


def test_remote_tag_exists() -> None:
    remote = f"{GHCR_HOST}/pqme/pqc-bench-v1:env-keycloak-abc123"
    client = FakeDockerClient(remote_images={remote})
    assert remote_tag_exists(client, "pqcbench-env-keycloak:abc123", "pqme")
    assert not remote_tag_exists(client, "pqcbench-env-keycloak:def456", "pqme")


def test_pull_image_if_available_hit_retags_locally() -> None:
    remote_tag = f"{GHCR_HOST}/pqme/pqc-bench-v1:env-keycloak-abc123"
    client = FakeDockerClient(remote_images={remote_tag})
    found = pull_image_if_available(client, "pqcbench-env-keycloak:abc123", "pqme")
    assert found
    assert "pqcbench-env-keycloak:abc123" in client.existing_images


def test_pull_image_if_available_miss_returns_false() -> None:
    client = FakeDockerClient()
    found = pull_image_if_available(client, "pqcbench-env-keycloak:abc123", "pqme")
    assert not found
    assert "pqcbench-env-keycloak:abc123" not in client.existing_images


def test_pull_image_if_available_already_local_skips_network() -> None:
    client = FakeDockerClient(existing_images={"pqcbench-env-keycloak:abc123"})
    found = pull_image_if_available(client, "pqcbench-env-keycloak:abc123", "pqme")
    assert found
    assert not [call for call in client.calls if call[0] == "pull_image"]


def test_resolve_default_namespace_off_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _isolated(tmp_path, monkeypatch)
    assert resolve_default_namespace() is None


def test_resolve_default_namespace_uses_github_org_when_enabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _isolated(tmp_path, monkeypatch)
    monkeypatch.setenv("PQCBENCH_USE_REGISTRY_CACHE", "true")
    monkeypatch.setenv("PQCBENCH_GITHUB_ORG", "someorg")
    assert resolve_default_namespace() == "someorg"
    assert AuthoringSettings().use_registry_cache


def test_try_pull_before_build_uses_explicit_namespace_over_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _isolated(tmp_path, monkeypatch)
    remote = f"{GHCR_HOST}/explicit-ns/pqc-bench-v1:env-keycloak-abc123"
    client = FakeDockerClient(remote_images={remote})
    assert try_pull_before_build(client, "pqcbench-env-keycloak:abc123", "explicit-ns")
    assert "pqcbench-env-keycloak:abc123" in client.existing_images


def test_try_pull_before_build_returns_false_with_no_namespace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _isolated(tmp_path, monkeypatch)
    client = FakeDockerClient()
    assert not try_pull_before_build(client, "pqcbench-env-keycloak:abc123", None)
    assert not client.calls
