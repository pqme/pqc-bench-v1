"""Unit tests for Environment image tagging/caching."""

from pydantic import HttpUrl

from pqcbench.docker.image import (
    base_checkout_image_tag,
    ensure_env_image,
    env_image_tag,
    render_dockerfile,
)
from pqcbench.docker.registry import registry_tag
from pqcbench.schema import Environment, Instance, MigrationBucket
from tests.docker_fakes import FakeDockerClient

_SHA_A = "a" * 40
_SHA_B = "b" * 40


def _env(
    *,
    setup_commands: list[str] | None = None,
    build_command: str | None = "mvn install",
) -> Environment:
    return Environment(
        id="java17-maven",
        description="Java 17 + Maven",
        base_image="maven:3.9-eclipse-temurin-17",
        setup_commands=["apt-get update"] if setup_commands is None else setup_commands,
        build_command=build_command,
        test_command="mvn test",
    )


def test_env_image_tag_is_deterministic() -> None:
    assert env_image_tag(_env()) == env_image_tag(_env())


def test_env_image_tag_changes_with_spec() -> None:
    assert env_image_tag(_env()) != env_image_tag(_env(build_command="mvn -q install"))


def test_env_image_tag_ignores_non_functional_fields() -> None:
    # description/tags are purely organizational/human-readable metadata — a docs pass
    # rewording a description must not force an unnecessary image rebuild/re-push (see
    # schema.FUNCTIONAL_ENVIRONMENT_FIELDS's docstring for the discovery_fingerprint
    # incident this exact same helper already guards against). `id` is deliberately
    # excluded from this check: it's part of the tag's own repository name for human
    # readability (see this module's docstring), so it's expected to change the tag string
    # even though it's not part of the content hash.
    reworded = _env().model_copy(
        update={
            "description": "a completely different, much longer description of this env",
            "tags": ["some", "new", "tags"],
        }
    )
    assert env_image_tag(_env()) == env_image_tag(reworded)


def test_render_dockerfile() -> None:
    dockerfile = render_dockerfile(_env())
    lines = dockerfile.splitlines()
    assert lines[0] == "FROM maven:3.9-eclipse-temurin-17"
    assert "WORKDIR /workspace" in dockerfile
    assert "RUN apt-get update" in dockerfile


def test_render_dockerfile_no_setup_commands() -> None:
    dockerfile = render_dockerfile(_env(setup_commands=[]))
    assert "RUN" not in dockerfile


def test_ensure_env_image_builds_when_missing() -> None:
    client = FakeDockerClient()
    tag = ensure_env_image(_env(), client)
    assert client.existing_images == {tag}
    assert [call for call in client.calls if call[0] == "build_image"]


def test_ensure_env_image_pulls_from_registry_namespace_instead_of_building() -> None:
    env = _env()
    tag = env_image_tag(env)
    remote = registry_tag(tag, "pqme")
    client = FakeDockerClient(remote_images={remote})
    result_tag = ensure_env_image(env, client, registry_namespace="pqme")
    assert result_tag == tag
    assert tag in client.existing_images
    assert not [call for call in client.calls if call[0] == "build_image"]


def test_ensure_env_image_builds_when_registry_namespace_has_no_match() -> None:
    env = _env()
    client = FakeDockerClient()
    tag = ensure_env_image(env, client, registry_namespace="pqme")
    assert tag in client.existing_images
    assert [call for call in client.calls if call[0] == "build_image"]


def test_ensure_env_image_skips_build_when_cached() -> None:
    env = _env()
    tag = env_image_tag(env)
    client = FakeDockerClient(existing_images={tag})

    result = ensure_env_image(env, client)

    assert result == tag
    assert not [call for call in client.calls if call[0] == "build_image"]


def _instance(base_commit: str = _SHA_A) -> Instance:
    return Instance(
        id="some-id",
        repo_url=HttpUrl("https://github.com/o/r"),
        languages=["java"],
        base_commit=base_commit,
        gold_commit=_SHA_B,
        gold_patch_path="gold.patch",
        test_patch_path="test.patch",
        problem_statement="Add ML-KEM support.",
        bucket=MigrationBucket.ASSISTED,
        fail_to_pass=["x"],
    )


def test_base_checkout_image_tag_is_deterministic() -> None:
    assert base_checkout_image_tag(_instance(), _env()) == base_checkout_image_tag(
        _instance(), _env()
    )


def test_base_checkout_image_tag_changes_with_base_commit() -> None:
    assert base_checkout_image_tag(
        _instance(base_commit=_SHA_A), _env()
    ) != base_checkout_image_tag(_instance(base_commit=_SHA_B), _env())


def test_base_checkout_image_tag_changes_with_env_spec() -> None:
    assert base_checkout_image_tag(_instance(), _env()) != base_checkout_image_tag(
        _instance(), _env(build_command="mvn -q install")
    )
