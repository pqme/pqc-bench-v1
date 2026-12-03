"""Unit tests for loading an Environment spec from <instance_dir>/environment.yaml."""

from pathlib import Path

import pytest

from pqcbench.authoring.environments import load_environment


def test_load_environment(tmp_path: Path) -> None:
    (tmp_path / "environment.yaml").write_text(
        "id: java17-maven\n"
        "description: Java 17 + Maven\n"
        "base_image: maven:3.9-eclipse-temurin-17\n"
        "test_command: mvn -q test\n"
        "tags: [java, maven]\n"
    )

    env = load_environment(tmp_path)

    assert env.id == "java17-maven"
    assert env.base_image == "maven:3.9-eclipse-temurin-17"
    assert env.tags == ["java", "maven"]


def test_load_environment_missing_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="environment.yaml"):
        load_environment(tmp_path)


def test_real_keycloak_environment_loads() -> None:
    instance_dir = Path(__file__).resolve().parents[1] / "bench" / "instances" / "keycloak-df76eea1"
    env = load_environment(instance_dir)
    assert "java" in env.tags
