"""Unit tests for CI/third-party-service file removal."""

from pathlib import Path

from pqcbench.authoring.ci_cleanup import DEFAULT_CI_PATTERNS, remove_ci_files


def test_removes_matching_files_and_dirs(tmp_path: Path) -> None:
    workflows = tmp_path / ".github" / "workflows"
    workflows.mkdir(parents=True)
    (workflows / "ci.yml").write_text("name: CI\n")
    (tmp_path / ".travis.yml").write_text("language: java\n")
    (tmp_path / "pom.xml").write_text("<project/>\n")

    removed = remove_ci_files(tmp_path)

    assert set(removed) == {".github/workflows", ".travis.yml"}
    assert not (tmp_path / ".github" / "workflows").exists()
    assert not (tmp_path / ".travis.yml").exists()
    assert (tmp_path / "pom.xml").exists()


def test_no_matches_removes_nothing(tmp_path: Path) -> None:
    (tmp_path / "pom.xml").write_text("<project/>\n")
    assert remove_ci_files(tmp_path) == []


def test_custom_patterns(tmp_path: Path) -> None:
    (tmp_path / "custom-ci.yml").write_text("...\n")
    removed = remove_ci_files(tmp_path, patterns=("custom-ci.yml",))
    assert removed == ["custom-ci.yml"]
    assert not (tmp_path / "custom-ci.yml").exists()


def test_default_patterns_cover_non_github_ci_and_automation_systems() -> None:
    # Not just GitHub Actions/Dependabot: any of these firing real jobs against our org
    # the moment their config lands in the mirror is the same problem regardless of which
    # platform executes them.
    for expected in (
        ".gitlab-ci.yml",
        ".circleci",
        ".travis.yml",
        "azure-pipelines.yml",
        "Jenkinsfile",
        "bitbucket-pipelines.yml",
        ".buildkite",
        ".teamcity",
        "renovate.json",
        "netlify.toml",
        "vercel.json",
    ):
        assert expected in DEFAULT_CI_PATTERNS


def test_removes_gitlab_and_circleci_configs(tmp_path: Path) -> None:
    (tmp_path / ".gitlab-ci.yml").write_text("stages: []\n")
    circleci = tmp_path / ".circleci"
    circleci.mkdir()
    (circleci / "config.yml").write_text("version: 2.1\n")

    removed = remove_ci_files(tmp_path)

    assert set(removed) == {".gitlab-ci.yml", ".circleci"}
    assert not (tmp_path / ".gitlab-ci.yml").exists()
    assert not circleci.exists()
