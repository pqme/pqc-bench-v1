"""Unit tests for GitHub URL parsing."""

import pytest

from pqcbench.authoring.urls import GitHubRef, parse_git_repo_url, parse_github_url


def test_parses_commit_url() -> None:
    ref = parse_github_url("https://github.com/keycloak/keycloak/commit/df76eea12e700415e89")
    assert ref == GitHubRef(
        kind="commit", owner="keycloak", repo="keycloak", sha="df76eea12e700415e89"
    )


def test_parses_pull_url() -> None:
    ref = parse_github_url("https://github.com/keycloak/keycloak/pull/12345")
    assert ref == GitHubRef(kind="pull", owner="keycloak", repo="keycloak", number=12345)


def test_parses_pull_url_with_trailing_path() -> None:
    ref = parse_github_url("https://github.com/keycloak/keycloak/pull/12345/files")
    assert ref.kind == "pull"
    assert ref.number == 12345


def test_parses_compare_url_with_three_dots() -> None:
    ref = parse_github_url("https://github.com/keycloak/keycloak/compare/main...feature")
    assert ref == GitHubRef(
        kind="compare", owner="keycloak", repo="keycloak", base_ref="main", head_ref="feature"
    )


def test_parses_compare_url_with_two_dots() -> None:
    ref = parse_github_url("https://github.com/keycloak/keycloak/compare/main..feature")
    assert ref.base_ref == "main"
    assert ref.head_ref == "feature"


def test_compare_url_repo_url_property() -> None:
    ref = parse_github_url("https://github.com/keycloak/keycloak/compare/a...b")
    assert ref.repo_url == "https://github.com/keycloak/keycloak"


def test_rejects_non_github_host() -> None:
    with pytest.raises(ValueError, match="unrecognized URL"):
        parse_github_url("https://gitlab.com/foo/bar/-/commit/abc123")


def test_rejects_unknown_github_path_shape() -> None:
    with pytest.raises(ValueError, match="unrecognized URL"):
        parse_github_url("https://github.com/keycloak/keycloak/issues/1")


@pytest.mark.parametrize(
    "url,host,owner,repo",
    [
        ("git://git.tartarus.org/simon/putty.git", "git.tartarus.org", "simon", "putty"),
        ("https://gitlab.com/group/sub/proj", "gitlab.com", "sub", "proj"),
        ("ssh://git@example.org:2222/o/r.git/", "git@example.org:2222", "o", "r"),
        ("git@codeberg.org:o/r.git", "codeberg.org", "o", "r"),
        ("https://github.com/o/r", "github.com", "o", "r"),
        ("https://git.example.org/putty.git", "git.example.org", "git.example.org", "putty"),
    ],
)
def test_parses_git_repo_url(url: str, host: str, owner: str, repo: str) -> None:
    ref = parse_git_repo_url(url)
    assert (ref.host, ref.owner, ref.repo, ref.repo_url) == (host, owner, repo, url)


def test_git_repo_url_is_github_only_for_github_com() -> None:
    assert parse_git_repo_url("https://github.com/o/r.git").is_github
    assert not parse_git_repo_url("git://git.tartarus.org/simon/putty.git").is_github


@pytest.mark.parametrize(
    "url",
    ["not a url", "https://github.com/o/r/issues/1", "https://github.com/o", "git://host/"],
)
def test_rejects_non_repository_url(url: str) -> None:
    with pytest.raises(ValueError):
        parse_git_repo_url(url)
