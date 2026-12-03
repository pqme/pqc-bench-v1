"""Unit tests for resolving commits in a plain git repository, against a fake GitRunner —
no real git/network access."""

from __future__ import annotations

from pathlib import Path

import pytest

from pqcbench.authoring.git_source import fetch_commit, resolve_git_commits
from pqcbench.authoring.urls import parse_git_repo_url

_BASE = "a" * 40
_GOLD = "b" * 40
_PARENT = "c" * 40
_MERGE_BASE = "d" * 40
_URL = "git://git.tartarus.org/simon/putty.git"


class FakeGitRunner:
    """Records every `run()` call and answers the few read commands `git_source` issues.
    `refuse_sha_fetch` makes a fetch by SHA fail the way a plain `git daemon` refuses an
    unadvertised object; `revs` maps what `rev-parse --verify` resolves (missing = error)."""

    def __init__(self, *, refuse_sha_fetch: bool = False, revs: dict[str, str] | None = None):
        self.calls: list[list[str]] = []
        self._refuse_sha_fetch = refuse_sha_fetch
        self._revs = revs or {}

    def run(self, args: list[str], cwd: Path | None = None) -> str:
        del cwd
        self.calls.append(list(args))
        if args[0] == "fetch" and ":refs/heads/" in args[-1] and self._refuse_sha_fetch:
            raise RuntimeError("git fetch failed: remote error: upload-pack: not our ref")
        if args[0] == "rev-parse":
            rev = args[-1]
            if rev not in self._revs:
                raise RuntimeError(f"git rev-parse failed: unknown revision {rev}")
            return self._revs[rev] + "\n"
        if args[0] == "merge-base":
            return _MERGE_BASE + "\n"
        return ""


def test_fetch_commit_fetches_a_full_sha_directly() -> None:
    fake = FakeGitRunner()

    sha = fetch_commit(fake, Path("/bare"), _URL, _GOLD.upper(), "refs/heads/g")

    assert sha == _GOLD
    assert fake.calls == [["fetch", "--quiet", _URL, f"{_GOLD.upper()}:refs/heads/g"]]


def test_fetch_commit_falls_back_to_all_heads_and_tags_when_sha_fetch_is_refused() -> None:
    fake = FakeGitRunner(refuse_sha_fetch=True, revs={f"{_GOLD}^{{commit}}": _GOLD})

    sha = fetch_commit(fake, Path("/bare"), _URL, _GOLD, "refs/heads/g")

    assert sha == _GOLD
    assert [
        "fetch",
        "--quiet",
        _URL,
        "+refs/heads/*:refs/upstream/heads/*",
        "+refs/tags/*:refs/upstream/tags/*",
    ] in fake.calls
    assert fake.calls[-1] == ["update-ref", "refs/heads/g", _GOLD]


def test_fetch_commit_resolves_an_abbreviated_sha_without_trying_a_sha_fetch() -> None:
    fake = FakeGitRunner(revs={"bbbbbbbb^{commit}": _GOLD})

    assert fetch_commit(fake, Path("/bare"), _URL, "bbbbbbbb", "refs/heads/g") == _GOLD
    assert not any(args[-1].startswith("bbbbbbbb:") for args in fake.calls)


def test_fetch_commit_reports_an_unreachable_commit() -> None:
    fake = FakeGitRunner(refuse_sha_fetch=True)

    with pytest.raises(ValueError, match="not a commit reachable"):
        fetch_commit(fake, Path("/bare"), _URL, _GOLD, "refs/heads/g")


def test_resolve_git_commits_defaults_base_to_gold_first_parent() -> None:
    fake = FakeGitRunner(revs={f"{_GOLD}^1": _PARENT})

    assert resolve_git_commits(parse_git_repo_url(_URL), gold=_GOLD, git=fake) == (
        _PARENT,
        _GOLD,
    )


def test_resolve_git_commits_uses_merge_base_of_an_explicit_base() -> None:
    fake = FakeGitRunner()

    base, gold = resolve_git_commits(parse_git_repo_url(_URL), gold=_GOLD, base=_BASE, git=fake)

    assert (base, gold) == (_MERGE_BASE, _GOLD)
    assert ["merge-base", _BASE, _GOLD] in fake.calls


def test_resolve_git_commits_rejects_a_root_commit_without_base() -> None:
    with pytest.raises(ValueError, match="no parent"):
        resolve_git_commits(parse_git_repo_url(_URL), gold=_GOLD, git=FakeGitRunner())
