"""Unit tests for pqcbench.cli.authoring's source-resolution and `--auto-mirror` helpers."""

from __future__ import annotations

import pytest

from pqcbench.authoring.github_source import ResolvedPatch
from pqcbench.authoring.mirror import MirrorLookup
from pqcbench.authoring.urls import parse_git_repo_url
from pqcbench.cli.authoring import _mirror_source, _plan_ingest, _resolve_source

_BASE = "a" * 40
_GOLD = "b" * 40


def _fake_resolve_github_ref(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "pqcbench.cli.authoring.resolve_github_ref",
        lambda ref, source_url: ResolvedPatch(
            repo_url=ref.repo_url,
            base_commit=_BASE,
            gold_commit=_GOLD,
            diff_text="diff --git a/x b/x\n",
            problem_statement_draft="Add PQC support",
            source_url=source_url,
        ),
    )


def _fake_ensure_mirrored(monkeypatch: pytest.MonkeyPatch, tip: str = "c" * 40) -> list[str]:
    """Patch `ensure_mirrored` to return a mirror whose branch tip is `tip`; returns the
    list of mirrored refs' repo URLs, so a test can assert what was (or wasn't) mirrored."""
    mirrored: list[str] = []

    def fake(ref, *, github_org, base_commit, gold_commit):
        mirrored.append(ref.repo_url)
        return MirrorLookup(
            mirror_full_name=f"{github_org}/{ref.owner}___{ref.repo}",
            branch=f"pqcbench/{gold_commit[:8]}-cleaned",
            commit=tip,
            reused=True,
        )

    monkeypatch.setattr("pqcbench.cli.authoring.ensure_mirrored", fake)
    return mirrored


def test_mirror_source_uses_resolved_gold_commit_not_branch_tip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`_mirror_source` must build its compare URL from the already-resolved
    `gold_commit` (the real migration commit, reachable on the mirror at that same SHA —
    mirroring preserves it unchanged), not from the mirrored branch's current tip. That
    tip is one commit further whenever no manual test enrichment has been pushed on top of
    the CI-cleanup commit `mirror_and_clean` always adds — using it instead smuggles that
    cleanup commit's own changes into the diff `pqcbench ingest` fetches."""
    _fake_resolve_github_ref(monkeypatch)
    _fake_ensure_mirrored(monkeypatch)

    url = _mirror_source("https://github.com/o/r/commit/" + _GOLD, None, None, None, "pqme")

    assert url == f"https://github.com/pqme/o___r/compare/{_BASE}...{_GOLD}"


def test_mirror_source_resolves_a_non_github_repo_with_git(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, str | None]] = []

    def fake_resolve_git_commits(ref, *, gold, base):
        calls.append((gold, base))
        return _BASE, _GOLD

    monkeypatch.setattr("pqcbench.cli.authoring.resolve_git_commits", fake_resolve_git_commits)
    _fake_ensure_mirrored(monkeypatch)
    repo = parse_git_repo_url("git://git.tartarus.org/simon/putty.git")

    url = _mirror_source(None, repo, "base-rev", "gold-rev", "pqme")

    assert calls == [("gold-rev", "base-rev")]
    assert url == f"https://github.com/pqme/simon___putty/compare/{_BASE}...{_GOLD}"


def test_resolve_source_passes_github_commit_url_through() -> None:
    url = "https://github.com/o/r/commit/" + _GOLD
    assert _resolve_source(url, None, None) == (url, None)


@pytest.mark.parametrize(
    "url",
    [
        "https://github.com/o/r/commit/" + _GOLD,
        "https://github.com/o/r/compare/main...feature",
        "https://github.com/o/r/pull/12",
    ],
)
def test_resolve_source_rejects_base_or_gold_with_a_url_that_names_commits(url: str) -> None:
    with pytest.raises(ValueError, match="already names its commits"):
        _resolve_source(url, None, _GOLD)
    with pytest.raises(ValueError, match="already names its commits"):
        _resolve_source(url, _BASE, None)


def test_resolve_source_requires_gold_for_a_plain_repository_url() -> None:
    with pytest.raises(ValueError, match="pass --gold"):
        _resolve_source("git://git.tartarus.org/simon/putty.git", _BASE, None)


def test_resolve_source_turns_a_github_repo_url_into_a_commit_or_compare_url() -> None:
    assert _resolve_source("https://github.com/o/r", None, _GOLD) == (
        f"https://github.com/o/r/commit/{_GOLD}",
        None,
    )
    assert _resolve_source("https://github.com/o/r.git", _BASE, _GOLD) == (
        f"https://github.com/o/r/compare/{_BASE}...{_GOLD}",
        None,
    )


def test_resolve_source_sends_a_non_github_repo_to_the_git_adapter() -> None:
    github_url, repo = _resolve_source("git://git.tartarus.org/simon/putty.git", None, _GOLD)
    assert github_url is None
    assert repo == parse_git_repo_url("git://git.tartarus.org/simon/putty.git")


def test_plan_ingest_always_mirrors_a_non_github_repo(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "pqcbench.cli.authoring.resolve_git_commits", lambda ref, *, gold, base: (_BASE, _GOLD)
    )
    mirrored = _fake_ensure_mirrored(monkeypatch)
    upstream = "git://git.tartarus.org/simon/putty.git"

    plan = _plan_ingest(
        upstream,
        False,
        base=None,
        gold=_GOLD,
        github_org="pqme",
        auto_mirror=True,
        org_only=False,
    )

    assert plan == (f"https://github.com/pqme/simon___putty/compare/{_BASE}...{_GOLD}", upstream)
    assert mirrored == [upstream]


def test_plan_ingest_refuses_an_unmirrored_non_github_repo_in_file_mode() -> None:
    with pytest.raises(ValueError, match="has to be mirrored first"):
        _plan_ingest(
            "git://git.tartarus.org/simon/putty.git",
            True,
            base=None,
            gold=_GOLD,
            github_org=None,
            auto_mirror=False,
            org_only=False,
        )


def test_plan_ingest_records_upstream_when_mirroring_a_github_source(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_resolve_github_ref(monkeypatch)
    _fake_ensure_mirrored(monkeypatch)

    plan = _plan_ingest(
        "https://github.com/o/r/commit/" + _GOLD,
        True,
        base=None,
        gold=None,
        github_org="pqme",
        auto_mirror=True,
        org_only=False,
    )

    assert plan == (
        f"https://github.com/pqme/o___r/compare/{_BASE}...{_GOLD}",
        "https://github.com/o/r",
    )


def test_plan_ingest_leaves_a_source_already_in_the_org_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mirrored = _fake_ensure_mirrored(monkeypatch)
    url = f"https://github.com/pqme/o___r/compare/{_BASE}...{_GOLD}"

    plan = _plan_ingest(
        url, True, base=None, gold=None, github_org="pqme", auto_mirror=True, org_only=False
    )

    assert plan == (url, None)
    assert not mirrored
