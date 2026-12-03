"""Unit tests for mirror orchestration, against a fake GitRunner and fake repo-exists/create
callables — no real git/network/GitHub access."""

from __future__ import annotations

from pathlib import Path

from pqcbench.authoring.mirror import (
    ensure_mirrored,
    find_mirrored_branch,
    mirror_and_clean,
    mirror_repo_name,
)
from pqcbench.authoring.urls import GitHubRef, parse_git_repo_url

_SHA_A = "a" * 40
_SHA_B = "b" * 40
_CLEANED_SHA = "c" * 40


class FakeGitRunner:
    """Records every `run()` call; the local `clone` (of our own bare repo, not the
    upstream) populates a fake checkout with a CI file and a source file (when
    `with_ci_files`) so `remove_ci_files` has something real to operate on."""

    def __init__(self, cleaned_sha: str, with_ci_files: bool = True):
        self.calls: list[tuple[list[str], Path | None]] = []
        self._cleaned_sha = cleaned_sha
        self._with_ci_files = with_ci_files

    def run(self, args: list[str], cwd: Path | None = None) -> str:
        self.calls.append((list(args), cwd))
        if args[0] == "clone":
            checkout_dir = Path(args[-1])
            checkout_dir.mkdir(parents=True, exist_ok=True)
            (checkout_dir / "src").mkdir()
            (checkout_dir / "src" / "Algo.java").write_text("class Algo {}\n")
            if self._with_ci_files:
                workflows = checkout_dir / ".github" / "workflows"
                workflows.mkdir(parents=True)
                (workflows / "ci.yml").write_text("name: CI\n")
        if args[0] == "rev-parse":
            return self._cleaned_sha + "\n"
        return ""


def test_mirror_repo_name_uses_three_underscores() -> None:
    assert mirror_repo_name("keycloak", "keycloak") == "keycloak___keycloak"


def test_mirror_and_clean_creates_missing_repo_and_pushes_cleaned_branch() -> None:
    ref = GitHubRef(kind="commit", owner="o", repo="r", sha=_SHA_B)
    fake_git = FakeGitRunner(cleaned_sha=_CLEANED_SHA)
    created: list[tuple[str, bool]] = []

    result = mirror_and_clean(
        ref,
        github_org="pqme",
        base_commit=_SHA_A,
        gold_commit=_SHA_B,
        git=fake_git,
        repo_exists=lambda full_name: False,
        create_repo=lambda full_name, *, private: created.append((full_name, private)),
    )

    assert result.mirror_full_name == "pqme/o___r"
    assert result.mirror_url == "https://github.com/pqme/o___r"
    assert created == [("pqme/o___r", True)]
    assert result.cleaned_branch == f"pqcbench/{_SHA_B[:8]}-cleaned"
    assert result.cleaned_commit == _CLEANED_SHA
    assert result.removed_ci_files == (".github/workflows",)
    assert result.base_commit == _SHA_A

    checkout_calls = [args for args, _ in fake_git.calls if args[:2] == ["checkout", "-b"]]
    assert checkout_calls == [["checkout", "-b", result.cleaned_branch, _SHA_B]]
    commit_calls = [args for args, _ in fake_git.calls if args[0] == "commit"]
    assert len(commit_calls) == 1

    # The only push is the cleaned branch, to a same-named branch on the mirror.
    push_calls = [args for args, _ in fake_git.calls if "push" in args]
    assert len(push_calls) == 1
    assert push_calls[0][-3:] == [
        "--quiet",
        result.mirror_url,
        f"{result.cleaned_branch}:{result.cleaned_branch}",
    ]


def test_mirror_and_clean_inits_empty_bare_repo_instead_of_cloning_upstream() -> None:
    # We only ever need gold_commit's ancestry (which always includes base_commit) —
    # never the upstream's other ~350 branches/tags, and definitely never GitHub's
    # `refs/pull/*` (tens of thousands of extra refs on an active repo). Cloning the whole
    # repo just to push one commit's lineage was pure waste, so the local bare repo starts
    # empty and gets populated by SHA instead.
    ref = GitHubRef(kind="commit", owner="o", repo="r", sha=_SHA_B)
    fake_git = FakeGitRunner(cleaned_sha=_CLEANED_SHA)

    mirror_and_clean(
        ref,
        github_org="pqme",
        base_commit=_SHA_A,
        gold_commit=_SHA_B,
        git=fake_git,
        repo_exists=lambda full_name: False,
        create_repo=lambda full_name, *, private: None,
    )

    first_call = fake_git.calls[0][0]
    assert first_call[:2] == ["init", "--bare"]
    assert ref.repo_url not in first_call

    # The only "clone" left is the later local clone of our own (now-populated) bare
    # repo into a checkout dir for the cleanup commit — never of the upstream repo.
    clone_calls = [args for args, _ in fake_git.calls if args[0] == "clone"]
    assert len(clone_calls) == 1
    assert "--bare" not in clone_calls[0]
    assert "--mirror" not in clone_calls[0]
    assert ref.repo_url not in clone_calls[0]


def test_mirror_and_clean_fetches_only_gold_commit_by_sha() -> None:
    # A PR-sourced gold_commit is intentionally the PR's own head commit (not the merge
    # commit), which can end up reachable only via refs/pull/<n>/head once GitHub deletes
    # the source branch post-merge. Fetching it by SHA sidesteps that — and pulls in its
    # full ancestor chain, including base_commit, for free (base_commit is always an
    # ancestor of gold_commit: either its direct parent, or a compare/PR's merge-base).
    ref = GitHubRef(kind="commit", owner="o", repo="r", sha=_SHA_B)
    fake_git = FakeGitRunner(cleaned_sha=_CLEANED_SHA)

    mirror_and_clean(
        ref,
        github_org="pqme",
        base_commit=_SHA_A,
        gold_commit=_SHA_B,
        git=fake_git,
        repo_exists=lambda full_name: False,
        create_repo=lambda full_name, *, private: None,
    )

    fetch_calls = [args for args, _ in fake_git.calls if args[0] == "fetch"]
    assert fetch_calls == [
        ["fetch", "--quiet", ref.repo_url, f"{_SHA_B}:refs/heads/pqcbench-gold"],
    ]
    # base_commit is never fetched directly — only ever gold_commit.
    assert not any(_SHA_A in args for args in fetch_calls)

    # The fetch must land before the (only) push.
    fetch_index = next(i for i, (args, _) in enumerate(fake_git.calls) if args[0] == "fetch")
    push_index = next(i for i, (args, _) in enumerate(fake_git.calls) if "push" in args)
    assert fetch_index < push_index


def test_mirror_and_clean_uses_large_push_config_for_the_cleaned_branch_push() -> None:
    # GitHub's push RPC can time out (HTTP 408) on a large ancestor-history push without a
    # bigger http.postBuffer — the one push in this flow carries all of it.
    ref = GitHubRef(kind="commit", owner="o", repo="r", sha=_SHA_B)
    fake_git = FakeGitRunner(cleaned_sha=_CLEANED_SHA)

    result = mirror_and_clean(
        ref,
        github_org="pqme",
        base_commit=_SHA_A,
        gold_commit=_SHA_B,
        git=fake_git,
        repo_exists=lambda full_name: False,
        create_repo=lambda full_name, *, private: None,
    )

    push_calls = [args for args, _ in fake_git.calls if "push" in args]
    assert len(push_calls) == 1
    push = push_calls[0]
    assert push[-3:] == [
        "--quiet",
        result.mirror_url,
        f"{result.cleaned_branch}:{result.cleaned_branch}",
    ]
    assert "http.postBuffer=524288000" in push


def test_mirror_and_clean_skips_create_when_repo_exists() -> None:
    ref = GitHubRef(kind="commit", owner="o", repo="r", sha=_SHA_B)
    created: list[tuple[str, bool]] = []

    mirror_and_clean(
        ref,
        github_org="pqme",
        base_commit=_SHA_A,
        gold_commit=_SHA_B,
        git=FakeGitRunner(cleaned_sha=_CLEANED_SHA),
        repo_exists=lambda full_name: True,
        create_repo=lambda full_name, *, private: created.append((full_name, private)),
    )

    assert created == []


def test_mirror_and_clean_pushes_only_its_own_branch_into_an_existing_repo() -> None:
    ref = GitHubRef(kind="commit", owner="o", repo="r", sha=_SHA_B)
    fake_git = FakeGitRunner(cleaned_sha=_CLEANED_SHA)

    result = mirror_and_clean(
        ref,
        github_org="pqme",
        base_commit=_SHA_A,
        gold_commit=_SHA_B,
        git=fake_git,
        repo_exists=lambda full_name: True,
        create_repo=lambda full_name, *, private: None,
    )

    pushes = [args for args, _ in fake_git.calls if "push" in args]
    branch = f"pqcbench/{_SHA_B[:8]}-cleaned"
    assert result.cleaned_branch == branch
    assert len(pushes) == 1
    assert pushes[0][-2:] == ["https://github.com/pqme/o___r", f"{branch}:{branch}"]
    assert "--force" not in pushes[0]


def test_mirror_and_clean_skips_commit_when_nothing_removed() -> None:
    ref = GitHubRef(kind="commit", owner="o", repo="r", sha=_SHA_B)
    fake_git = FakeGitRunner(cleaned_sha=_CLEANED_SHA, with_ci_files=False)

    result = mirror_and_clean(
        ref,
        github_org="pqme",
        base_commit=_SHA_A,
        gold_commit=_SHA_B,
        git=fake_git,
        repo_exists=lambda full_name: True,
        create_repo=lambda full_name, *, private: None,
    )

    assert result.removed_ci_files == ()
    assert [args for args, _ in fake_git.calls if args[0] == "commit"] == []


def test_mirror_and_clean_respects_public_flag() -> None:
    ref = GitHubRef(kind="commit", owner="o", repo="r", sha=_SHA_B)
    created: list[tuple[str, bool]] = []

    mirror_and_clean(
        ref,
        github_org="pqme",
        base_commit=_SHA_A,
        gold_commit=_SHA_B,
        private=False,
        git=FakeGitRunner(cleaned_sha=_CLEANED_SHA),
        repo_exists=lambda full_name: False,
        create_repo=lambda full_name, *, private: created.append((full_name, private)),
    )

    assert created == [("pqme/o___r", False)]


def test_find_mirrored_branch_returns_none_when_branch_missing() -> None:
    ref = GitHubRef(kind="commit", owner="o", repo="r", sha=_SHA_B)

    result = find_mirrored_branch(
        ref, github_org="pqme", gold_commit=_SHA_B, branch_sha=lambda full_name, branch: None
    )

    assert result is None


def test_find_mirrored_branch_returns_current_head_when_branch_exists() -> None:
    ref = GitHubRef(kind="commit", owner="o", repo="r", sha=_SHA_B)
    expected_branch = f"pqcbench/{_SHA_B[:8]}-cleaned"
    seen: list[tuple[str, str]] = []

    def branch_sha(full_name: str, branch: str) -> str | None:
        seen.append((full_name, branch))
        return _CLEANED_SHA

    result = find_mirrored_branch(ref, github_org="pqme", gold_commit=_SHA_B, branch_sha=branch_sha)

    assert result == ("pqme/o___r", expected_branch, _CLEANED_SHA)
    assert seen == [("pqme/o___r", expected_branch)]


def test_ensure_mirrored_reuses_existing_branch_without_mirroring_again() -> None:
    ref = GitHubRef(kind="commit", owner="o", repo="r", sha=_SHA_B)
    mirrored_again = False

    def fake_create_repo(full_name: str, *, private: bool) -> None:
        nonlocal mirrored_again
        mirrored_again = True

    result = ensure_mirrored(
        ref,
        github_org="pqme",
        base_commit=_SHA_A,
        gold_commit=_SHA_B,
        branch_sha=lambda full_name, branch: _CLEANED_SHA,
        repo_exists=lambda full_name: True,
        create_repo=fake_create_repo,
    )

    assert result.reused is True
    assert result.mirror_full_name == "pqme/o___r"
    assert result.branch == f"pqcbench/{_SHA_B[:8]}-cleaned"
    assert result.commit == _CLEANED_SHA
    assert mirrored_again is False


def test_ensure_mirrored_mirrors_fresh_when_no_existing_branch() -> None:
    ref = GitHubRef(kind="commit", owner="o", repo="r", sha=_SHA_B)
    fake_git = FakeGitRunner(cleaned_sha=_CLEANED_SHA)

    result = ensure_mirrored(
        ref,
        github_org="pqme",
        base_commit=_SHA_A,
        gold_commit=_SHA_B,
        git=fake_git,
        branch_sha=lambda full_name, branch: None,
        repo_exists=lambda full_name: False,
        create_repo=lambda full_name, *, private: None,
    )

    assert result.reused is False
    assert result.mirror_full_name == "pqme/o___r"
    assert result.branch == f"pqcbench/{_SHA_B[:8]}-cleaned"
    assert result.commit == _CLEANED_SHA


def test_mirror_and_clean_mirrors_a_non_github_repo_by_owner_and_repo() -> None:
    ref = parse_git_repo_url("git://git.tartarus.org/simon/putty.git")
    fake_git = FakeGitRunner(cleaned_sha=_CLEANED_SHA)

    result = mirror_and_clean(
        ref,
        github_org="pqme",
        base_commit=_SHA_A,
        gold_commit=_SHA_B,
        git=fake_git,
        repo_exists=lambda full_name: True,
        create_repo=lambda full_name, *, private: None,
    )

    assert result.mirror_full_name == "pqme/simon___putty"
    fetch_calls = [args for args, _ in fake_git.calls if args[0] == "fetch"]
    assert fetch_calls == [
        ["fetch", "--quiet", ref.repo_url, f"{_SHA_B}:refs/heads/pqcbench-gold"],
    ]
