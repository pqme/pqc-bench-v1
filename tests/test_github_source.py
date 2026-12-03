"""Unit tests for GitHub ref resolution, against a fake GhClient (no real `gh` calls)."""

from __future__ import annotations

import base64

from typing import TypeVar, cast

import pytest
from pydantic import BaseModel

from pqcbench.authoring.github_source import contents_api_bytes, resolve_github_ref
from pqcbench.authoring.urls import GitHubRef

_SHA_A = "a" * 40
_SHA_B = "b" * 40
_SHA_C = "c" * 40

_M = TypeVar("_M", bound=BaseModel)


class FakeGhClient:
    """A `GhClient` returning canned responses keyed by API path, for tests."""

    def __init__(self, json_responses: dict[str, BaseModel], diff_responses: dict[str, str]):
        self._json_responses = json_responses
        self._diff_responses = diff_responses

    def get_json(self, path: str, model: type[_M]) -> _M:
        # The canned response registered under `path` is always of type `model` by test
        # construction; `cast` documents that instead of re-validating it at runtime.
        del model
        return cast(_M, self._json_responses[path])

    def get_diff(self, path: str) -> str:
        return self._diff_responses[path]

    def get_file_content(self, repo_path: str, file_path: str, ref: str) -> bytes | None:
        del repo_path, file_path, ref
        return None


def test_resolve_commit_ref_uses_first_parent_as_base() -> None:
    from pqcbench.authoring.github_source import _CommitDetail, _CommitParent, _CommitResponse

    ref = GitHubRef(kind="commit", owner="o", repo="r", sha=_SHA_B)
    client = FakeGhClient(
        json_responses={
            "repos/o/r/commits/"
            + _SHA_B: _CommitResponse(
                sha=_SHA_B,
                commit=_CommitDetail(message="Add ML-KEM support"),
                parents=[_CommitParent(sha=_SHA_A)],
            ),
        },
        diff_responses={"repos/o/r/commits/" + _SHA_B: "diff --git a/x b/x\n"},
    )

    resolved = resolve_github_ref(
        ref, source_url="https://github.com/o/r/commit/" + _SHA_B, gh=client
    )

    assert resolved.base_commit == _SHA_A
    assert resolved.gold_commit == _SHA_B
    assert resolved.problem_statement_draft == "Add ML-KEM support"
    assert resolved.diff_text == "diff --git a/x b/x\n"


def test_resolve_commit_ref_drops_commit_message_body() -> None:
    from pqcbench.authoring.github_source import _CommitDetail, _CommitParent, _CommitResponse

    ref = GitHubRef(kind="commit", owner="o", repo="r", sha=_SHA_B)
    client = FakeGhClient(
        json_responses={
            "repos/o/r/commits/"
            + _SHA_B: _CommitResponse(
                sha=_SHA_B,
                commit=_CommitDetail(
                    message="Add ML-KEM support\n\nDetailed rationale.\n\nCo-authored-by: x"
                ),
                parents=[_CommitParent(sha=_SHA_A)],
            ),
        },
        diff_responses={"repos/o/r/commits/" + _SHA_B: "diff --git a/x b/x\n"},
    )

    resolved = resolve_github_ref(
        ref, source_url="https://github.com/o/r/commit/" + _SHA_B, gh=client
    )

    assert resolved.problem_statement_draft == "Add ML-KEM support"


def test_resolve_commit_ref_rejects_root_commit() -> None:
    from pqcbench.authoring.github_source import _CommitDetail, _CommitResponse

    ref = GitHubRef(kind="commit", owner="o", repo="r", sha=_SHA_A)
    client = FakeGhClient(
        json_responses={
            "repos/o/r/commits/"
            + _SHA_A: _CommitResponse(
                sha=_SHA_A, commit=_CommitDetail(message="Initial commit"), parents=[]
            ),
        },
        diff_responses={},
    )

    with pytest.raises(ValueError, match="no parent"):
        resolve_github_ref(ref, source_url="x", gh=client)


def test_resolve_pull_ref_uses_merge_base_of_compare() -> None:
    from pqcbench.authoring.github_source import (
        _CompareResponse,
        _MergeBaseCommit,
        _PullResponse,
        _RefInfo,
    )

    ref = GitHubRef(kind="pull", owner="o", repo="r", number=42)
    client = FakeGhClient(
        json_responses={
            "repos/o/r/pulls/42": _PullResponse(
                title="Add PQC support",
                body="Details here.",
                base=_RefInfo(sha=_SHA_A),
                head=_RefInfo(sha=_SHA_B),
            ),
            f"repos/o/r/compare/{_SHA_A}...{_SHA_B}": _CompareResponse(
                merge_base_commit=_MergeBaseCommit(sha=_SHA_C), commits=[]
            ),
        },
        diff_responses={"repos/o/r/pulls/42": "diff --git a/x b/x\n"},
    )

    resolved = resolve_github_ref(ref, source_url="https://github.com/o/r/pull/42", gh=client)

    assert resolved.base_commit == _SHA_C
    assert resolved.gold_commit == _SHA_B
    assert resolved.problem_statement_draft == "Add PQC support"


def test_resolve_compare_ref() -> None:
    from pqcbench.authoring.github_source import (
        _CommitDetail,
        _CommitResponse,
        _CompareResponse,
        _MergeBaseCommit,
    )

    ref = GitHubRef(kind="compare", owner="o", repo="r", base_ref="main", head_ref="feature")
    client = FakeGhClient(
        json_responses={
            "repos/o/r/compare/main...feature": _CompareResponse(
                merge_base_commit=_MergeBaseCommit(sha=_SHA_A),
                commits=[
                    _CommitResponse(sha=_SHA_B, commit=_CommitDetail(message="Migrate to ML-KEM"))
                ],
            ),
            "repos/o/r/commits/feature": _CommitResponse(
                sha=_SHA_B, commit=_CommitDetail(message="Migrate to ML-KEM")
            ),
        },
        diff_responses={"repos/o/r/compare/main...feature": "diff --git a/x b/x\n"},
    )

    resolved = resolve_github_ref(
        ref, source_url="https://github.com/o/r/compare/main...feature", gh=client
    )

    assert resolved.base_commit == _SHA_A
    assert resolved.gold_commit == _SHA_B
    assert resolved.problem_statement_draft == "Migrate to ML-KEM"


def test_contents_api_bytes_decodes_inline_content() -> None:
    contents = {"content": base64.b64encode(b"abc").decode(), "encoding": "base64", "size": 3}
    assert contents_api_bytes(contents, lambda sha: pytest.fail("no blob fetch")) == b"abc"


def test_contents_api_bytes_fetches_a_large_file_through_the_blobs_api() -> None:
    # Over 1MB the contents API sends no content at all, not a truncated one.
    contents = {"content": "", "encoding": "none", "size": 3, "sha": "70f057f3"}
    fetched: list[str] = []

    def get_blob(sha: str) -> dict[str, object]:
        fetched.append(sha)
        return {"content": base64.b64encode(b"abc").decode(), "encoding": "base64"}

    assert contents_api_bytes(contents, get_blob) == b"abc"
    assert fetched == ["70f057f3"]


def test_contents_api_bytes_rejects_a_size_mismatch() -> None:
    contents = {"content": "", "encoding": "none", "size": 1680130, "sha": "70f057f3"}
    assert contents_api_bytes(contents, lambda sha: {"content": ""}) is None


def test_contents_api_bytes_returns_none_for_a_directory_listing() -> None:
    assert contents_api_bytes([{"type": "file"}], lambda sha: pytest.fail("no blob fetch")) is None
