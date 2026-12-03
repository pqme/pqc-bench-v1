"""Parsing of GitHub commit/compare/pull-request URLs, and of plain git repository URLs on
any host, into structured refs.

Pure string parsing, no network access — kept separate from `github_source.py` and
`git_source.py` so it's unit-testable without mocking `gh`/git/HTTP.
"""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict

_COMMIT_RE = re.compile(
    r"^https://github\.com/(?P<owner>[^/]+)/(?P<repo>[^/]+)/commit/(?P<sha>[0-9a-fA-F]{7,40})/?$"
)
_COMPARE_RE = re.compile(
    r"^https://github\.com/(?P<owner>[^/]+)/(?P<repo>[^/]+)/compare/(?P<range>[^/]+)/?$"
)
_PULL_RE = re.compile(
    r"^https://github\.com/(?P<owner>[^/]+)/(?P<repo>[^/]+)/pull/(?P<number>\d+)(/.*)?$"
)


class GitHubRef(BaseModel):
    """A parsed GitHub URL identifying either a single commit, a compare range, or a PR."""

    model_config = ConfigDict(frozen=True)

    kind: Literal["commit", "compare", "pull"]
    owner: str
    repo: str
    sha: str | None = None
    base_ref: str | None = None
    head_ref: str | None = None
    number: int | None = None

    @property
    def repo_url(self) -> str:
        """The HTTPS URL of the repo this ref belongs to."""
        return f"https://github.com/{self.owner}/{self.repo}"


def _split_compare_range(range_part: str) -> tuple[str, str]:
    """Split a compare URL's `<base>...<head>` (or two-dot `<base>..<head>`) segment.

    Refs (branch/tag names) can't themselves contain '..', so splitting on the first
    occurrence of two-or-more dots is unambiguous.
    """
    match = re.search(r"\.{2,3}", range_part)
    if not match:
        raise ValueError(f"compare URL range {range_part!r} has no '...' or '..' separator")
    base, head = range_part[: match.start()], range_part[match.end() :]
    if not base or not head:
        raise ValueError(f"compare URL range {range_part!r} is missing a base or head ref")
    return base, head


def parse_github_url(url: str) -> GitHubRef:
    """Parse a `github.com` commit, compare, or pull-request URL.

    Raises `ValueError` for any other URL shape (including non-github.com hosts — only
    GitHub is supported today).
    """
    url = url.strip()

    if commit_match := _COMMIT_RE.match(url):
        return GitHubRef(
            kind="commit",
            owner=commit_match["owner"],
            repo=commit_match["repo"],
            sha=commit_match["sha"],
        )

    if pull_match := _PULL_RE.match(url):
        return GitHubRef(
            kind="pull",
            owner=pull_match["owner"],
            repo=pull_match["repo"],
            number=int(pull_match["number"]),
        )

    if compare_match := _COMPARE_RE.match(url):
        base_ref, head_ref = _split_compare_range(compare_match["range"])
        return GitHubRef(
            kind="compare",
            owner=compare_match["owner"],
            repo=compare_match["repo"],
            base_ref=base_ref,
            head_ref=head_ref,
        )

    raise ValueError(
        f"unrecognized URL {url!r}: expected a github.com commit, compare, or pull URL"
    )


# `scheme://[user@]host[:port]/path` (https, http, git, ssh, ...) or scp-style
# `user@host:path`. Only the last two path segments matter: they name the mirror
# (`mirror.mirror_repo_name`) and the instance id (`ingest.derive_id`).
_SCHEME_REPO_RE = re.compile(r"^(?P<scheme>[a-z][a-z0-9+.-]*)://(?P<host>[^/]+)/(?P<path>.+)$")
_SCP_REPO_RE = re.compile(r"^(?P<user>[^@/:]+)@(?P<host>[^:/]+):(?P<path>.+)$")


class GitRepoRef(BaseModel):
    """A git repository on any host, identified only by its clone URL. Unlike `GitHubRef`,
    it names no commits: the base/gold pair comes separately (`ingest --base/--gold`)."""

    model_config = ConfigDict(frozen=True)

    url: str
    host: str
    owner: str
    repo: str

    @property
    def repo_url(self) -> str:
        """The clone URL, as given (mirroring fetches straight from it)."""
        return self.url

    @property
    def is_github(self) -> bool:
        """Whether this is a github.com repo, which the GitHub adapter can resolve itself."""
        return self.host.lower().split("@")[-1] == "github.com"


def parse_git_repo_url(url: str) -> GitRepoRef:
    """Parse a plain git repository URL on any host, e.g. `https://github.com/o/r`,
    `git://git.tartarus.org/simon/putty.git` or `git@host:o/r.git`. `owner`/`repo` are its
    last two path segments (a trailing `.git` and `/` stripped); a single-segment path uses
    the host name as `owner`. Raises `ValueError` for anything that isn't a repo URL."""
    url = url.strip()
    match = _SCHEME_REPO_RE.match(url) or _SCP_REPO_RE.match(url)
    if match is None:
        raise ValueError(f"unrecognized git repository URL {url!r}")
    segments = [s for s in match["path"].rstrip("/").removesuffix(".git").split("/") if s]
    if not segments:
        raise ValueError(f"git repository URL {url!r} has no repository path")
    host = match["host"]
    owner = segments[-2] if len(segments) >= 2 else host.split("@")[-1].split(":")[0]
    ref = GitRepoRef(url=url, host=host, owner=owner, repo=segments[-1])
    # Any other github.com path (`/issues/1`, `/tree/main`, ...) isn't a repo: without
    # this it would parse as owner="issues", repo="1".
    if ref.is_github and len(segments) != 2:
        raise ValueError(f"unrecognized URL {url!r}: not a github.com repository URL")
    return ref
