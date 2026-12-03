"""Shared subprocess wrapper for `git` operations used by the mirroring pipeline.

A `Protocol` (like `github_source.GhClient`) so `mirror`'s orchestration logic is
unit-testable against a fake instead of real git/network operations.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Protocol


class GitRunner(Protocol):  # pylint: disable=too-few-public-methods
    """What `mirror` needs to run `git`. A `Protocol` so tests can inject a fake."""

    def run(self, args: list[str], cwd: Path | None = None) -> str:
        """Run `git <args>` (in `cwd` if given), returning stdout."""
        ...  # pylint: disable=unnecessary-ellipsis  # required stub body for pyright


class SubprocessGitRunner:  # pylint: disable=too-few-public-methods
    """Real `GitRunner` backed by the `git` CLI subprocess."""

    def run(self, args: list[str], cwd: Path | None = None) -> str:
        """Run `git <args>` (in `cwd` if given), returning stdout."""
        try:
            result = subprocess.run(
                ["git", *args],
                cwd=cwd,
                capture_output=True,
                text=True,
                check=True,
                # 30 minutes: a full-history mirror clone/push of a large repo (e.g.
                # Keycloak) can genuinely take a while, especially over a slow connection.
                timeout=1800,
            )
        except FileNotFoundError as exc:
            raise RuntimeError("'git' is required for mirroring but was not found on PATH") from exc
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"git {' '.join(args)} failed: {exc.stderr.strip()}") from exc
        return result.stdout
