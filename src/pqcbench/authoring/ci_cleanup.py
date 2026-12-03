"""Removing CI/third-party-service config files from a mirrored repo checkout, before
manual test enrichment.

Real-world CI configs assume things our isolated Docker harness (build order stage 3)
deliberately doesn't provide — hosted runners, artifact registries, coverage uploaders,
signing services. Stripping them keeps the mirror's build/test path self-contained.

Pure filesystem operations, no network/git — kept separate from `mirror.py` so it's
unit-testable against a plain `tmp_path` checkout.
"""

from __future__ import annotations

import shutil
from collections.abc import Sequence
from pathlib import Path

# Exact repo-relative paths, matched against a real checkout for `git rm`. Keep in sync with
# `diff_split.DEFAULT_IGNORE_PATTERNS` (same intent, different match style: exact paths here,
# regexes over diff paths there). Covers every mainstream CI/CD system plus automated-PR
# bots (Dependabot, Renovate) and auto-deploy triggers (Netlify, Vercel) — not just GitHub
# Actions — since any of them would fire real jobs against our org the moment their config
# lands in the mirror, regardless of which hosting platform actually executes them.
DEFAULT_CI_PATTERNS: tuple[str, ...] = (
    ".github/workflows",
    ".github/dependabot.yml",
    ".travis.yml",
    ".circleci",
    "azure-pipelines.yml",
    "Jenkinsfile",
    ".gitlab-ci.yml",
    "bitbucket-pipelines.yml",
    ".appveyor.yml",
    "codecov.yml",
    ".codecov.yml",
    "sonar-project.properties",
    ".drone.yml",
    "cloudbuild.yaml",
    ".buildkite",
    ".semaphore",
    ".woodpecker.yml",
    ".woodpecker",
    ".teamcity",
    "codeship-steps.yml",
    "codeship-services.yml",
    ".codeship.yml",
    "wercker.yml",
    "buddy.yml",
    ".gocd.yaml",
    "buildspec.yml",
    "renovate.json",
    ".github/renovate.json5",
    "netlify.toml",
    "vercel.json",
    ".coveralls.yml",
    ".readthedocs.yml",
    ".readthedocs.yaml",
)


def remove_ci_files(repo_dir: Path, patterns: Sequence[str] = DEFAULT_CI_PATTERNS) -> list[str]:
    """Delete every `patterns` path that exists under `repo_dir`, returning the ones
    actually removed."""
    removed: list[str] = []
    for pattern in patterns:
        path = repo_dir / pattern
        if path.is_dir():
            shutil.rmtree(path)
            removed.append(pattern)
        elif path.is_file():
            path.unlink()
            removed.append(pattern)
    return removed
