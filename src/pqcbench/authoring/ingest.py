"""Orchestrates instance authoring: a GitHub URL -> resolved commits/diff -> a draft
instance (`raw.diff`, `gold.patch`, `test.patch`, `instance.json`) under
`bench/instances/<id>/`, ready for a human to fill in the gaps `pqcbench validate` will
check.

`raw.diff` is the full diff exactly as fetched from GitHub, cached before any gold/test
splitting. It's what makes `resplit_instance` possible: re-run the gold/test path
heuristic (e.g. after changing `DEFAULT_TEST_PATTERNS` or the dataset schema) straight from
the cached diff, without calling `gh`/GitHub again — so an instance stays reproducible even
if the source commit, branch, or repo later disappears or goes private.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from pqcbench.authoring.crypto_detect import detect_crypto_change
from pqcbench.authoring.diff_split import DiffSplit, split_diff
from pqcbench.authoring.draft import (
    DRAFT_FILENAME,
    ENVIRONMENT_FILENAME,
    RAW_DIFF_FILENAME,
    InstanceDraft,
)
from pqcbench.authoring.github_source import GhClient, resolve_github_ref
from pqcbench.authoring.supplement import Supplement
from pqcbench.authoring.urls import parse_github_url

_EXTENSION_LANGUAGES: dict[str, str] = {
    ".java": "java",
    ".kt": "kotlin",
    ".go": "go",
    ".rs": "rust",
    ".py": "python",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".js": "javascript",
    ".jsx": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".mts": "typescript",
    ".cts": "typescript",
    ".rb": "ruby",
    ".c": "c",
    ".h": "c",
    ".cpp": "cpp",
    ".hpp": "cpp",
    ".cs": "csharp",
    ".swift": "swift",
    ".php": "php",
}

_TODO = "TODO"

_ENVIRONMENT_SCAFFOLD = """\
# yaml-language-server: $schema=../../../schemas/environment.schema.json
id: TODO
description: TODO
base_image: TODO
test_command: TODO
"""


class IngestResult(BaseModel):
    """Where `ingest_url` wrote a draft instance, and what still needs manual review."""

    model_config = ConfigDict(frozen=True)

    id: str
    instance_dir: Path
    todo_fields: tuple[str, ...]


def derive_id(repo: str, gold_commit: str) -> str:
    """`<repo-slug>-<short-sha>`, sanitized to the dataset schema's kebab-case id format."""
    slug = re.sub(r"[^a-z0-9]+", "-", repo.lower()).strip("-")
    return f"{slug}-{gold_commit[:8]}"


def guess_languages(paths: Sequence[str]) -> list[str]:
    """Every distinct language among `paths`' file extensions (per `_EXTENSION_LANGUAGES`,
    which only lists real programming/scripting languages — no markup/doc/data formats like
    Markdown, HTML, YAML, or JSON, since those aren't "the language of the migration" even
    when a patch happens to touch a `.yaml` config file alongside it), most-common first
    with alphabetical tie-break for determinism. Empty if none match a known extension —
    common for a migration that's just config, not code."""
    counts = Counter(
        lang for path in paths if (lang := _EXTENSION_LANGUAGES.get(Path(path).suffix))
    )
    return [lang for lang, _ in sorted(counts.items(), key=lambda item: (-item[1], item[0]))]


def ingest_url(  # pylint: disable=too-many-arguments,too-many-locals
    url: str,
    bench_root: Path,
    *,
    instance_id: str | None = None,
    extra_test_patterns: Sequence[str] = (),
    extra_ignore_patterns: Sequence[str] = (),
    gh: GhClient | None = None,
    upstream_url: str | None = None,
) -> IngestResult:
    """Resolve `url` (a GitHub commit/compare/pull URL) into a draft instance under
    `bench_root/instances/<id>/`: `gold.patch`, `test.patch`, `instance.json`, an empty
    `supplement.yaml` scaffold for the fields that need a human (see `pqcbench merge`), and
    an `environment.yaml` scaffold with `TODO` placeholders — unlike `supplement.yaml`'s
    fields, an environment spec is always required, so `ingest` writes its scaffold upfront
    rather than waiting for a human to drop the file in later. `upstream_url` records the
    original repository when `url` points at a mirror of it (see `Instance.upstream_url`)."""
    ref = parse_github_url(url)
    resolved = resolve_github_ref(ref, source_url=url, gh=gh)
    diff_split = split_diff(
        resolved.diff_text,
        extra_test_patterns=extra_test_patterns,
        extra_ignore_patterns=extra_ignore_patterns,
    )

    if not diff_split.gold_paths and not diff_split.test_paths:
        raise ValueError(f"{url} resolved to an empty diff")

    final_id = instance_id or derive_id(ref.repo, resolved.gold_commit)
    instance_dir = bench_root / "instances" / final_id
    instance_dir.mkdir(parents=True, exist_ok=True)
    (instance_dir / RAW_DIFF_FILENAME).write_text(resolved.diff_text)
    (instance_dir / "gold.patch").write_text(diff_split.gold_patch)
    (instance_dir / "test.patch").write_text(diff_split.test_patch)

    languages = guess_languages(diff_split.gold_paths)
    crypto_change = detect_crypto_change(diff_split.gold_patch)

    # environment/bucket are judgment calls; fail_to_pass/pass_to_pass can only be known by
    # actually running the test suite (the Docker harness, not yet built) — none of these
    # are guessable from diff text, so they always need a human/harness, not just when
    # detection happens to come up empty like languages/crypto_change below.
    todo_fields = ["environment", "bucket", "fail_to_pass"]
    if not languages:
        todo_fields.insert(0, "languages")
    if not (crypto_change.before or crypto_change.after):
        todo_fields.append("crypto_change")

    draft = InstanceDraft(
        id=final_id,
        repo_url=resolved.repo_url,
        languages=languages,
        base_commit=resolved.base_commit,
        gold_commit=resolved.gold_commit,
        gold_patch_path="gold.patch",
        test_patch_path="test.patch",
        problem_statement=resolved.problem_statement_draft,
        bucket=_TODO,
        crypto_change=crypto_change,
        source_url=resolved.source_url,
        upstream_url=upstream_url,
        _todo=todo_fields,
        _gold_paths=list(diff_split.gold_paths),
        _test_paths=list(diff_split.test_paths),
        _test_patterns=list(extra_test_patterns),
        _ignore_patterns=list(extra_ignore_patterns),
    )
    draft.write(instance_dir)
    Supplement().write(instance_dir)
    (instance_dir / ENVIRONMENT_FILENAME).write_text(_ENVIRONMENT_SCAFFOLD)

    return IngestResult(id=final_id, instance_dir=instance_dir, todo_fields=tuple(todo_fields))


def _union(recorded: Sequence[str], extra: Sequence[str]) -> list[str]:
    """`recorded` then any of `extra` not already in it, order preserved."""
    return [*recorded, *(pattern for pattern in extra if pattern not in recorded)]


def resplit_instance(
    instance_dir: Path,
    extra_test_patterns: Sequence[str] = (),
    extra_ignore_patterns: Sequence[str] = (),
) -> DiffSplit:
    """Re-run gold/test path splitting on `instance_dir`'s cached `raw.diff`, rewriting
    `gold.patch`/`test.patch` and the `_gold_paths`/`_test_paths` bookkeeping in
    `instance.json` in place. Every other field (including human-filled-in ones like
    `bucket`) and the sibling `environment.yaml` are left untouched. Entirely offline — no
    `gh`/network calls.

    The split uses the patterns recorded at ingest (`_test_patterns`/`_ignore_patterns`)
    plus any `extra_*` passed here, and records the union: a `--test-pattern` given at
    ingest (pdfsign's held-out `internal/testpki/` helper) otherwise silently stopped
    applying the next time anything resplit the instance.

    Raises `FileNotFoundError` for instances ingested before raw-diff caching existed.
    """
    draft = InstanceDraft.model_validate(json.loads((instance_dir / DRAFT_FILENAME).read_text()))
    if draft.parent_id is not None:
        raise ValueError(
            f"{draft.id} is a component variant: it has no raw.diff or test/gold split of its "
            f"own. Resplit {draft.parent_id}, then `pqcbench derive-variant {draft.parent_id} "
            f"{draft.component} --force`."
        )
    raw_diff_path = instance_dir / RAW_DIFF_FILENAME
    if not raw_diff_path.is_file():
        raise FileNotFoundError(
            f"{raw_diff_path} not found; re-run `pqcbench ingest` for this instance to "
            "cache its raw diff before it can be resplit offline"
        )

    test_patterns = _union(draft.test_patterns, extra_test_patterns)
    ignore_patterns = _union(draft.ignore_patterns, extra_ignore_patterns)

    diff_split = split_diff(
        raw_diff_path.read_text(),
        extra_test_patterns=test_patterns,
        extra_ignore_patterns=ignore_patterns,
    )
    (instance_dir / "gold.patch").write_text(diff_split.gold_patch)
    (instance_dir / "test.patch").write_text(diff_split.test_patch)

    draft.model_copy(
        update={
            "gold_paths": list(diff_split.gold_paths),
            "test_paths": list(diff_split.test_paths),
            "test_patterns": test_patterns,
            "ignore_patterns": ignore_patterns,
        }
    ).write(instance_dir)

    return diff_split
