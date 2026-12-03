"""Instance-authoring commands: ingest/mirror/resplit/validate/merge/discover-tests/
check-contract/list-instances. Registered on the shared `app` (see `pqcbench.cli`) purely
as an import-time side effect."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import typer
from pydantic import ValidationError
from rich.markup import escape
from rich.table import Table

from pqcbench.authoring.contract import check_contract
from pqcbench.authoring.components import (
    ComponentMatrix,
    component_matrix,
)
from pqcbench.authoring.discover import (
    DiscoverResult,
    VariantDiscoveryError,
    discover_tests,
    discover_variant_tests,
)
from pqcbench.authoring.draft import (
    DRAFT_FILENAME,
    InstanceDraft,
    list_instance_ids,
)
from pqcbench.authoring.environments import load_environment
from pqcbench.authoring.gh_cli import gh_auth_token
from pqcbench.authoring.git_source import resolve_git_commits
from pqcbench.authoring.github_source import resolve_github_ref
from pqcbench.authoring.ingest import ingest_url, resplit_instance
from pqcbench.authoring.mirror import (
    MirrorLookup,
    SourceRef,
    ensure_mirrored,
    mirror_and_clean,
)
from pqcbench.authoring.patch_stats import instance_stats_row
from pqcbench.authoring.supplement import merge_supplement
from pqcbench.authoring.urls import GitRepoRef, parse_git_repo_url, parse_github_url
from pqcbench.authoring.validate import (
    load_instance,
    load_instance_for_discovery,
    read_provided_patch_texts,
    read_raw_diff_text,
    read_scope_paths,
    read_test_patch_text,
    validate_instance_dir,
)
from pqcbench.authoring.variant import (
    derive_variant,
    own_test_check_inputs,
    reusable_gold_passing,
)
from pqcbench.cli._app import DEFAULT_BENCH_ROOT, app, console
from pqcbench.cli.completion import _complete_path
from pqcbench.config import AuthoringSettings, EvalSettings
from pqcbench.schema import Environment, Instance


def _read_source_urls(path: Path) -> list[str]:
    lines = path.read_text().splitlines()
    return [line.strip() for line in lines if line.strip() and not line.strip().startswith("#")]


def _resolve_source(
    url: str, base: str | None, gold: str | None
) -> tuple[str | None, GitRepoRef | None]:
    """Which adapter resolves `url`: `(github_url, None)` for the GitHub adapter, or
    `(None, repo)` for a plain git repository on another host. A GitHub commit/compare/pull
    URL already names its commits, so it can't be combined with `--base`/`--gold`; a plain
    repository URL needs `--gold` (and optionally `--base`, defaulting to gold's first
    parent). A plain github.com repository URL becomes the equivalent commit/compare URL,
    so it goes through the GitHub adapter like any other GitHub source."""
    try:
        parse_github_url(url)
    except ValueError:
        pass
    else:
        if base is not None or gold is not None:
            raise ValueError(
                f"{url} already names its commits; --base/--gold only apply to a plain "
                "repository URL"
            )
        return url, None
    repo = parse_git_repo_url(url)
    if gold is None:
        raise ValueError(
            f"{url} is a repository URL, not a commit/compare/pull URL: pass --gold "
            "(and optionally --base)"
        )
    if not repo.is_github:
        return None, repo
    github_repo = f"https://github.com/{repo.owner}/{repo.repo}"
    if base is None:
        return f"{github_repo}/commit/{gold}", None
    return f"{github_repo}/compare/{base}...{gold}", None


def _resolve_commits(
    github_url: str | None, repo: GitRepoRef | None, base: str | None, gold: str | None
) -> tuple[SourceRef, str, str]:
    """`(ref, base_commit, gold_commit)` for a source `_resolve_source` already sorted out,
    through whichever adapter it picked."""
    if github_url is not None:
        ref = parse_github_url(github_url)
        resolved = resolve_github_ref(ref, source_url=github_url)
        return ref, resolved.base_commit, resolved.gold_commit
    assert repo is not None and gold is not None
    base_commit, gold_commit = resolve_git_commits(repo, gold=gold, base=base)
    return repo, base_commit, gold_commit


def _mirror_source(
    github_url: str | None,
    repo: GitRepoRef | None,
    base: str | None,
    gold: str | None,
    github_org: str,
) -> str:
    """Mirror the source into `github_org` (reusing an existing mirror branch if one's
    already there — see `ensure_mirrored`) and return a compare URL pointing at the
    mirror's `base_commit...gold_commit`, ready to pass to `ingest_url` in place of the
    original."""
    ref, base_commit, gold_commit = _resolve_commits(github_url, repo, base, gold)
    lookup: MirrorLookup = ensure_mirrored(
        ref,
        github_org=github_org,
        base_commit=base_commit,
        gold_commit=gold_commit,
    )
    verb = "reusing mirror" if lookup.reused else "mirrored"
    console.print(
        f"[green]{verb}[/green] {ref.repo_url} -> {lookup.mirror_full_name}@{lookup.branch}"
    )
    # `gold_commit`, not `lookup.commit`: mirroring preserves the original commit's SHA
    # unchanged, so the real gold commit is already reachable on the mirror by that same
    # SHA — `lookup.commit` is the cleaned branch's *current tip*, which is one commit
    # further (the CI-cleanup commit `mirror_and_clean` always adds on top) whenever no one
    # has manually enriched tests on that branch yet. The `mirror` command itself tells a
    # human to build this exact URL by hand with the gold commit's own SHA (see its printed
    # "Now: ... ingest with: ..." guidance) — this just automates that.
    return f"https://github.com/{lookup.mirror_full_name}/compare/{base_commit}...{gold_commit}"


def _plan_ingest(  # pylint: disable=too-many-arguments
    source_url: str,
    from_file: bool,
    *,
    base: str | None,
    gold: str | None,
    github_org: str | None,
    auto_mirror: bool,
    org_only: bool,
) -> tuple[str, str | None] | None:
    """`(url_to_ingest, upstream_url)` for one source, mirroring it first where needed,
    or `None` to skip it (`--org-only` in `--file` mode). `upstream_url` is the original
    repository whenever the ingested URL points at a mirror of it."""
    github_url, repo = _resolve_source(source_url, base, gold)
    if repo is not None:
        # A non-GitHub repository can't be ingested directly: the mirror is the dataset's
        # source of truth, and `repo_url` has to be cloneable by the harness with a GitHub
        # token. So it's always mirrored, whatever the org settings.
        if github_org is None:
            if from_file or not typer.confirm(
                f"{source_url} isn't on GitHub and has to be mirrored first — mirror it?"
            ):
                raise ValueError(
                    "a repository outside GitHub has to be mirrored first: pass --auto-mirror"
                )
            github_org = _github_org()
        return _mirror_source(None, repo, base, gold, github_org), repo.repo_url

    assert github_url is not None
    ref = parse_github_url(github_url)
    if github_org is None or ref.owner.lower() == github_org.lower():
        return github_url, None
    if org_only and from_file:
        console.print(f"[yellow]skipped[/yellow] {source_url} (not in {github_org})")
        return None
    if auto_mirror or (
        not from_file
        and typer.confirm(f"{source_url} isn't in {github_org} — mirror it there first?")
    ):
        return _mirror_source(github_url, None, base, gold, github_org), ref.repo_url
    return github_url, None


def _github_org() -> str:
    """`PQCBENCH_GITHUB_ORG`, or a clean CLI error if it isn't configured."""
    try:
        # false positive: pylint resolves AuthoringSettings.github_org (a plain str field)
        # to a FieldInfo under its static inference
        return str(AuthoringSettings().github_org)  # pylint: disable=no-member
    except ValidationError as exc:
        console.print(
            f"[red]{escape(str(exc))}[/red]\nSet PQCBENCH_GITHUB_ORG in .env (see .env.example)."
        )
        raise typer.Exit(code=1) from exc


@app.command()
def ingest(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    url: list[str] = typer.Argument(
        None,
        help="GitHub commit/compare/pull URL(s) to ingest, or one plain repository URL on "
        "any git host together with --gold/--base. Omit if using --file.",
    ),
    file: Path = typer.Option(
        None,
        "--file",
        "-f",
        help="Path to a file with one source URL per line ('#' comments and blank lines "
        "ignored), e.g. bench/raw_patches/sources.txt. Combined with any URL arguments.",
    ),
    bench_root: Path = typer.Option(
        None, help="Path to the bench/ directory (defaults to ./bench)."
    ),
    test_pattern: list[str] = typer.Option(
        None,
        "--test-pattern",
        help="Extra regex (in addition to the built-in defaults) matching a file path "
        "that should be classified as a test-file change. Repeatable.",
    ),
    ignore_pattern: list[str] = typer.Option(
        None,
        "--ignore-pattern",
        help="Extra regex (in addition to the built-in CI/third-party-service defaults) "
        "matching a file path to drop entirely from both gold and test patches. Repeatable.",
    ),
    auto_mirror: bool = typer.Option(
        False,
        "--auto-mirror",
        help="For any source whose owner isn't PQCBENCH_GITHUB_ORG, mirror it there "
        "automatically before ingesting (reusing an existing mirror branch, and any "
        "manual test enrichment already on it, if one's already there) instead of "
        "asking or ingesting the original directly. Applies in both URL-argument and "
        "--file mode.",
    ),
    org_only: bool = typer.Option(
        False,
        "--org-only",
        help="With --file, skip sources whose owner isn't PQCBENCH_GITHUB_ORG instead of "
        "ingesting them directly. Has no effect on URL arguments.",
    ),
    base: str = typer.Option(
        None,
        "--base",
        help="Base commit, for a plain repository URL (not a commit/compare/pull URL, "
        "which already names its commits). Defaults to --gold's first parent.",
    ),
    gold: str = typer.Option(
        None,
        "--gold",
        help="Gold commit, for a plain repository URL on any git host (e.g. "
        "git://git.tartarus.org/simon/putty.git). A non-GitHub repository is always "
        "mirrored into PQCBENCH_GITHUB_ORG first.",
    ),
) -> None:
    """Derive draft instances from GitHub commit/compare/pull URLs, or from a plain
    repository URL on any git host plus --gold/--base."""
    root = bench_root or DEFAULT_BENCH_ROOT
    # (url, from_file): the interactive mirror-or-not prompt only applies to URLs given
    # directly as arguments — a batch --file run should never block on stdin per line.
    sources: list[tuple[str, bool]] = [(u, False) for u in (url or [])]
    if file is not None:
        sources.extend((u, True) for u in _read_source_urls(file))
    if not sources:
        console.print("[red]No URLs given — pass URL arguments and/or --file.[/red]")
        raise typer.Exit(code=1)

    if (base is not None or gold is not None) and len(sources) != 1:
        console.print("[red]--base/--gold apply to exactly one repository URL.[/red]")
        raise typer.Exit(code=1)

    github_org: str | None = _github_org() if auto_mirror or org_only else None

    failures = 0
    for source_url, from_file in sources:
        try:
            plan = _plan_ingest(
                source_url,
                from_file,
                base=base,
                gold=gold,
                github_org=github_org,
                auto_mirror=auto_mirror,
                org_only=org_only,
            )
            if plan is None:
                continue
            ingest_source_url, upstream_url = plan
            result = ingest_url(
                ingest_source_url,
                root,
                extra_test_patterns=test_pattern or [],
                extra_ignore_patterns=ignore_pattern or [],
                upstream_url=upstream_url,
            )
        except (ValueError, RuntimeError) as exc:
            console.print(f"[red]FAILED[/red] {source_url}: {exc}")
            failures += 1
            continue
        todo = ", ".join(result.todo_fields) if result.todo_fields else "nothing"
        console.print(
            f"[green]ingested[/green] {result.id} -> {result.instance_dir} "
            f"(still needs: {todo})"
        )

    if failures:
        raise typer.Exit(code=1)


@app.command()
def mirror(
    url: str = typer.Argument(
        ...,
        help="Original GitHub commit/compare/pull URL to mirror, or a plain repository URL "
        "on any git host together with --gold/--base.",
    ),
    public: bool = typer.Option(
        False, "--public", help="Create the mirror repo as public instead of private."
    ),
    base: str = typer.Option(
        None, "--base", help="Base commit, for a plain repository URL (see `ingest`)."
    ),
    gold: str = typer.Option(
        None, "--gold", help="Gold commit, for a plain repository URL (see `ingest`)."
    ),
) -> None:
    """Mirror the upstream repo behind URL into PQCBENCH_GITHUB_ORG (preserving commit
    SHAs exactly), then remove CI/third-party-service files on top of the gold commit onto
    a new branch — ready for you to manually enrich tests there, commit, and push."""
    github_org = _github_org()
    try:
        github_url, repo = _resolve_source(url, base, gold)
        ref, base_commit, gold_commit = _resolve_commits(github_url, repo, base, gold)
        result = mirror_and_clean(
            ref,
            github_org=github_org,
            private=not public,
            base_commit=base_commit,
            gold_commit=gold_commit,
        )
    except (ValueError, RuntimeError) as exc:
        console.print(f"[red]FAILED[/red] {url}: {exc}")
        raise typer.Exit(code=1) from exc

    console.print(f"[green]mirrored[/green] {ref.repo_url} -> {result.mirror_url}")
    console.print(f"cleaned branch: {result.cleaned_branch} ({result.cleaned_commit})")
    if result.removed_ci_files:
        console.print(f"removed: {', '.join(result.removed_ci_files)}")
    console.print(
        f"\nNow: clone {result.mirror_url}, checkout {result.cleaned_branch}, enrich "
        "tests, commit, and push. Then ingest with:\n"
        f"  pqcbench ingest {result.mirror_url}/compare/"
        f"{result.base_commit}...<your-enriched-commit-sha>"
    )


@app.command()
def resplit(
    instance_id: list[str] = typer.Argument(
        None,
        help="Instance id(s) to resplit from their cached raw.diff. Omit with --all.",
        autocompletion=_complete_path,
    ),
    all_instances: bool = typer.Option(
        False, "--all", help="Resplit every instance under bench_root/instances/."
    ),
    bench_root: Path = typer.Option(
        None, help="Path to the bench/ directory (defaults to ./bench)."
    ),
    test_pattern: list[str] = typer.Option(
        None,
        "--test-pattern",
        help="Extra regex (in addition to the built-in defaults) matching a file path "
        "that should be classified as a test-file change. Repeatable.",
    ),
    ignore_pattern: list[str] = typer.Option(
        None,
        "--ignore-pattern",
        help="Extra regex (in addition to the built-in CI/third-party-service defaults) "
        "matching a file path to drop entirely from both gold and test patches. Repeatable.",
    ),
) -> None:
    """Re-run gold/test path splitting from an instance's cached raw.diff — entirely
    offline, no gh/network calls. Use after changing the test-path heuristic or the
    dataset schema, instead of re-ingesting from the source URL."""
    root = bench_root or DEFAULT_BENCH_ROOT
    instances_dir = root / "instances"

    if all_instances:
        # A component variant has no raw.diff of its own: it follows its parent.
        ids = [
            current_id
            for current_id in list_instance_ids(root)
            if json.loads((instances_dir / current_id / DRAFT_FILENAME).read_text()).get(
                "parent_id"
            )
            is None
        ]
    else:
        ids = list(instance_id or [])
    if not ids:
        console.print("[red]No instances to resplit — pass id(s) or --all.[/red]")
        raise typer.Exit(code=1)

    failures = 0
    for current_id in ids:
        try:
            result = resplit_instance(
                instances_dir / current_id,
                extra_test_patterns=test_pattern or [],
                extra_ignore_patterns=ignore_pattern or [],
            )
        except (FileNotFoundError, ValueError) as exc:
            console.print(f"[red]FAILED[/red] {current_id}: {exc}")
            failures += 1
            continue
        dropped = (
            f", inline Rust test module dropped from {len(result.dropped_test_module_paths)} "
            "file(s)"
            if result.dropped_test_module_paths
            else ""
        )
        console.print(
            f"[green]resplit[/green] {current_id}: "
            f"{len(result.gold_paths)} gold file(s), {len(result.test_paths)} test file(s)"
            f"{dropped}"
        )

    if failures:
        raise typer.Exit(code=1)


@app.command()
def validate(
    instance_id: list[str] = typer.Argument(
        None,
        help="Instance id(s) to validate. Omit (with --all) to validate everything.",
        autocompletion=_complete_path,
    ),
    all_instances: bool = typer.Option(
        False, "--all", help="Validate every instance under bench_root/instances/."
    ),
    bench_root: Path = typer.Option(
        None, help="Path to the bench/ directory (defaults to ./bench)."
    ),
) -> None:
    """Schema-validate one or more drafted/edited instances."""
    root = bench_root or DEFAULT_BENCH_ROOT
    instances_dir = root / "instances"

    if all_instances:
        ids = list_instance_ids(root)
    else:
        ids = list(instance_id or [])
    if not ids:
        console.print("[red]No instances to validate — pass id(s) or --all.[/red]")
        raise typer.Exit(code=1)

    table = Table(title="pqcbench validate")
    table.add_column("Instance")
    table.add_column("Status")
    table.add_column("Errors")

    any_failed = False
    for current_id in ids:
        result = validate_instance_dir(instances_dir / current_id, check_staleness=True)
        any_failed = any_failed or not result.ok
        status = "[green]OK[/green]" if result.ok else "[red]FAIL[/red]"
        table.add_row(result.id, status, "\n".join(result.errors))
    console.print(table)

    if any_failed:
        raise typer.Exit(code=1)


@app.command()
def merge(
    instance_id: list[str] = typer.Argument(
        None,
        help="Instance id(s) to merge supplement.yaml into. Omit (with --all) for all.",
        autocompletion=_complete_path,
    ),
    all_instances: bool = typer.Option(
        False, "--all", help="Merge every instance under bench_root/instances/."
    ),
    bench_root: Path = typer.Option(
        None, help="Path to the bench/ directory (defaults to ./bench)."
    ),
) -> None:
    """Overlay each instance's supplement.yaml onto its instance.json, clearing the
    now-filled entries from _todo. Run pqcbench validate afterwards to confirm."""
    root = bench_root or DEFAULT_BENCH_ROOT
    instances_dir = root / "instances"

    if all_instances:
        ids = list_instance_ids(root)
    else:
        ids = list(instance_id or [])
    if not ids:
        console.print("[red]No instances to merge — pass id(s) or --all.[/red]")
        raise typer.Exit(code=1)

    for current_id in ids:
        filled = merge_supplement(instances_dir / current_id)
        if filled:
            console.print(f"[green]merged[/green] {current_id}: {', '.join(filled)}")
        else:
            console.print(f"[yellow]nothing to merge[/yellow] {current_id}")


def _warn_about_variant_result(
    fail_to_pass: tuple[str, ...], none_to_pass: tuple[str, ...]
) -> None:
    """What a variant's measured lists say about its hole, printed for the author to judge:
    no failing test means nothing grades the component (an untested component, or a hole that
    leaves it implemented elsewhere); tests with no result are still graded, but can't be
    attributed to the component (see `components.ComponentMatrix`)."""
    if not fail_to_pass:
        console.print(
            "[red]No test fails with this component stubbed: nothing would grade it. Either "
            "no test exercises it (add an enrichment.patch) or the hole leaves its "
            "implementation in place somewhere.[/red]"
        )
    if none_to_pass:
        console.print(
            f"[yellow]{len(none_to_pass)} test(s) reported no result with the hole applied. "
            "They stay in fail_to_pass (they are graded), but component-matrix treats them as "
            "unattributed: if a stub aborts the test process (a Go panic, a C abort), every "
            "test after it reports nothing, whether or not it uses this component.[/yellow]"
        )


def _run_discovery(
    instance: Instance,
    instance_dir: Path,
    env: Environment,
    *,
    remeasure_gold: bool,
) -> DiscoverResult:
    """Run the right discovery for `instance` against the real Docker daemon: the base and
    gold checkpoints for a whole migration, the stubbed and gold ones for a component
    variant (reusing the parent's gold results when `reusable_gold_passing` allows)."""
    raw_diff_text = read_raw_diff_text(instance, instance_dir)
    gold_patch_text = (instance_dir / instance.gold_patch_path).read_text()
    test_patch_text = read_test_patch_text(instance, instance_dir)

    # Deferred: the docker SDK is an `eval`-extra dependency, not needed for authoring/
    # validation commands, and importing it costs real startup time.
    from pqcbench.docker.client import RealDockerClient  # pylint: disable=import-outside-toplevel

    if instance.parent_id is None:
        return discover_tests(
            instance,
            env,
            RealDockerClient(),
            raw_diff_text=raw_diff_text,
            gold_patch_text=gold_patch_text,
            test_patch_text=test_patch_text,
            github_token=gh_auth_token(),
        )

    gold_passing = None if remeasure_gold else reusable_gold_passing(instance, instance_dir)
    console.print(
        "reusing the parent's gold-checkpoint results"
        if gold_passing is not None
        else "measuring the gold checkpoint (the parent's can't be reused here)"
    )
    parent_gold_patch_text, hole_patch_text = read_provided_patch_texts(instance, instance_dir)
    adds_test_files, parent_tests = own_test_check_inputs(instance, instance_dir)
    try:
        result = discover_variant_tests(
            instance,
            env,
            RealDockerClient(),
            raw_diff_text=raw_diff_text,
            gold_patch_text=gold_patch_text,
            parent_gold_patch_text=parent_gold_patch_text,
            hole_patch_text=hole_patch_text,
            test_patch_text=test_patch_text,
            gold_passing=gold_passing,
            parent_tests=parent_tests,
            adds_test_files=adds_test_files,
            github_token=gh_auth_token(),
        )
    except VariantDiscoveryError as exc:
        console.print(f"[red]{escape(str(exc))}[/red]")
        raise typer.Exit(code=1) from exc
    _warn_about_variant_result(result.fail_to_pass, result.none_to_pass)
    return result


@app.command("discover-tests")
def discover_tests_cmd(
    instance_id: str = typer.Argument(
        ...,
        help="Instance id to discover fail_to_pass/pass_to_pass for.",
        autocompletion=_complete_path,
    ),
    remeasure_gold: bool = typer.Option(
        False,
        "--remeasure-gold",
        help="Component variants only: run the gold checkpoint instead of reusing the "
        "parent's measured results (the default whenever those are provably the same).",
    ),
    bench_root: Path = typer.Option(
        None, help="Path to the bench/ directory (defaults to ./bench)."
    ),
) -> None:
    """Empirically determine fail_to_pass/pass_to_pass by running the test suite before and
    after the gold patch, in an isolated Docker container, and write the result straight
    into instance.json — these two fields are measured, not authored. For a component
    variant the first checkpoint is the tree with its component stubbed out."""
    root = bench_root or DEFAULT_BENCH_ROOT
    instance_dir = root / "instances" / instance_id

    try:
        instance = load_instance_for_discovery(instance_dir)
    except ValidationError as exc:
        console.print(
            f"[red]{escape(str(exc))}[/red]\nFix instance.json (or run pqcbench merge) first."
        )
        raise typer.Exit(code=1) from exc

    try:
        env = load_environment(instance_dir)
    except FileNotFoundError as exc:
        console.print(f"[red]{escape(str(exc))}[/red]")
        raise typer.Exit(code=1) from exc

    console.print(
        f"Discovering tests for {instance_id} (builds/runs Docker containers — may take a while)..."
    )
    result = _run_discovery(instance, instance_dir, env, remeasure_gold=remeasure_gold)

    if result.unnamed_tests:
        console.print(
            f"[yellow]{result.unnamed_tests} test(s) in the reports have no classname and were "
            "skipped: they can't be graded. Rust doc tests come through this way, which is "
            "fine (an agent's file won't carry gold's doc comments). A top-level #[test] of an "
            "integration-test file does too, and that is not: put such tests in a `mod`, or "
            "have the test_command label each test target (see rpgp's environment.yaml).[/yellow]"
        )
    if not result.fail_to_pass:
        console.print(
            "[yellow]No fail_to_pass tests found — check test_patch/gold_patch/"
            "environment.yaml are correct before trusting this result.[/yellow]"
        )

    draft = InstanceDraft.model_validate_json((instance_dir / DRAFT_FILENAME).read_text())
    draft.model_copy(
        update={
            "fail_to_pass": list(result.fail_to_pass),
            "none_to_pass": list(result.none_to_pass),
            "pass_to_pass": list(result.pass_to_pass),
            "discovery_fingerprint": result.discovery_fingerprint,
            "todo": [field for field in draft.todo if field != "fail_to_pass"],
        }
    ).write(instance_dir)

    true_f2p = len(result.fail_to_pass) - len(result.none_to_pass)
    console.print(
        f"[green]fail_to_pass[/green]: {len(result.fail_to_pass)} test(s) "
        f"({true_f2p} existing + {len(result.none_to_pass)} new [none_to_pass])"
    )
    console.print(f"[green]pass_to_pass[/green]: {len(result.pass_to_pass)} test(s)")


@app.command("derive-variant")
def derive_variant_cmd(
    parent_id: str = typer.Argument(
        ...,
        help="Whole-migration instance with a components.yaml.",
        autocompletion=_complete_path,
    ),
    component: str = typer.Argument(..., help="Component id from the parent's components.yaml."),
    force: bool = typer.Option(
        False,
        "--force",
        help="Regenerate an existing variant (drops its measured test lists).",
    ),
    bench_root: Path = typer.Option(
        None, help="Path to the bench/ directory (defaults to ./bench)."
    ),
) -> None:
    """Write the component variant of PARENT_ID for COMPONENT: an instance whose agent
    re-implements that one component while the rest of the parent's gold patch is provided.
    Derives gold.patch (the reversed hole patch) and instance.json from the parent; run
    `pqcbench discover-tests` on the new id afterwards to measure its test lists."""
    root = bench_root or DEFAULT_BENCH_ROOT
    try:
        variant_dir = derive_variant(root, parent_id, component, force=force)
    except (ValueError, FileNotFoundError, FileExistsError, ValidationError) as exc:
        console.print(f"[red]{escape(str(exc))}[/red]")
        raise typer.Exit(code=1) from exc
    console.print(f"[green]derived[/green] {variant_dir.name}")
    console.print(
        f"Next: review {variant_dir / 'instance.json'}. The variant uses the parent's "
        "environment.yaml; to narrow what tests run, copy it here and edit test_command. Then "
        f"`pqcbench discover-tests {variant_dir.name}`."
    )


@app.command("check-variant")
def check_variant_cmd(
    instance_id: str = typer.Argument(
        ...,
        help="Component variant whose own solution to score.",
        autocompletion=_complete_path,
    ),
    bench_root: Path = typer.Option(
        None, help="Path to the bench/ directory (defaults to ./bench)."
    ),
) -> None:
    """Score a component variant's own solution, its gold.patch (the reversed hole), through
    the real scorer in Docker, exactly as an agent's submission would be: the parent's gold
    patch and the hole applied first, then the solution, then the held-out tests. It must be
    correct, which shows the hole and its reverse round-trip, the solution stays inside the
    scope guard, and every measured fail_to_pass/pass_to_pass test passes. Run it after
    `discover-tests`. Writes nothing."""
    root = bench_root or DEFAULT_BENCH_ROOT
    instance_dir = root / "instances" / instance_id
    try:
        instance = load_instance(instance_dir)
        env = load_environment(instance_dir)
    except (ValidationError, FileNotFoundError) as exc:
        console.print(
            f"[red]{escape(str(exc))}[/red]\nRun `pqcbench discover-tests {instance_id}` first."
        )
        raise typer.Exit(code=1) from exc
    if instance.parent_id is None:
        console.print(f"[red]{instance_id} is not a component variant.[/red]")
        raise typer.Exit(code=1)

    # Deferred: same rationale as discover-tests-cmd above.
    from pqcbench.docker.client import RealDockerClient  # pylint: disable=import-outside-toplevel
    from pqcbench.scorer.patch_scorer import score_patch  # pylint: disable=import-outside-toplevel

    console.print(
        f"Scoring {instance_id}'s own solution (builds/runs Docker containers — may take a "
        "while)..."
    )
    result = score_patch(
        instance,
        env,
        RealDockerClient(),
        agent_patch_text=(instance_dir / instance.gold_patch_path).read_text(),
        test_patch_text=read_test_patch_text(instance, instance_dir),
        github_token=gh_auth_token(),
        provided_patch_texts=read_provided_patch_texts(instance, instance_dir),
        scope_paths=read_scope_paths(instance, instance_dir),
    )
    console.print(result.explanation)
    if not result.correct:
        console.print(
            f"[red]the variant's own solution is not accepted ({result.rejection_reason})[/red]"
        )
        raise typer.Exit(code=1)
    console.print("[green]solution OK[/green]: the variant is solvable through the real scorer")


def _matrix_table(parent_id: str, variants: list[Instance], matrix: ComponentMatrix) -> Table:
    table = Table(title=f"{parent_id}: {len(variants)} component variant(s)")
    for column in (
        "Component",
        "Role",
        "Fails with hole",
        "Isolating",
        "Shared",
        "Unattributed",
        "Own tests",
    ):
        table.add_column(column)
    for variant in sorted(variants, key=lambda v: v.component or ""):
        name = variant.component or ""
        failing = len(matrix.failing_by_component[name])
        isolating = len(matrix.isolating[name])
        role = variant.component_role.value if variant.component_role else "-"
        table.add_row(
            name,
            role,
            str(failing),
            str(isolating),
            str(failing - isolating),
            str(len(matrix.unattributed[name])),
            str(len(matrix.own[name])),
        )
    return table


@app.command("component-matrix")
def component_matrix_cmd(
    parent_id: str = typer.Argument(
        ...,
        help="Whole-migration instance whose component variants to compare.",
        autocompletion=_complete_path,
    ),
    bench_root: Path = typer.Option(
        None, help="Path to the bench/ directory (defaults to ./bench)."
    ),
) -> None:
    """Compare the measured fail_to_pass of PARENT_ID's component variants: which tests pin
    down one component alone, which several share, which components the tests can't tell
    apart, and which of the parent's fail_to_pass tests belong to no component. Reads
    instance.json only; nothing is run."""
    root = bench_root or DEFAULT_BENCH_ROOT
    instances_dir = root / "instances"
    try:
        parent = load_instance_for_discovery(instances_dir / parent_id)
        variants = [
            variant
            for variant_id in list_instance_ids(root)
            if (variant := load_instance_for_discovery(instances_dir / variant_id)).parent_id
            == parent_id
        ]
        matrix = component_matrix(parent, variants)
    except (ValueError, FileNotFoundError, ValidationError) as exc:
        console.print(f"[red]{escape(str(exc))}[/red]")
        raise typer.Exit(code=1) from exc
    if not variants:
        console.print(f"[yellow]{parent_id} has no component variants yet.[/yellow]")
        raise typer.Exit(code=1)

    console.print(_matrix_table(parent_id, variants, matrix))
    for group in matrix.identical:
        console.print(
            f"[yellow]the tests cannot tell {', '.join(group)} apart[/yellow] (same "
            "fail_to_pass): merge them or add tests"
        )
    if matrix.uncovered:
        console.print(
            f"[yellow]{len(matrix.uncovered)} of the parent's {len(parent.fail_to_pass)} "
            "fail_to_pass test(s) are attributed to no component[/yellow] (they fail under no "
            "hole, or only ever reported nothing: registration/glue, a component not split "
            "out, or a stub that aborts the test process)"
        )


@app.command("check-contract")
def check_contract_cmd(
    instance_id: str = typer.Argument(
        ...,
        help="Instance id whose contract_test_path to check.",
        autocompletion=_complete_path,
    ),
    bench_root: Path = typer.Option(
        None, help="Path to the bench/ directory (defaults to ./bench)."
    ),
) -> None:
    """Confirm an instance's contract_test_path patch actually compiles and passes against
    gold_patch — the guarantee that lets it be trusted as a hint shown to the agent. Doesn't
    write anything; contract_test_path never contributes to fail_to_pass/pass_to_pass."""
    root = bench_root or DEFAULT_BENCH_ROOT
    instance_dir = root / "instances" / instance_id

    try:
        instance = load_instance_for_discovery(instance_dir)
    except ValidationError as exc:
        console.print(
            f"[red]{escape(str(exc))}[/red]\nFix instance.json (or run pqcbench merge) first."
        )
        raise typer.Exit(code=1) from exc

    if instance.contract_test_path is None:
        console.print(
            f"[yellow]{instance_id} has no contract_test_path — nothing to check.[/yellow]"
        )
        raise typer.Exit(code=1)

    try:
        env = load_environment(instance_dir)
    except FileNotFoundError as exc:
        console.print(f"[red]{escape(str(exc))}[/red]")
        raise typer.Exit(code=1) from exc

    gold_patch_text = (instance_dir / instance.gold_patch_path).read_text()
    contract_patch_text = (instance_dir / instance.contract_test_path).read_text()

    # Deferred: same rationale as discover-tests-cmd above.
    from pqcbench.docker.client import RealDockerClient  # pylint: disable=import-outside-toplevel

    console.print(
        f"Checking contract test for {instance_id} "
        "(builds/runs Docker containers — may take a while)..."
    )
    try:
        result = check_contract(
            instance,
            env,
            RealDockerClient(),
            gold_patch_text=gold_patch_text,
            contract_patch_text=contract_patch_text,
            test_patch_text=read_test_patch_text(instance, instance_dir),
            github_token=gh_auth_token(),
        )
    except ValueError as exc:
        console.print(f"[red]{escape(str(exc))}[/red]")
        raise typer.Exit(code=1) from exc

    for test_id, passed in sorted(result.results.items()):
        status = "[green]PASS[/green]" if passed else "[red]FAIL[/red]"
        console.print(f"  {status} {test_id}")

    if result.passed:
        console.print(f"[green]contract OK[/green]: {len(result.test_ids)} test(s) passed")
    else:
        console.print("[red]contract FAILED[/red] against gold_patch")
        raise typer.Exit(code=1)


@app.command("list-instances")
def list_instances(
    bench_root: Path = typer.Option(
        None, help="Path to the bench/ directory (defaults to ./bench)."
    ),
) -> None:
    """List every drafted/frozen instance under bench_root/instances/."""
    root = bench_root or DEFAULT_BENCH_ROOT
    ids = list_instance_ids(root)

    table = Table(title=f"{len(ids)} instance(s)")
    table.add_column("Id")
    for current_id in ids:
        table.add_row(current_id)
    console.print(table)


@app.command("instance-stats")
def instance_stats(
    bench_root: Path = typer.Option(
        None, help="Path to the bench/ directory (defaults to ./bench)."
    ),
    output: Path = typer.Option(
        None,
        help="CSV to write (defaults to <results_dir>/instances.csv). `pqcbench campaign "
        "analyze` writes the same columns for a campaign's own instances.",
    ),
) -> None:
    """Per-instance size of the gold patch (files, new files, hunks, lines added/removed —
    dependency manifest/lock files excluded) plus its test counts, for describing
    instance complexity in a write-up."""
    root = bench_root or DEFAULT_BENCH_ROOT
    rows = [
        instance_stats_row(root / "instances" / instance_id)
        for instance_id in list_instance_ids(root)
    ]

    table = Table(title=f"{len(rows)} instance(s) — gold patch size (dependency files excluded)")
    for column in ("Id", "Files", "New", "Hunks", "+Lines", "-Lines", "F2P", "P2P"):
        table.add_column(column, justify="left" if column == "Id" else "right")
    for row in rows:
        table.add_row(
            *(
                str(row[key])
                for key in (
                    "instance_id",
                    "gold_files",
                    "gold_new_files",
                    "gold_hunks",
                    "gold_lines_added",
                    "gold_lines_removed",
                    "fail_to_pass",
                    "pass_to_pass",
                )
            )
        )
    console.print(table)

    if rows:
        csv_path = output or EvalSettings().results_dir / "instances.csv"
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with csv_path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        console.print(f"CSV: {csv_path}")
