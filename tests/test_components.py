"""Unit tests for the pure component-variant helpers: `components.yaml` loading, reversing a
hole patch, the variant problem statement, and the matrix comparing a parent's variants."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest
from pydantic import HttpUrl

from pqcbench.authoring.components import (
    COMPONENTS_FILENAME,
    component_matrix,
    find_component,
    hole_file_paths,
    load_component_spec,
    reverse_patch,
    variant_problem_statement,
)
from pqcbench.schema import (
    Component,
    ComponentRole,
    ComponentSpec,
    Instance,
    MigrationBucket,
    component_variant_id,
)

_SHA_A = "a" * 40
_SHA_B = "b" * 40


def _git(repo: Path, *args: str) -> str:
    env = {
        **os.environ,
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_SYSTEM": os.devnull,
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": "t@example.org",
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@example.org",
    }
    result = subprocess.run(
        ["git", *args], cwd=repo, env=env, check=True, capture_output=True, text=True
    )
    return result.stdout


def _snapshot(repo: Path) -> dict[str, tuple[bytes, int]]:
    return {
        str(path.relative_to(repo)): (path.read_bytes(), path.stat().st_mode & 0o111)
        for path in sorted(repo.rglob("*"))
        if path.is_file() and ".git" not in path.relative_to(repo).parts
    }


def _round_trip(tmp_path: Path, before: dict[str, str | None], after: dict[str, str | None]):
    """Build a repo holding `before`, turn it into `after` (None deletes a file), and check
    that `reverse_patch` of the resulting diff, applied to `after`, restores `before`
    exactly — the same result `git apply -R` gives."""
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    for name, content in before.items():
        assert content is not None
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / name).write_text(content)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "before")
    original = _snapshot(repo)

    for name, content in after.items():
        if content is None:
            (repo / name).unlink()
        else:
            (repo / name).parent.mkdir(parents=True, exist_ok=True)
            (repo / name).write_text(content)
    _git(repo, "add", "-A")
    patch = _git(repo, "diff", "--cached", "--binary")
    assert patch

    inverse = reverse_patch(patch)
    (repo / "inverse.patch").write_text(inverse)
    _git(repo, "apply", "--index", "inverse.patch")
    (repo / "inverse.patch").unlink()
    assert _snapshot(repo) == original
    return patch, inverse


def test_reverse_patch_modifies_a_file_with_several_hunks(tmp_path: Path) -> None:
    body = "".join(f"line {n}\n" for n in range(1, 41))
    changed = body.replace("line 3\n", "line three\nextra\n").replace("line 35\n", "")
    _round_trip(tmp_path, {"a.txt": body}, {"a.txt": changed})


def test_reverse_patch_handles_new_deleted_and_renamed_files(tmp_path: Path) -> None:
    _, inverse = _round_trip(
        tmp_path,
        {"keep.txt": "keep\n", "gone.txt": "gone\nsoon\n", "old/name.txt": "same\ncontent\nhere\n"},
        {
            "keep.txt": "keep\n",
            "gone.txt": None,
            "new.txt": "fresh\n",
            "new/name.txt": "same\ncontent\nhere\n",
            "old/name.txt": None,
        },
    )
    assert "deleted file mode" in inverse
    assert "new file mode" in inverse


def test_reverse_patch_keeps_a_missing_trailing_newline(tmp_path: Path) -> None:
    _round_trip(tmp_path, {"a.txt": "one\ntwo"}, {"a.txt": "one\ntwo\nthree"})
    (tmp_path / "second").mkdir()
    _round_trip(tmp_path / "second", {"a.txt": "one\ntwo\n"}, {"a.txt": "one\ntwo"})


def test_reverse_patch_does_not_mistake_a_removed_dash_line_for_a_header(tmp_path: Path) -> None:
    # The removed line is `-- a comment`, so its diff line is `--- a comment`.
    _round_trip(
        tmp_path,
        {"q.sql": "select 1;\n-- a comment\nselect 2;\n"},
        {"q.sql": "select 1;\nselect 2;\n"},
    )


def test_reverse_patch_swaps_a_mode_change(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    (repo / "run.sh").write_text("echo hi\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "before")
    (repo / "run.sh").chmod(0o755)
    _git(repo, "add", "-A")
    patch = _git(repo, "diff", "--cached")
    inverse = reverse_patch(patch)
    assert "old mode 100755" in inverse and "new mode 100644" in inverse


def test_reverse_patch_is_its_own_inverse() -> None:
    patch = (
        "diff --git a/f.txt b/f.txt\n"
        "index 1111111..2222222 100644\n"
        "--- a/f.txt\n"
        "+++ b/f.txt\n"
        "@@ -1,3 +1,3 @@ context\n"
        " keep\n"
        "-old\n"
        "+new\n"
        " end\n"
    )
    assert reverse_patch(reverse_patch(patch)) == patch


def test_reverse_patch_swaps_ranges_and_markers() -> None:
    patch = (
        "diff --git a/f.txt b/f.txt\n"
        "--- a/f.txt\n"
        "+++ b/f.txt\n"
        "@@ -4,2 +4,3 @@ ctx\n"
        " a\n"
        "+b\n"
        " c\n"
    )
    assert reverse_patch(patch) == (
        "diff --git a/f.txt b/f.txt\n"
        "--- a/f.txt\n"
        "+++ b/f.txt\n"
        "@@ -4,3 +4,2 @@ ctx\n"
        " a\n"
        "-b\n"
        " c\n"
    )


@pytest.mark.parametrize(
    "patch, message",
    [
        ("diff --git a/x b/x\nGIT binary patch\nliteral 1\n", "binary"),
        ("diff --git a/x b/x\nBinary files a/x and b/x differ\n", "binary"),
        ("diff --git a/x b/x\ncopy from x\ncopy to y\n", "copies"),
        ("diff --git a/x b/x\n--- a/x\n+++ b/x\n@@ -1,2 +1,2 @@\n a\n", "middle of a hunk"),
        ("diff --git a/x b/x\n--- a/x\n+++ b/x\n@@ -1,2 +1,2 @@\n a\n!b\n", "unexpected line"),
    ],
)
def test_reverse_patch_rejects_what_it_cannot_reverse(patch: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        reverse_patch(patch)


def test_reverse_patch_rejects_a_minus_header_without_a_plus_header() -> None:
    with pytest.raises(ValueError, match="not followed by"):
        reverse_patch("diff --git a/x b/x\n--- a/x\n")


def test_reverse_patch_puts_the_new_path_first_for_a_created_file() -> None:
    patch = (
        "diff --git a/n.txt b/n.txt\n"
        "new file mode 100644\n"
        "index 0000000..1111111\n"
        "--- /dev/null\n"
        "+++ b/n.txt\n"
        "@@ -0,0 +1 @@\n"
        "+hi\n"
    )
    assert reverse_patch(patch) == (
        "diff --git a/n.txt b/n.txt\n"
        "deleted file mode 100644\n"
        "index 1111111..0000000\n"
        "--- a/n.txt\n"
        "+++ /dev/null\n"
        "@@ -1 +0,0 @@\n"
        "-hi\n"
    )


def test_reverse_patch_of_empty_text_is_empty() -> None:
    assert reverse_patch("") == ""


_SPEC_YAML = """\
components:
  - id: keygen
    role: keygen
    description: Key pair generation.
    hole_patch_path: holes/keygen.patch
  - id: ntt
    description: The number-theoretic transform.
    hole_patch_path: holes/ntt.patch
"""


def test_load_component_spec_and_find_component(tmp_path: Path) -> None:
    (tmp_path / COMPONENTS_FILENAME).write_text(_SPEC_YAML)
    spec = load_component_spec(tmp_path)
    assert [component.id for component in spec.components] == ["keygen", "ntt"]
    assert find_component(spec, "ntt").role is None
    assert find_component(spec, "keygen").role is ComponentRole.KEYGEN
    with pytest.raises(ValueError, match=r"no component 'decaps'.*have: keygen, ntt"):
        find_component(spec, "decaps")


def test_load_component_spec_requires_the_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="components.yaml"):
        load_component_spec(tmp_path)


def test_variant_problem_statement_extends_the_parents() -> None:
    component = Component(
        id="keygen",
        role=ComponentRole.KEYGEN,
        description="Generating a key pair.",
        hole_patch_path="holes/keygen.patch",
    )
    statement = variant_problem_statement("Add ML-KEM-768.\n", component)
    assert statement.startswith("Add ML-KEM-768.\n\n")
    assert "`keygen` part. Generating a key pair." in statement
    assert "stubs" in statement


def _instance(
    id_: str, fail_to_pass: list[str], *, parent: str | None = None, component: str | None = None
) -> Instance:
    fields: dict[str, object] = {}
    if parent is not None and component is not None:
        fields = {
            "parent_id": parent,
            "component": component,
            "hole_patch_path": f"../{parent}/holes/{component}.patch",
        }
    return Instance.model_validate(
        {
            "id": id_,
            "repo_url": HttpUrl("https://github.com/o/r"),
            "languages": ["rust"],
            "base_commit": _SHA_A,
            "gold_commit": _SHA_B,
            "gold_patch_path": "gold.patch",
            "test_patch_path": "test.patch",
            "problem_statement": "Add ML-KEM.",
            "bucket": MigrationBucket.NATIVE,
            "fail_to_pass": fail_to_pass,
        }
        | fields
    )


def test_component_matrix_finds_isolating_shared_identical_and_uncovered_tests() -> None:
    parent = _instance("lib", ["t_keygen", "t_encaps", "t_decaps", "t_roundtrip", "t_glue"])
    variants = [
        _instance(
            component_variant_id("lib", "keygen"),
            ["t_keygen", "t_roundtrip"],
            parent="lib",
            component="keygen",
        ),
        _instance(
            component_variant_id("lib", "encaps"),
            ["t_encaps", "t_roundtrip"],
            parent="lib",
            component="encaps",
        ),
        _instance(
            component_variant_id("lib", "decaps"),
            ["t_decaps", "t_roundtrip"],
            parent="lib",
            component="decaps",
        ),
    ]

    matrix = component_matrix(parent, variants)

    assert matrix.isolating == {
        "keygen": frozenset({"t_keygen"}),
        "encaps": frozenset({"t_encaps"}),
        "decaps": frozenset({"t_decaps"}),
    }
    assert matrix.shared == {"t_roundtrip": ("decaps", "encaps", "keygen")}
    assert matrix.identical == ()
    assert matrix.uncovered == frozenset({"t_glue"})
    assert matrix.failing_by_component["keygen"] == frozenset({"t_keygen", "t_roundtrip"})


def test_component_matrix_groups_components_the_tests_cannot_tell_apart() -> None:
    parent = _instance("lib", ["t1", "t2"])
    variants = [
        _instance("lib-x-a", ["t1", "t2"], parent="lib", component="a"),
        _instance("lib-x-b", ["t1", "t2"], parent="lib", component="b"),
    ]

    matrix = component_matrix(parent, variants)

    assert matrix.identical == (("a", "b"),)
    assert matrix.isolating == {"a": frozenset(), "b": frozenset()}


def test_component_matrix_rejects_a_variant_of_another_parent() -> None:
    parent = _instance("lib", ["t1"])
    stranger = _instance("other-x-a", ["t1"], parent="other", component="a")
    with pytest.raises(ValueError, match="not a component variant of lib"):
        component_matrix(parent, [stranger])


def test_component_spec_type_is_the_schema_model(tmp_path: Path) -> None:
    (tmp_path / COMPONENTS_FILENAME).write_text(_SPEC_YAML)
    assert isinstance(load_component_spec(tmp_path), ComponentSpec)


def test_component_matrix_leaves_unreported_tests_out_of_the_attribution() -> None:
    parent = _instance("lib", ["t_keygen", "t_encaps", "t_after_abort"])
    keygen = _instance(
        "lib-x-keygen", ["t_keygen", "t_after_abort"], parent="lib", component="keygen"
    )
    keygen = keygen.model_copy(update={"none_to_pass": ["t_after_abort"]})
    encaps = _instance("lib-x-encaps", ["t_encaps"], parent="lib", component="encaps")

    matrix = component_matrix(parent, [keygen, encaps])

    # t_after_abort reported nothing under keygen's hole, so it is not evidence about keygen.
    assert matrix.failing_by_component["keygen"] == frozenset({"t_keygen"})
    assert matrix.isolating["keygen"] == frozenset({"t_keygen"})
    assert matrix.unattributed == {"keygen": frozenset({"t_after_abort"}), "encaps": frozenset()}
    assert matrix.uncovered == frozenset({"t_after_abort"})
    assert matrix.shared == {}


def test_component_matrix_does_not_group_components_by_unattributed_tests() -> None:
    parent = _instance("lib", ["t1", "t2"])
    a = _instance("lib-x-a", ["t1", "t2"], parent="lib", component="a").model_copy(
        update={"none_to_pass": ["t2"]}
    )
    b = _instance("lib-x-b", ["t1"], parent="lib", component="b")

    # Both definitely fail only t1; t2 is unattributed under a, so they really are identical.
    assert component_matrix(parent, [a, b]).identical == (("a", "b"),)


def test_hole_file_paths_lists_each_touched_file_once_sorted_with_both_sides_of_a_rename() -> None:
    hole = (
        "diff --git a/b.rs b/b.rs\n--- a/b.rs\n+++ b/b.rs\n@@ -1 +1 @@\n-x\n+y\n"
        "diff --git a/a.rs b/a.rs\n--- a/a.rs\n+++ b/a.rs\n@@ -1 +1 @@\n-x\n+y\n"
        "diff --git a/old.rs b/new.rs\nsimilarity index 90%\nrename from old.rs\nrename to new.rs\n"
        "diff --git a/b.rs b/b.rs\n--- a/b.rs\n+++ b/b.rs\n@@ -9 +9 @@\n-x\n+y\n"
    )
    assert hole_file_paths(hole) == ("a.rs", "b.rs", "new.rs", "old.rs")
    assert hole_file_paths("") == ()


def test_component_matrix_keeps_a_variants_own_tests_out_of_the_attribution() -> None:
    parent = _instance("lib", ["t_keygen", "t_encaps"]).model_copy(
        update={"pass_to_pass": ["t_glue"]}
    )
    keygen = _instance("lib-x-keygen", ["t_keygen"], parent="lib", component="keygen")
    encaps = _instance(
        "lib-x-encaps", ["t_encaps", "t_own_encaps"], parent="lib", component="encaps"
    ).model_copy(update={"enrichment_patch_path": "enrichment.patch"})

    matrix = component_matrix(parent, [keygen, encaps])

    # t_own_encaps exists only in the encaps variant's suite, so it is not evidence about
    # which hole it fails under: it is neither isolating nor shared.
    assert matrix.own == {"keygen": frozenset(), "encaps": frozenset({"t_own_encaps"})}
    assert matrix.failing_by_component["encaps"] == frozenset({"t_encaps"})
    assert matrix.isolating["encaps"] == frozenset({"t_encaps"})
    assert matrix.uncovered == frozenset()


def test_component_matrix_treats_tests_in_the_parents_suite_as_attributable_even_with_enrichment() -> (
    None
):
    parent = _instance("lib", ["t1"])
    variant = _instance("lib-x-a", ["t1"], parent="lib", component="a").model_copy(
        update={"enrichment_patch_path": "enrichment.patch"}
    )
    matrix = component_matrix(parent, [variant])
    assert matrix.own["a"] == frozenset()
    assert matrix.failing_by_component["a"] == frozenset({"t1"})
