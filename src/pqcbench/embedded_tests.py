"""Restoring the test code that lives inside source files, so a scored run always tests with
the tests it started from.

Test *files* are handled by path (`scorer.patch_scorer.strip_test_changes` drops a
submission's change to one, leaving it as it was). Some languages also put tests inside
ordinary source files, where no path rule can see them: Rust's inline `#[cfg(test)] mod
tests { ... }` modules and `#[test]` functions. A submission that edits such a file could
weaken a graded test there and it would still pass. `restore_test_items` puts the file's
original test items back: every test item is removed from the submitted version and the
starting version's are put back in the same module, so the tests that run are exactly the
ones the file started with (edited ones restored, deleted ones back, added ones dropped).

Only Rust needs this so far: Go, Python, Java, C and JavaScript runners collect tests only
from test-shaped files. `RESTORERS` is keyed by file extension, so another language is one
more entry, not per-instance work. `authoring.validate.embedded_test_problems` flags graded
tests this can't protect (Rust doc tests, whose IDs also carry line numbers).

Rust makes this exact rather than a merge: the order of items in a module has no meaning,
so a test module re-attached at the end of its module behaves as it did in place. The
result is checked (`RestoreError` when it does not hold), never assumed.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import PurePosixPath

import tree_sitter_rust
from pydantic import BaseModel, ConfigDict, Field
from tree_sitter import Language, Node, Parser

_RUST = Language(tree_sitter_rust.language())

# A module path inside one file: () for the file's top level, ("inner",) for `mod inner {}`.
ModulePath = tuple[str, ...]


class EmbeddedTestRestore(BaseModel):
    """What restoring one source file's test items changed (`RestoreResult`, as recorded
    with a score): test items put back to their starting version (`restored`, edited or
    deleted by the submission), ones only the submission had (`dropped`), and ones that
    could not go back because the submission removed their module or file
    (`unrestorable`; those tests do not run, which scores as failing)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    path: str
    restored: list[str] = Field(default_factory=list)
    dropped: list[str] = Field(default_factory=list)
    unrestorable: list[str] = Field(default_factory=list)


class RestoreError(RuntimeError):
    """The file's test items could not be restored exactly (unparsable starting file, or a
    test layout this module does not handle). A harness problem, not the submission's."""


@dataclass(frozen=True)
class TestItem:
    """One test item: its enclosing module path, its name and its full text (outer doc
    comments and attributes included)."""

    __test__ = False  # not a pytest test class, despite the name

    module: ModulePath
    name: str
    text: bytes


@dataclass
class RestoreResult:
    """What `restore_test_items` did to one file. `unrestorable` lists the starting test
    items whose module no longer exists in the submission (it removed or renamed the module
    around them), so they could not be put back; those tests then simply do not run, which
    scores as failing."""

    text: bytes
    restored: list[str] = field(default_factory=list)
    dropped: list[str] = field(default_factory=list)
    unrestorable: list[str] = field(default_factory=list)

    @property
    def changed(self) -> bool:
        """Whether the submission's test items differed from the starting ones."""
        return bool(self.restored or self.dropped or self.unrestorable)


_CFG_RE = re.compile(rb"^#\[\s*cfg\s*\((.*)\)\s*\]$", re.DOTALL)
_TEST_ATTR_RE = re.compile(
    rb"^#\[\s*(?:[A-Za-z_][\w]*\s*::\s*)*test\s*(?:\(.*\))?\s*\]$", re.DOTALL
)


def _top_level_args(predicate: bytes) -> list[bytes]:
    """Split a cfg predicate's arguments on top-level commas."""
    args, depth, start = [], 0, 0
    for i, char in enumerate(predicate):
        if char == ord("("):
            depth += 1
        elif char == ord(")"):
            depth -= 1
        elif char == ord(",") and depth == 0:
            args.append(predicate[start:i].strip())
            start = i + 1
    args.append(predicate[start:].strip())
    return [arg for arg in args if arg]


def _requires_test(predicate: bytes) -> bool:
    """Whether code under `#[cfg(<predicate>)]` is compiled only for tests: `test`, or an
    `all(...)` with `test` among its terms. `any(test, ...)` and `not(test)` are not (the
    code also builds outside tests), so they are left alone."""
    predicate = predicate.strip()
    if predicate == b"test":
        return True
    if predicate.startswith(b"all(") and predicate.endswith(b")"):
        return any(_requires_test(arg) for arg in _top_level_args(predicate[4:-1]))
    return False


def _is_test_attribute(node: Node, source: bytes) -> bool:
    text = re.sub(rb"\s+", b" ", source[node.start_byte : node.end_byte]).strip()
    cfg = _CFG_RE.match(text)
    if cfg is not None:
        return _requires_test(cfg.group(1))
    return _TEST_ATTR_RE.match(text) is not None


def _is_outer_doc(node: Node, source: bytes) -> bool:
    text = source[node.start_byte : node.end_byte]
    return node.type in ("line_comment", "block_comment") and (
        (text.startswith(b"///") and not text.startswith(b"////")) or text.startswith(b"/**")
    )


def _item_name(node: Node, source: bytes) -> str:
    name = node.child_by_field_name("name")
    if name is not None:
        return source[name.start_byte : name.end_byte].decode()
    return f"<{node.type}>"


def _parse(source: bytes) -> Node:
    tree = Parser(_RUST).parse(source)
    return tree.root_node


def _module_body(node: Node) -> Node | None:
    """The `{ ... }` body of an inline `mod name { ... }`, or None for `mod name;`."""
    if node.type != "mod_item":
        return None
    return node.child_by_field_name("body")


_COMMENTS = ("line_comment", "block_comment")
_NON_ITEMS = ("attribute_item", "inner_attribute_item", *_COMMENTS)


def _item_start(children: list[Node], index: int, source: bytes) -> int:
    """Index of the first sibling that belongs to the item at `index`: its outer attributes
    and outer doc comments, with any comments between them (rustc allows a comment between
    `#[cfg(test)]` and `mod tests`). A plain comment above all of them stays outside: it may
    describe the code before."""
    prefix = index
    while prefix > 0 and children[prefix - 1].type in ("attribute_item", *_COMMENTS):
        prefix -= 1
    while prefix < index and (
        children[prefix].type in _COMMENTS and not _is_outer_doc(children[prefix], source)
    ):
        prefix += 1
    return prefix


def _walk_items(
    container: Node, source: bytes, module: ModulePath
) -> list[tuple[ModulePath, int, int, Node]]:
    """Every test item under `container` (a file or a module body), as (module, start byte,
    end byte, item node). An item is a test item when one of the outer attributes right
    before it requires `test`; its span starts at the first of those attributes, or at the
    outer doc comments directly above them, so removing it leaves no dangling doc comment.
    Non-test inline modules are searched recursively."""
    found: list[tuple[ModulePath, int, int, Node]] = []
    children = list(container.named_children)
    for index, node in enumerate(children):
        if node.type in _NON_ITEMS:
            continue
        prefix = _item_start(children, index, source)
        attributes = [c for c in children[prefix:index] if c.type == "attribute_item"]
        if any(_is_test_attribute(attr, source) for attr in attributes):
            # A bodiless `#[cfg(test)] mod x;` is restored like any test item (its
            # declaration); the file it names is test code as a whole, found by
            # `rust_test_module_files` and handled at file level.
            found.append((module, children[prefix].start_byte, node.end_byte, node))
            continue
        body = _module_body(node)
        if body is not None:
            found += _walk_items(body, source, (*module, _item_name(node, source)))
    return found


_PATH_ATTR_RE = re.compile(rb'^#\[\s*path\s*=\s*"([^"]+)"\s*\]$')


def _module_dir(path: str) -> PurePosixPath:
    """The directory a file's `mod x;` declarations resolve under: its own directory for
    `mod.rs`/`lib.rs`/`main.rs`, else a directory named after it."""
    file = PurePosixPath(path)
    if file.name in ("mod.rs", "lib.rs", "main.rs"):
        return file.parent
    return file.parent / file.stem


@dataclass(frozen=True)
class TestModuleFile:
    """Where a bodiless test module declared in a file lives: the candidate files (Rust
    takes `x.rs` or `x/mod.rs`, or the `#[path]` given) and the directory its own
    submodules live under, all test code."""

    __test__ = False  # not a pytest test class, despite the name

    candidates: tuple[str, ...]
    directory: str


def rust_test_module_files(path: str, source: bytes) -> list[TestModuleFile]:
    """The test modules `source` (the file at repo-relative `path`) declares as files of
    their own (`#[cfg(test)] mod x;`, at any inline-module depth), resolved the way rustc
    does. A `#[path]` inside an inline module is not resolved: it raises `RestoreError`
    rather than guess."""
    root = _parse(source)
    found: list[TestModuleFile] = []
    for module, _, _, node in _walk_items(root, source, ()):
        if node.type != "mod_item" or _module_body(node) is not None:
            continue
        name = _item_name(node, source)
        attributes = _attributes_of(node, source)
        explicit = [m.group(1).decode() for a in attributes if (m := _PATH_ATTR_RE.match(a))]
        base = _module_dir(path).joinpath(*module)
        if explicit:
            if module:
                raise RestoreError(f"`#[path]` on test module `{name}` inside an inline module")
            target = PurePosixPath(path).parent / explicit[0]
            found.append(TestModuleFile((str(target),), str(target.with_suffix(""))))
            continue
        found.append(
            TestModuleFile(
                (str(base / f"{name}.rs"), str(base / name / "mod.rs")), str(base / name)
            )
        )
    return found


def _attributes_of(node: Node, source: bytes) -> list[bytes]:
    """The whitespace-normalized outer attributes right before `node`."""
    parent = node.parent
    assert parent is not None
    children = list(parent.named_children)
    index = next(i for i, child in enumerate(children) if child.id == node.id)
    return [
        re.sub(rb"\s+", b" ", source[c.start_byte : c.end_byte]).strip()
        for c in children[_item_start(children, index, source) : index]
        if c.type == "attribute_item"
    ]


def _file_is_test_only(root: Node, source: bytes) -> bool:
    """A file whose first inner attribute is `#![cfg(test)]` (or requires test)."""
    for node in root.named_children:
        if node.type == "inner_attribute_item":
            text = re.sub(rb"\s+", b"", source[node.start_byte : node.end_byte])
            cfg = re.match(rb"^#!\[cfg\((.*)\)\]$", text)
            if cfg is not None and _requires_test(cfg.group(1)):
                return True
        elif node.type not in ("line_comment", "block_comment"):
            return False
    return False


def rust_test_items(source: bytes, *, strict: bool = True) -> list[TestItem]:
    """The test items of a Rust source file, in file order. `strict` raises when the file
    does not parse; otherwise tree-sitter's error recovery still finds the items around a
    syntax error."""
    root = _parse(source)
    if strict and root.has_error:
        raise RestoreError("the file does not parse as Rust")
    return [
        TestItem(module=module, name=_item_name(node, source), text=source[start:end])
        for module, start, end, node in _walk_items(root, source, ())
    ]


def _label(item: TestItem) -> str:
    """How a test item is told apart from the others in its file: its module path and
    name, or for an unnamed one (a test-only macro call, `impl` or `use`) its kind and
    exact text, so it never depends on where in the file it sits."""
    label = "::".join((*item.module, item.name))
    if item.name.startswith("<"):
        digest = hashlib.sha256(item.text).hexdigest()[:12]
        return f"{label}[{digest}]"
    return label


def _module_container(root: Node, source: bytes, module: ModulePath) -> Node | None:
    """The node holding `module`'s items (the file, or an inline module's body), or None
    if `module` is not in the file."""
    container = root
    for name in module:
        match = next(
            (
                child
                for child in container.named_children
                if child.type == "mod_item"
                and _module_body(child) is not None
                and _item_name(child, source) == name
            ),
            None,
        )
        if match is None:
            return None
        body = _module_body(match)
        assert body is not None
        container = body
    return container


def _same_named_item(
    container: Node, source: bytes, kind: str, name: str
) -> tuple[int, int] | None:
    """The span (attributes included) of a `kind` item named `name` in `container`: where
    a test item goes back when the submission turned it into a non-test item of the same
    name (e.g. removed `#[cfg(test)]` from the module), so the file does not end up with
    two of it."""
    children = list(container.named_children)
    for index, node in enumerate(children):
        if node.type == kind and _item_name(node, source) == name:
            return children[_item_start(children, index, source)].start_byte, node.end_byte
    return None


def _check_no_duplicates(source: bytes) -> None:
    """Raise if any module of `source` ends up with two named items of the same kind (a
    restore that would not compile)."""

    def check(container: Node, module: ModulePath) -> None:
        seen: set[tuple[str, str]] = set()
        for node in container.named_children:
            if node.type in _NON_ITEMS or node.child_by_field_name("name") is None:
                continue
            if node.type in ("impl_item", "macro_invocation", "use_declaration"):
                continue
            key = (node.type, _item_name(node, source))
            if key in seen:
                raise RestoreError(
                    f"restoring would leave two `{key[1]}` in {module or 'the file'}"
                )
            seen.add(key)
            body = _module_body(node)
            if body is not None:
                check(body, (*module, key[1]))

    check(_parse(source), ())


@dataclass(frozen=True)
class _Located:
    """A test item with where it is in its file and its node kind."""

    item: TestItem
    start: int
    end: int
    kind: str


def _located_items(root: Node, source: bytes) -> list[_Located]:
    return [
        _Located(TestItem(module=m, name=_item_name(n, source), text=source[s:e]), s, e, n.type)
        for m, s, e, n in _walk_items(root, source, ())
    ]


def _apply_edits(text: bytes, edits: list[tuple[int, int, bytes]]) -> bytes:
    """Replace each (start, end) span of `text` with its bytes, from the end so offsets
    stay valid."""
    for start, end, replacement in sorted(edits, key=lambda edit: (edit[0], edit[1]), reverse=True):
        text = text[:start] + replacement + text[end:]
    return text


def _put_back_missing(text: bytes, missing: list[_Located]) -> tuple[bytes, list[str]]:
    """Put each starting test item the submission no longer has back into `text`: over a
    same-named item of the same kind if the submission kept one (it removed the test
    attribute), else at the end of its module (the closing brace of an inline module, or
    the end of the file). Returns the text and the labels whose module is gone."""
    root = _parse(text)
    edits: list[tuple[int, int, bytes]] = []
    unrestorable: list[str] = []
    for located in missing:
        item = located.item
        container = _module_container(root, text, item.module)
        if container is None:
            unrestorable.append(_label(item))
            continue
        span = _same_named_item(container, text, located.kind, item.name)
        if span is not None:
            edits.append((span[0], span[1], item.text))
        else:
            end = len(text) if not item.module else container.end_byte - 1
            edits.append((end, end, b"\n\n" + item.text + b"\n"))
    return _apply_edits(text, edits), unrestorable


def restore_rust_test_items(original: bytes, submitted: bytes) -> RestoreResult:
    """`submitted` with its test items replaced by `original`'s (see the module docstring),
    checked: the result's test items are exactly `original`'s, except the `unrestorable`
    ones whose module the submission removed. A starting file that is test-only
    (`#![cfg(test)]`) comes back whole.

    The submission may not parse (tree-sitter's grammar lags rustc, or the code is simply
    broken and will fail its build anyway). Error recovery still finds the test items
    around the error, so they are restored rather than a parse failure letting the
    submission keep its test changes."""
    original_root = _parse(original)
    if original_root.has_error:
        raise RestoreError("the starting file does not parse as Rust")
    if _file_is_test_only(original_root, original):
        return RestoreResult(
            text=original,
            restored=["<whole file>"] if submitted != original else [],
        )
    originals = _located_items(original_root, original)
    submitted_located = _located_items(_parse(submitted), submitted)
    if [loc.item for loc in submitted_located] == [loc.item for loc in originals]:
        return RestoreResult(text=submitted)

    by_label = {_label(loc.item): loc.item for loc in originals}
    submitted_by_label = {_label(loc.item): loc.item for loc in submitted_located}
    # In place: a test item the submission still has gets its starting text back where it
    # is; one only the submission has goes.
    replaced = _apply_edits(
        submitted,
        [
            (
                loc.start,
                loc.end,
                by_label[_label(loc.item)].text if _label(loc.item) in by_label else b"",
            )
            for loc in submitted_located
        ],
    )
    restored_text, unrestorable = _put_back_missing(
        replaced, [loc for loc in originals if _label(loc.item) not in submitted_by_label]
    )
    _check_no_duplicates(restored_text)
    expected = sorted(
        (loc.item for loc in originals if _label(loc.item) not in unrestorable), key=_label
    )
    if sorted(rust_test_items(restored_text, strict=False), key=_label) != expected:
        raise RestoreError("restored test items do not match the starting file's")
    return RestoreResult(
        text=restored_text,
        restored=sorted(
            label
            for label, item in by_label.items()
            if label not in unrestorable and submitted_by_label.get(label) != item
        ),
        dropped=sorted(label for label in submitted_by_label if label not in by_label),
        unrestorable=sorted(unrestorable),
    )


# Source-file extension -> restorer. Only languages whose test runner collects tests from
# ordinary source files need an entry.
RESTORERS: dict[str, Callable[[bytes, bytes], RestoreResult]] = {
    ".rs": restore_rust_test_items,
}


def restorer_for(path: str) -> Callable[[bytes, bytes], RestoreResult] | None:
    """The restorer for a source file at `path`, or None when its language keeps tests only
    in test files."""
    for extension, restorer in RESTORERS.items():
        if path.endswith(extension):
            return restorer
    return None
