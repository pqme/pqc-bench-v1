"""Unit tests for the ACI's pure decision logic — windowing math, line-range edits, and
substring search — none of which touch a sandbox, per CLAUDE.md's testability convention
(the async tool wrappers that do call sandbox()/store() aren't unit-tested here, same
precedent as inspect_task.patch_scorer's async score() not being directly unit-tested
either — score_patch, the pure-ish core, is what's covered)."""

from __future__ import annotations

import pytest

from pqcbench.eval.aci_tools import _apply_edit, _format_window, _search_matches, _window_bounds


def test_window_bounds_centers_on_cursor_within_a_long_file() -> None:
    start, end = _window_bounds(total_lines=1000, cursor=500, window_size=100)

    assert end - start + 1 == 100
    assert start <= 500 <= end


def test_window_bounds_clamps_to_top_of_file() -> None:
    start, end = _window_bounds(total_lines=1000, cursor=1, window_size=100)

    assert start == 1
    assert end == 100


def test_window_bounds_clamps_to_bottom_of_file() -> None:
    start, end = _window_bounds(total_lines=1000, cursor=1000, window_size=100)

    assert end == 1000
    assert end - start + 1 == 100


def test_window_bounds_shrinks_to_fit_a_short_file() -> None:
    start, end = _window_bounds(total_lines=10, cursor=5, window_size=100)

    assert (start, end) == (1, 10)


def test_window_bounds_empty_file() -> None:
    assert _window_bounds(total_lines=0, cursor=1, window_size=100) == (1, 1)


def test_format_window_includes_line_numbers_and_hidden_counts() -> None:
    lines = [f"line{i}" for i in range(1, 21)]

    view = _format_window("foo.py", lines, start=5, end=10, total_lines=20)

    assert "5:line5" in view
    assert "10:line10" in view
    assert "line4" not in view
    assert "line11" not in view
    assert "4 more lines above" in view
    assert "10 more lines below" in view


def test_format_window_notes_top_and_bottom_of_file() -> None:
    lines = ["a", "b", "c"]

    view = _format_window("foo.py", lines, start=1, end=3, total_lines=3)

    assert "(top of file)" in view
    assert "(bottom of file)" in view


def test_apply_edit_replaces_a_line_range() -> None:
    lines = ["one", "two", "three", "four", "five"]

    result = _apply_edit(lines, start_line=2, end_line=3, replacement="TWO\nTHREE")

    assert result == ["one", "TWO", "THREE", "four", "five"]


def test_apply_edit_can_shrink_the_file() -> None:
    lines = ["one", "two", "three"]

    result = _apply_edit(lines, start_line=1, end_line=3, replacement="all")

    assert result == ["all"]


def test_apply_edit_can_grow_the_file() -> None:
    lines = ["one", "two"]

    result = _apply_edit(lines, start_line=1, end_line=1, replacement="a\nb\nc")

    assert result == ["a", "b", "c", "two"]


@pytest.mark.parametrize(
    "start_line,end_line",
    [
        (0, 1),  # start below 1
        (3, 2),  # end before start
        (1, 10),  # end past the file's length
    ],
)
def test_apply_edit_rejects_invalid_ranges(start_line: int, end_line: int) -> None:
    with pytest.raises(ValueError, match="invalid edit range"):
        _apply_edit(["one", "two", "three"], start_line, end_line, "x")


def test_search_matches_finds_every_matching_line() -> None:
    lines = ["import os", "def foo():", "    return os.getcwd()"]

    matches = _search_matches(lines, "os")

    assert matches == [(1, "import os"), (3, "    return os.getcwd()")]


def test_search_matches_is_case_sensitive() -> None:
    assert _search_matches(["Foo", "foo"], "foo") == [(2, "foo")]


def test_search_matches_empty_when_nothing_matches() -> None:
    assert _search_matches(["a", "b"], "z") == []
