"""A SWE-Agent-style Agent-Computer Interface (ACI): a small set of stateful, windowed
file-editing tools (open/goto/scroll/edit/search/find/create) plus a generic `run` command,
offered in place of a single raw `bash` tool — swapped in as its own pluggable
`agents.AgentConfig` (`swe-agent-aci`) so it can be run side by side with `react`/
`basic-agent` for comparison.

Adapted, not vendored: the original SWE-Agent (princeton-nlp) parses each action from a
single free-text line via regex, because it predates reliable LLM function-calling. Inspect
already gives every tool a structured JSON schema and native function-calling across
providers, so this reimplements the same *concept* — a windowed, cursor-based file view the
model edits by line range instead of writing raw shell commands — as ordinary typed Inspect
tools, not by replicating that text-parsing layer. See `agents.py`'s module docstring for
why this is a from-scratch reimplementation rather than wiring in the upstream `sweagent`
package: SWE-Agent's own `SWEEnv` owns its Docker container lifecycle itself, which
conflicts with this harness owning sandboxing for oracle/agent separation.

Per-sample state (which file is open, where the view window currently sits) lives in
Inspect's `store()` — the same per-sample key-value store Inspect itself uses for state
that needs to persist across tool calls within one episode. Module-level state would leak
across concurrent samples; `store()` is scoped per sample by Inspect itself.
"""

from __future__ import annotations

from inspect_ai.tool import Tool, ToolResult, tool
from inspect_ai.util import sandbox, store

from pqcbench.eval.agent_runs import observe_command

_WINDOW_SIZE = 100
_STORE_OPEN_FILE = "aci_open_file"
_STORE_CURSOR = "aci_cursor"


def _window_bounds(
    total_lines: int, cursor: int, window_size: int = _WINDOW_SIZE
) -> tuple[int, int]:
    """1-indexed `[start, end]` (inclusive) line range to display, centered on `cursor`,
    clamped to the file's actual length. Pure arithmetic — no I/O — so it's directly
    unit-testable without a sandbox."""
    if total_lines <= 0:
        return (1, 1)
    half = window_size // 2
    start = max(1, cursor - half)
    end = min(total_lines, start + window_size - 1)
    start = max(1, end - window_size + 1)
    return (start, end)


def _format_window(path: str, lines: list[str], start: int, end: int, total_lines: int) -> str:
    """A line-numbered view of `lines[start-1:end]`, with a header naming the file and how
    much of it is/isn't currently shown — the same information a human editor's scroll
    position implies, made explicit since the model can't see a screen."""
    body = "\n".join(f"{i}:{lines[i - 1]}" for i in range(start, end + 1))
    hidden_before = start - 1
    hidden_after = total_lines - end
    before_note = f"({hidden_before} more lines above)" if hidden_before > 0 else "(top of file)"
    after_note = f"({hidden_after} more lines below)" if hidden_after > 0 else "(bottom of file)"
    return f"[File: {path} ({total_lines} lines total)]\n{before_note}\n{body}\n{after_note}"


def _apply_edit(lines: list[str], start_line: int, end_line: int, replacement: str) -> list[str]:
    """Replace `lines[start_line-1:end_line]` (1-indexed, inclusive) with `replacement`'s
    own lines. Pure list logic — no I/O — so it's unit-testable without a sandbox."""
    if start_line < 1 or end_line < start_line or end_line > len(lines):
        raise ValueError(f"invalid edit range {start_line}:{end_line} for a {len(lines)}-line file")
    return lines[: start_line - 1] + replacement.splitlines() + lines[end_line:]


def _search_matches(lines: list[str], term: str) -> list[tuple[int, str]]:
    """Every 1-indexed line containing `term` (plain substring match, case-sensitive —
    matching SWE-Agent's own search_file semantics). Pure — no I/O."""
    return [(i + 1, line) for i, line in enumerate(lines) if term in line]


async def _read_lines(path: str) -> list[str]:
    content = await sandbox().read_file(path)
    return content.splitlines()


async def _write_lines(path: str, lines: list[str]) -> None:
    await sandbox().write_file(path, "\n".join(lines) + ("\n" if lines else ""))


def _open_file_state() -> tuple[str | None, int]:
    return store().get(_STORE_OPEN_FILE, None), store().get(_STORE_CURSOR, 1)


@tool
def open_file() -> Tool:
    """Factory for the open_file tool — see `execute`'s docstring for the model-facing spec."""

    async def execute(path: str, line: int | None = None) -> ToolResult:
        """Open a file and show a window of it around `line` (or the top of the file, if
        omitted). Sets this as the currently open file for goto_line/scroll_down/
        scroll_up/edit_file.

        Args:
          path: Path to the file, relative to the repo root.
          line: Line number to center the view on. Defaults to the top of the file.
        """
        lines = await _read_lines(path)
        cursor = line or 1
        store().set(_STORE_OPEN_FILE, path)
        store().set(_STORE_CURSOR, cursor)
        start, end = _window_bounds(len(lines), cursor)
        return _format_window(path, lines, start, end, len(lines))

    return execute


@tool
def goto_line() -> Tool:
    """Factory for the goto_line tool — see `execute`'s docstring for the model-facing spec."""

    async def execute(line: int) -> ToolResult:
        """Move the view window of the currently open file to center on `line`.

        Args:
          line: Line number to jump to.
        """
        path, _ = _open_file_state()
        if path is None:
            return "No file is open. Use open_file first."
        lines = await _read_lines(path)
        store().set(_STORE_CURSOR, line)
        start, end = _window_bounds(len(lines), line)
        return _format_window(path, lines, start, end, len(lines))

    return execute


@tool
def scroll_down() -> Tool:
    """Factory for the scroll_down tool — see `execute`'s docstring for the model-facing spec."""

    async def execute() -> ToolResult:
        """Scroll the view of the currently open file down by one window."""
        path, cursor = _open_file_state()
        if path is None:
            return "No file is open. Use open_file first."
        lines = await _read_lines(path)
        new_cursor = min(len(lines), cursor + _WINDOW_SIZE)
        store().set(_STORE_CURSOR, new_cursor)
        start, end = _window_bounds(len(lines), new_cursor)
        return _format_window(path, lines, start, end, len(lines))

    return execute


@tool
def scroll_up() -> Tool:
    """Factory for the scroll_up tool — see `execute`'s docstring for the model-facing spec."""

    async def execute() -> ToolResult:
        """Scroll the view of the currently open file up by one window."""
        path, cursor = _open_file_state()
        if path is None:
            return "No file is open. Use open_file first."
        lines = await _read_lines(path)
        new_cursor = max(1, cursor - _WINDOW_SIZE)
        store().set(_STORE_CURSOR, new_cursor)
        start, end = _window_bounds(len(lines), new_cursor)
        return _format_window(path, lines, start, end, len(lines))

    return execute


@tool
def edit_file() -> Tool:
    """Factory for the edit_file tool — see `execute`'s docstring for the model-facing spec."""

    async def execute(start_line: int, end_line: int, replacement: str) -> ToolResult:
        """Replace lines start_line through end_line (1-indexed, inclusive) of the
        currently open file with `replacement`. Shows the updated window afterward so you
        can confirm the edit looks right before continuing.

        Args:
          start_line: First line to replace (1-indexed).
          end_line: Last line to replace (1-indexed, inclusive).
          replacement: Text to put in place of those lines (may be multiple lines).
        """
        path, _ = _open_file_state()
        if path is None:
            return "No file is open. Use open_file first."
        lines = await _read_lines(path)
        try:
            new_lines = _apply_edit(lines, start_line, end_line, replacement)
        except ValueError as exc:
            return f"Edit failed: {exc}"
        await _write_lines(path, new_lines)
        store().set(_STORE_CURSOR, start_line)
        start, end = _window_bounds(len(new_lines), start_line)
        return _format_window(path, new_lines, start, end, len(new_lines))

    return execute


@tool
def create_file() -> Tool:
    """Factory for the create_file tool — see `execute`'s docstring for the model-facing spec."""

    async def execute(path: str) -> ToolResult:
        """Create a new, empty file at `path` and open it. Fails if the file already
        exists — use open_file/edit_file for an existing one instead.

        Args:
          path: Path for the new file, relative to the repo root.
        """
        exists = await sandbox().exec(["test", "-e", path])
        if exists.success:
            return f"{path} already exists — use open_file to edit it instead."
        await sandbox().write_file(path, "")
        store().set(_STORE_OPEN_FILE, path)
        store().set(_STORE_CURSOR, 1)
        return f"Created empty file {path} and opened it."

    return execute


@tool
def search_file() -> Tool:
    """Factory for the search_file tool — see `execute`'s docstring for the model-facing spec."""

    async def execute(search_term: str, path: str | None = None) -> ToolResult:
        """Search for `search_term` in a file (defaults to the currently open file).

        Args:
          search_term: Plain substring to search for (case-sensitive).
          path: File to search. Defaults to the currently open file.
        """
        target = path or _open_file_state()[0]
        if target is None:
            return "No file specified and none is open. Use open_file or pass path."
        lines = await _read_lines(target)
        matches = _search_matches(lines, search_term)
        if not matches:
            return f'No matches for "{search_term}" in {target}.'
        listing = "\n".join(f"{lineno}:{text}" for lineno, text in matches)
        return f'Found {len(matches)} match(es) for "{search_term}" in {target}:\n{listing}'

    return execute


@tool
def find_file() -> Tool:
    """Factory for the find_file tool — see `execute`'s docstring for the model-facing spec."""

    async def execute(file_name: str) -> ToolResult:
        """Find files by name under the repo root (substring match on the filename).

        Args:
          file_name: Filename or substring to search for.
        """
        result = await sandbox().exec(["find", ".", "-name", f"*{file_name}*", "-type", "f"])
        matches = [line for line in result.stdout.splitlines() if line]
        if not matches:
            return f'No files matching "{file_name}" found.'
        return "\n".join(matches)

    return execute


@tool
def run_command() -> Tool:
    """Factory for the run_command tool — see `execute`'s docstring for the model-facing spec."""

    async def execute(command: str) -> ToolResult:
        """Run a shell command — e.g. to build, run tests, or inspect output your build
        produces. The one non-file-editing action: the harness's own build/test commands
        (named in your system prompt) need to run as real shell commands to verify your
        work before you submit.

        Args:
          command: The shell command to run.
        """
        result = await observe_command(command, lambda: sandbox().exec(["sh", "-c", command]))
        output = result.stdout + result.stderr
        return output if output else "(no output)"

    return execute


ACI_USAGE_INSTRUCTIONS = (
    "You work through a windowed file editor instead of a raw shell, similar to the "
    "SWE-Agent ACI: a file must be open before you can view or edit it, and the view "
    "always shows a numbered window of lines rather than the whole file at once.\n\n"
    "- open_file: open a file (optionally centered on a line) — required before goto_line/"
    "scroll_up/scroll_down/edit_file, and before search_file if you don't pass it a path.\n"
    "- goto_line / scroll_up / scroll_down: move the view of the currently open file. Use "
    "these to read more of a file than fits in one window before deciding where to edit.\n"
    "- edit_file: replace lines start_line through end_line (inclusive, from the numbers "
    "shown in the view) with new text. This is a full replacement of that range, not a "
    "diff — include everything you want those lines to become, and re-check the window it "
    "returns afterward before making another edit nearby, since line numbers shift.\n"
    "- create_file: make a new file and open it (fails if the file already exists).\n"
    "- search_file / find_file: locate text within a file, or a file by name, without "
    "having to scroll through everything — use these before opening a large unfamiliar "
    "file blind.\n"
    "- run_command: the one non-editing tool — run a real shell command (e.g. the build/"
    "test commands named below) to verify your work.\n\n"
    "This is the same idea as any structured editor: know what's open and where you are "
    "before you edit, prefer search over scrolling through everything, and confirm an "
    "edit landed correctly by looking at the returned window rather than assuming."
)


def aci_tools() -> list[Tool]:
    """Every ACI tool, in the order they're offered to the model."""
    return [
        open_file(),
        goto_line(),
        scroll_down(),
        scroll_up(),
        edit_file(),
        create_file(),
        search_file(),
        find_file(),
        run_command(),
    ]
