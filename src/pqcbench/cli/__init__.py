"""Command-line interface for pqcbench: one typer `app`, with commands grouped by what they
operate on across sibling modules (`authoring.py`, `campaign_cmds.py`, `eval_cmds.py`,
`registry.py`, `results.py`, `view.py`, `schema_cmds.py`) plus `completion.py`'s
shell-completion helpers.

`app`/`console`/`DEFAULT_BENCH_ROOT` live in `_app.py`, a leaf module with no dependency on
any command module — each command module does `from pqcbench.cli._app import app, console,
DEFAULT_BENCH_ROOT` and registers its own commands on that shared `app` via
`@app.command()`, purely as an import-time side effect (nothing else in this package reads
those submodules' contents directly). Importing command modules from here, rather than from
`_app.py` itself, keeps `pqcbench.cli:app` (the `pyproject.toml` entry point) working
unchanged."""

from __future__ import annotations

from ._app import app

# Each import below is for its module-level side effect (registering commands on `app`, or
# applying the zsh completion patch) — nothing here reads a name out of them directly.
# `completion` has no dependency on the other command modules, but `authoring`/`eval_cmds`/
# `registry` all use `completion._complete_path` for instance-id shell completion, so it's
# imported first.
from . import completion  # noqa: E402,F401  pylint: disable=wrong-import-position,unused-import
from . import campaign_cmds  # noqa: E402,F401  pylint: disable=wrong-import-position,unused-import
from . import authoring  # noqa: E402,F401  pylint: disable=wrong-import-position,unused-import
from . import eval_cmds  # noqa: E402,F401  pylint: disable=wrong-import-position,unused-import
from . import registry  # noqa: E402,F401  pylint: disable=wrong-import-position,unused-import
from . import results  # noqa: E402,F401  pylint: disable=wrong-import-position,unused-import
from . import schema_cmds  # noqa: E402,F401  pylint: disable=wrong-import-position,unused-import
from . import view  # noqa: E402,F401  pylint: disable=wrong-import-position,unused-import
from . import controls_cmds  # noqa: E402,F401  pylint: disable=wrong-import-position,unused-import

__all__ = ["app"]
