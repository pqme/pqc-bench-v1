"""The shared `app`/`console`/`DEFAULT_BENCH_ROOT` every command module registers against
— a leaf module with no dependency on any command module, so those modules can import from
here without a circular import back through `pqcbench.cli`'s own `__init__.py`."""

from __future__ import annotations

from pathlib import Path

import typer
from dotenv import load_dotenv
from rich.console import Console

load_dotenv()

app = typer.Typer(help="Author, validate, and evaluate the pqc-bench dataset.")
console = Console()

DEFAULT_BENCH_ROOT = Path(__file__).resolve().parents[3] / "bench"
