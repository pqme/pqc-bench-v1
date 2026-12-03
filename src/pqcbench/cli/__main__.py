"""Lets `python -m pqcbench.cli` keep working now that `cli.py` is a package — the real
entry point (`pyproject.toml`'s `pqcbench = "pqcbench.cli:app"`) doesn't need this, but the
old single-file `cli.py`'s `if __name__ == "__main__": app()` supported direct execution
too, and this preserves that."""

from pqcbench.cli import app

if __name__ == "__main__":
    app()
