"""The `gen-schemas` command. Registered on the shared `app` (see `pqcbench.cli`) purely
as an import-time side effect."""

from __future__ import annotations

from pqcbench.cli._app import app, console
from pqcbench.config import PROJECT_ROOT


@app.command("gen-schemas")
def gen_schemas() -> None:
    """Regenerate schemas/*.schema.json from ModelConfig/ModelCapabilities/Environment/
    Campaign — run this after changing any of their fields. models.yaml,
    model_config.override.yaml, each instance's bench/instances/<id>/environment.yaml and
    each campaign's campaigns/<name>/campaign.yaml reference these for editor
    autocompletion/validation
    (via a `# yaml-language-server: $schema=...` comment); tests/test_schemas.py fails if
    the checked-in files drift from what this command would (re)generate."""
    # Deferred: schemas.py imports pqcbench.models, which imports inspect_ai — not worth
    # paying that import cost on every invocation of an unrelated command.
    from pqcbench.schemas import write_schemas  # pylint: disable=import-outside-toplevel

    written = write_schemas()
    for path in written:
        console.print(f"Wrote {path.relative_to(PROJECT_ROOT)}")
