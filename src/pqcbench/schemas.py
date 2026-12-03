"""JSON Schema exported from this repo's own pydantic models, for editor autocompletion/
validation on the hand-edited YAML config files that model them — `models.yaml`,
`model_config.override.yaml` (and `model_config.generated.yaml`, though that one's never
hand-edited), each instance's `bench/instances/<id>/environment.yaml` and `components.yaml`,
and each campaign's `campaigns/<name>/campaign.yaml`.

Per this repo's own design convention ("pydantic models are the schema" — see CLAUDE.md):
these files are *derived*, generated from `ModelConfig`/`ModelCapabilities`/`Environment`
via `pydantic`'s own `model_json_schema()`/`TypeAdapter(...).json_schema()`, never
hand-maintained — the same reasoning `Instance.model_json_schema()` already follows for
anything that needs `Instance`'s shape outside Python. Checked into git (`schemas/`), not
gitignored like `model_config.generated.yaml`: unlike that file, these don't depend on
live external data, only on this repo's own model definitions, so they need to exist
without requiring a generation step right after a fresh clone for editor tooling to work.

Regenerate with `pqcbench gen-schemas` after changing `ModelConfig`, `ModelCapabilities`,
or `Environment`'s fields — `tests/test_schemas.py` fails if the checked-in files and a
fresh generation ever drift apart, the same "keep two derived things in sync, test it"
pattern `agent_ids.EVAL_AGENT_IDS`/`agents.EVAL_AGENTS` already uses.

Associated with their YAML files via a `# yaml-language-server: $schema=<relative path>`
comment on the first line — the convention the Red Hat YAML Language Server (what VS Code's
YAML extension, and most other editors' YAML support, actually use) reads to resolve a
schema for a specific file without needing project-wide editor settings.
"""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import TypeAdapter

from pqcbench.campaign import Campaign
from pqcbench.config import PROJECT_ROOT
from pqcbench.model_config import ModelCapabilities
from pqcbench.models import ModelConfig
from pqcbench.schema import ComponentSpec, Environment

SCHEMAS_DIR = PROJECT_ROOT / "schemas"

MODELS_SCHEMA_PATH = SCHEMAS_DIR / "models.schema.json"
MODEL_CONFIG_SCHEMA_PATH = SCHEMAS_DIR / "model_config.schema.json"
ENVIRONMENT_SCHEMA_PATH = SCHEMAS_DIR / "environment.schema.json"
CAMPAIGN_SCHEMA_PATH = SCHEMAS_DIR / "campaign.schema.json"
COMPONENTS_SCHEMA_PATH = SCHEMAS_DIR / "components.schema.json"


def _dump(schema: dict) -> str:
    return json.dumps(schema, indent=2, sort_keys=True) + "\n"


def models_schema() -> dict:
    """`models.yaml`'s shape: a list of `ModelConfig` entries."""
    return TypeAdapter(list[ModelConfig]).json_schema()


def model_config_schema() -> dict:
    """`model_config.override.yaml`/`model_config.generated.yaml`'s shape: a mapping of
    OpenRouter model id -> `ModelCapabilities`."""
    return TypeAdapter(dict[str, ModelCapabilities]).json_schema()


def environment_schema() -> dict:
    """Each instance's `environment.yaml`'s shape: one `Environment`."""
    return Environment.model_json_schema()


def campaign_schema() -> dict:
    """Each campaign's `campaign.yaml`'s shape: one `Campaign`."""
    return Campaign.model_json_schema()


def components_schema() -> dict:
    """Each parent instance's `components.yaml`'s shape: one `ComponentSpec`."""
    return ComponentSpec.model_json_schema()


def generated_schema_files(schemas_dir: Path = SCHEMAS_DIR) -> dict[Path, str]:
    """`{path: contents}` for every schema file this module generates — the single
    definition both `write_schemas` and `tests/test_schemas.py`'s drift check use, so
    there's exactly one place that decides what "up to date" means."""
    return {
        schemas_dir / "models.schema.json": _dump(models_schema()),
        schemas_dir / "model_config.schema.json": _dump(model_config_schema()),
        schemas_dir / "environment.schema.json": _dump(environment_schema()),
        schemas_dir / "campaign.schema.json": _dump(campaign_schema()),
        schemas_dir / "components.schema.json": _dump(components_schema()),
    }


def write_schemas(schemas_dir: Path = SCHEMAS_DIR) -> list[Path]:
    """Write every generated schema file, creating `schemas_dir` if needed. Returns the
    paths written."""
    schemas_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for path, contents in generated_schema_files(schemas_dir).items():
        path.write_text(contents)
        written.append(path)
    return written
