"""Checks the checked-in `schemas/*.schema.json` files haven't drifted from what
`pqcbench.schemas` would (re)generate right now — the same "keep two derived things in
sync, test it" pattern `agent_ids.EVAL_AGENT_IDS`/`agents.EVAL_AGENTS` already uses. If
this fails, run `pqcbench gen-schemas` and commit the result. Also checks the schemas are
actually valid JSON Schema for the real files they describe, not just present."""

from __future__ import annotations

import json
from pathlib import Path

import jsonschema
import yaml

from pqcbench.campaign import CAMPAIGN_FILENAME, list_campaigns
from pqcbench.config import CAMPAIGNS_DIR
from pqcbench.model_config import OVERRIDE_MODEL_CONFIG_PATH
from pqcbench.models import MODELS_YAML_PATH
from pqcbench.schemas import (
    CAMPAIGN_SCHEMA_PATH,
    COMPONENTS_SCHEMA_PATH,
    ENVIRONMENT_SCHEMA_PATH,
    MODEL_CONFIG_SCHEMA_PATH,
    MODELS_SCHEMA_PATH,
    generated_schema_files,
    write_schemas,
)


def test_checked_in_schemas_match_a_fresh_generation() -> None:
    fresh = generated_schema_files()

    for path in (
        MODELS_SCHEMA_PATH,
        MODEL_CONFIG_SCHEMA_PATH,
        ENVIRONMENT_SCHEMA_PATH,
        CAMPAIGN_SCHEMA_PATH,
        COMPONENTS_SCHEMA_PATH,
    ):
        assert path.is_file(), f"{path} is missing — run `pqcbench gen-schemas`"
        assert (
            path.read_text() == fresh[path]
        ), f"{path} is stale — run `pqcbench gen-schemas` and commit the result"


def test_models_schema_is_valid_json_schema_for_the_real_models_yaml() -> None:
    schema = json.loads(generated_schema_files()[MODELS_SCHEMA_PATH])
    data = yaml.safe_load(MODELS_YAML_PATH.read_text())

    jsonschema.validate(instance=data, schema=schema)


def test_model_config_schema_is_valid_json_schema_for_the_real_override_file() -> None:
    schema = json.loads(generated_schema_files()[MODEL_CONFIG_SCHEMA_PATH])
    data = yaml.safe_load(OVERRIDE_MODEL_CONFIG_PATH.read_text()) or {}

    jsonschema.validate(instance=data, schema=schema)


def test_campaign_schema_is_valid_json_schema_for_every_real_campaign() -> None:
    schema = json.loads(generated_schema_files()[CAMPAIGN_SCHEMA_PATH])

    for name in list_campaigns():
        data = yaml.safe_load((CAMPAIGNS_DIR / name / CAMPAIGN_FILENAME).read_text())
        jsonschema.validate(instance=data, schema=schema)


def test_write_schemas_writes_every_file(tmp_path: Path) -> None:
    written = write_schemas(tmp_path)

    assert set(written) == {
        tmp_path / "models.schema.json",
        tmp_path / "model_config.schema.json",
        tmp_path / "environment.schema.json",
        tmp_path / "campaign.schema.json",
        tmp_path / "components.schema.json",
    }
    for path in written:
        assert path.is_file()
        json.loads(path.read_text())  # valid JSON
