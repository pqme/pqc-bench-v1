"""Just the model ids `pqcbench run` can evaluate — reads `models.yaml` directly rather
than importing `models.py` (whose `ModelConfig` subclasses `inspect_ai.model.
GenerateConfig`, a genuinely costly import: ~1.2s measured, dominated by `inspect_ai`'s own
import chain), so `cli.py`'s `--model` shell completion can list them without paying that
cost every time a user hits Tab.

Both this and `models.EVAL_MODELS` parse the same `models.yaml` file — there's no separate
list to keep in sync (and no test needed for that, unlike when this tuple was hand-written
and could silently drift from the real roster).
"""

from __future__ import annotations

import yaml

from pqcbench.config import PROJECT_ROOT

MODELS_YAML_PATH = PROJECT_ROOT / "models.yaml"


def _load_eval_model_ids(path=MODELS_YAML_PATH) -> tuple[str, ...]:
    raw = yaml.safe_load(path.read_text()) or []
    return tuple(entry["id"] for entry in raw)


EVAL_MODEL_IDS: tuple[str, ...] = _load_eval_model_ids()
