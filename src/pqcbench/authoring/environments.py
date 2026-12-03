"""Loading an `Environment` spec from `<instance_dir>/environment.yaml`.

Each instance carries its own `environment.yaml`, colocated with `instance.json` — not a
shared `bench/environments/<env_id>.yaml` referenced by a foreign-key `env_id`, which is
what this repo did originally. That indirection assumed build/test recipes would get reused
across instances (e.g. every Java 17 + Maven repo sharing one recipe); in practice they
never did — every instance ended up with module-scoped commands, version pins, or other
details specific to that one repo, so the shared pool held one file per instance anyway,
just one indirection removed from where it was used. Colocating the file removes that
indirection without losing anything: `Environment.id` still exists for readable Docker
image tag prefixes (`docker/image.py::env_image_tag`), it just no longer has to be globally
unique across a shared directory.
"""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from pqcbench.authoring.draft import ENVIRONMENT_FILENAME
from pqcbench.schema import Environment


def _parent_id(instance_dir: Path) -> str | None:
    """The `parent_id` in `instance_dir/instance.json`, if there is one (a component
    variant), else `None`."""
    instance_file = instance_dir / "instance.json"
    if not instance_file.is_file():
        return None
    return json.loads(instance_file.read_text()).get("parent_id")


def load_environment(instance_dir: Path) -> Environment:
    """Load and schema-validate `instance_dir/environment.yaml`.

    A component variant without an `environment.yaml` of its own uses its parent's, so it
    can't drift when the parent's build or test recipe changes. A variant that needs a
    narrower `test_command` has a file of its own, which may differ from the parent's only in
    how tests are run (`validate.check_variant_consistency`)."""
    path = instance_dir / ENVIRONMENT_FILENAME
    if not path.is_file():
        parent_id = _parent_id(instance_dir)
        parent_path = instance_dir.parent / parent_id / ENVIRONMENT_FILENAME if parent_id else None
        if parent_path is None or not parent_path.is_file():
            raise FileNotFoundError(f"no {ENVIRONMENT_FILENAME} at {parent_path or path}")
        path = parent_path
    return Environment.model_validate(yaml.safe_load(path.read_text()))
