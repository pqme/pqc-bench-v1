"""Which agent scaffolding runs a sample, alongside `models.py`'s roster of models — the
pluggable-agent axis (`agents.py`) and this repo's own from-scratch Agent-Computer-Interface
tool surface (`aci_tools.py`). Never imported by `authoring/` or `docker/` — only `cli/` and
`inspect_task/` reach into this package; see those modules for how an agent is selected and
wired into an Inspect Task."""
