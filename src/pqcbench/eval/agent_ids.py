"""Just the agent ids `pqcbench run` can select via `--agent` — split out of `agents.py`
(which imports `inspect_ai.agent`/`inspect_ai.solver`/`inspect_ai.tool`, part of the same
costly `inspect_ai` import chain `model_ids.py` splits `models.py` away from — see that
module's docstring for the ~1.2s measurement) so `cli/`'s `--agent` shell completion can
list them without paying that cost every time a user hits Tab.

This tuple is the source of truth for "what ids exist" — `agents.py` imports these same
constants for each `AgentConfig.id` rather than repeating the string literals, so there's no
separate list to keep in sync (mirrors how `model_ids.py`/`models.py` both derive from one
`models.yaml` — see that module's docstring).
"""

from __future__ import annotations

REACT_ID = "react"
BASIC_AGENT_ID = "basic-agent"
SWE_AGENT_ACI_ID = "swe-agent-aci"

EVAL_AGENT_IDS: tuple[str, ...] = (REACT_ID, BASIC_AGENT_ID, SWE_AGENT_ACI_ID)
