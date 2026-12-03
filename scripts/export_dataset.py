#!/usr/bin/env python
"""Export every valid instance under bench/instances/ as one JSON object per line.

Usage:
    python scripts/export_dataset.py [--bench-root bench] [--output dataset.jsonl] [--agent-safe]
                                     [--exclude-variants]

By default this is a full oracle export (SWE-bench-style): each line carries the instance's
gold_patch/test_patch text inline, plus FAIL_TO_PASS/PASS_TO_PASS/NONE_TO_PASS and the
resolved Environment spec. Pass --agent-safe to drop gold_patch/test_patch/environment and
the F2P/N2P/P2P test-id lists — everything an agent must never see (see CLAUDE.md's "Oracle/
agent separation" convention) — leaving just the problem statement and identifying metadata,
suitable for handing to a model or another harness without leaking the answer.

Only instances that pass `pqcbench validate` (schema-valid, no remaining _todo, patch files
present) are included — the same set `load_all_instances` builds the eval dataset from, so
this export always matches what `pqcbench run` would actually evaluate against.

Component variants (see COMPONENT_VARIANTS_GUIDE.md) are exported too, as records with a
`parent_id` (None for a whole-migration instance), so the two tracks separate with a filter;
--exclude-variants leaves them out. Each variant's record carries `starting_patch`, the net
diff from base_commit to the tree its agent starts from, which has to be built by applying the
parent's gold patch and the hole in a scratch checkout of base_commit — so exporting variants
needs network access to the repository (authenticated through `gh auth token`), and a failed
fetch stops the export rather than dropping the variant.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from pqcbench.authoring.export import instance_to_record, variant_starting_patch  # noqa: E402
from pqcbench.authoring.gh_cli import gh_auth_token  # noqa: E402
from pqcbench.authoring.git_runner import SubprocessGitRunner  # noqa: E402
from pqcbench.authoring.validate import load_all_instances  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bench-root", type=Path, default=REPO_ROOT / "bench", help="Path to the bench/ directory."
    )
    parser.add_argument(
        "--output", type=Path, default=REPO_ROOT / "dataset.jsonl", help="Output .jsonl path."
    )
    parser.add_argument(
        "--agent-safe",
        action="store_true",
        help="Drop gold_patch/test_patch/environment/fail_to_pass/none_to_pass/pass_to_pass "
        "— everything an agent must never see.",
    )
    parser.add_argument(
        "--exclude-variants",
        action="store_true",
        help="Leave out component variants (exporting them needs network access, to build "
        "each one's net starting_patch).",
    )
    args = parser.parse_args()

    instances = load_all_instances(args.bench_root, include_variants=not args.exclude_variants)
    if not instances:
        print(f"No valid instances found under {args.bench_root}/instances", file=sys.stderr)
        raise SystemExit(1)

    git = SubprocessGitRunner()
    token = gh_auth_token() if any(i.parent_id for i in instances) else None
    with args.output.open("w") as out:
        for instance in instances:
            instance_dir = args.bench_root / "instances" / instance.id
            starting_patch = (
                variant_starting_patch(instance, instance_dir, git, token)
                if instance.parent_id
                else None
            )
            record = instance_to_record(
                instance, instance_dir, agent_safe=args.agent_safe, starting_patch=starting_patch
            )
            out.write(json.dumps(record) + "\n")

    print(f"Wrote {len(instances)} instance(s) to {args.output}")


if __name__ == "__main__":
    main()
