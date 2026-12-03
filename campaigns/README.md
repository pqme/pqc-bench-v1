# campaigns

A campaign is a named, frozen evaluation: which instances, agents and models to run, how
many trials each, and the settings that affect results. Each one lives in its own
git-tracked directory:

```
campaigns/<name>/
  campaign.yaml      # the spec (hand-edited; schema: schemas/campaign.schema.json)
  exclusions.yaml    # results ruled out, with reasons (written by `campaign exclude`)
  runs/run-<id>.json # one per round of `campaign run`, append-only, never edited by hand
  analysis/          # `campaign analyze` output, regenerable from runs/ + exclusions.yaml
```

Inspect logs and agent patches are large, so they stay in the gitignored
`results/campaigns/<name>/{inspect-logs,patches}/`.

## Workflow

```bash
pqcbench campaign init batch-3 --all-instances -m openai/gpt-6-luna-pro -m google/gemini-3.8-flash
#   or: -i <instance> -i <instance> ... ; --trials 2 ; --agent react ; --description "..."
pqcbench campaign run batch-3 --dry-run   # which cells would run
pqcbench campaign run batch-3
pqcbench campaign status batch-3          # progress, pass rate, cost; --missing lists short cells
pqcbench campaign analyze batch-3         # writes analysis/
pqcbench campaign list
```

`init` copies the result-affecting settings (`temperature`, `max_output_tokens_per_turn`,
`max_tool_output_bytes`, `bash_timeout_seconds`, `enable_compaction` and the three
per-instance budgets) from `.env` into `campaign.yaml`. Every run of the campaign uses the
pinned values, whatever `.env` says later. Throughput settings (concurrency, timeouts) and
the whole-run budgets still come from `.env`. `--all-instances` writes every valid instance
out as an explicit list, so instances added to the bench later don't join on their own.

A *cell* is one (instance, agent, model). `campaign run` fills every cell that has fewer
valid results than `trials`, one trial per cell per round, and each round writes its own
`runs/run-<UTC timestamp>-<suffix>.json`. A valid result is scored and not excluded:

- A sample that **errored** doesn't count, so after a crash just run again. If only the
  scoring failed, `pqcbench rescore results/campaigns/<name>/inspect-logs/<log>.eval`
  scores the saved patch without re-running the agent and updates the campaign's run file.
- A sample **stopped by a budget limit** counts. It's a real outcome under the campaign's
  budget, and retrying it would give that cell more budget than the others.

## Re-running, adding trials, changing the spec

- **Redo some results** (e.g. a harness bug hit them): exclude them with a reason, then run.

  ```bash
  pqcbench campaign exclude batch-3 --run 20261018T160554Z-bde56a --instance keycloak-df76eea1 \
      --reason "stale build cache"
  pqcbench campaign run batch-3
  ```

  Every result matching all the given filters (`--run`, `--instance`, `--agent`,
  `--model`) is excluded. `--run` alone drops a whole run, and `--instance` alone drops every
  result for that instance. Nothing is deleted. Excluded rows go to `analysis/excluded.csv`
  with their reason.
- **More trials**: raise `trials` in `campaign.yaml` at any time, then run. Going from 1 to 3
  runs two more rounds. Lowering it below what a cell already has makes `run`/`analyze`
  refuse until the extra results are excluded, so trial counts never differ silently.
- **Only some instances**: `campaign run batch-3 -i <instance>` fills only those cells.
- **Add instances, agents or models**: edit the lists; the next run fills the new cells.
  A removed one's results are kept on disk but ignored.
- **Change a pinned setting**: results from before and after would measure different
  things, so `run`/`status`/`analyze` refuse while non-excluded results ran with other
  settings. Start a new campaign instead.
- **Re-measured instance**: each run records the instances' `discovery_fingerprint`. If an
  instance's gold/test patches or environment changed since, its old results are flagged
  until excluded (`campaign exclude <name> --instance <id> --reason ...`).

## Analysis output

- `results.{json,csv}`: one row per counted trial. `note` is a one-line, plain-language
  summary of each result (`passed`, `stopped by cost budget limit; build failed`,
  `rejected: modified a test file`, `1 of 29 fail-to-pass tests failing`, ...), built from
  `termination_reason` plus `rejection_reason`. Repeated trials of a cell are told apart
  by `source_run`.
- `summary.csv` reports cells, complete cells, results, passes, pass@1, and costs for each
  agent, model, and track. The tracks are whole migrations (`whole`) and component
  variants (`component`).
- `results.csv` and `excluded.csv` also carry `track`, `parent_id`, `component` and
  `component_role` (empty for a whole migration).
- When the campaign has component variants, three more files relate them to their parents:
  `profile.csv` (each parent's result beside each of its components', one row per instance
  per agent and model), `compositional.csv` (per parent: whole results vs the sum of its
  components', `all_components_passed`, and `integration_gap`, true when every component
  result passed but not every whole one) and `by_role.csv` (components pooled across parents by
  shared role, e.g. how a model does at `keygen` in general). Variants of one parent are not
  independent samples, so read these per parent, not as a bigger sample.
- For a whole migration with measured component variants, which components its failed tests
  implicate, as lists, never a string to split. `results.json` has a nested
  `component_diagnosis`: `failing_components` (a failed test points at that component
  alone), `shared_failed_groups` (each set of components one failed test implicates
  together), `components` (per component: `isolating_failed` and `shared_failed` test IDs,
  `isolating_total`), `uncovered_failed` (failed fail-to-pass tests no component's hole
  fails) and `regressed_failed` (the same for pass-to-pass). `results.csv` has those four
  lists as JSON-array columns (`json.loads`), empty without a diagnosis.
- Test file changes, which are discarded before scoring (the rest of the submission is
  scored): `test_files_added`, `test_files_modified`, `test_files_deleted` and
  `test_files_renamed` count them, and `stripped_test_changes` lists each one as
  `{path, change, old_path}` (a JSON array in the CSV). The counts are empty for runs from
  before stripping, when such a submission was rejected (`test_file_modified`).
- Tests inside source files (Rust `#[cfg(test)]` items), which are restored to their starting
  version before the tests run: `inline_tests_restored` counts the ones the submission
  edited or deleted, `inline_tests_dropped` the ones it added, and `embedded_test_restores`
  lists them per file as `{path, restored, dropped, unrestorable}` (`unrestorable`: the
  submission removed the module or file around them, so those tests did not run).
- Per-test outcomes: `fail_to_pass_failed`/`fail_to_pass_absent` and
  `pass_to_pass_failed`/`pass_to_pass_absent` split the tests short of passing into
  *failed* (reported, did not pass) and *absent* (never reported: the package did not
  build, the runner stopped first). `rejection_reason` is `tests_failed` when any expected
  test failed and `tests_missing` when none failed but some were absent. Empty when no
  tests ran, and for runs from before this split. Use task resolution (`score`) as the
  primary outcome, not pooled test counts.
- With more than one model, `paired.csv` (one row per task: each model's `:resolved` share
  of trials and `:outcome`, plus `repository` and `split_provenance`) and
  `paired_summary.csv` (per pair of models: tasks both, only one or neither resolved, and
  the distinct repositories behind each). Tasks from one repository or one split upstream
  change are not independent samples; with one trial, keep the comparison descriptive.
- `component_failures.csv`: every failed test of those results, one row per (test,
  component it implicates): `kind` is `isolating`, `shared`, `uncovered` or `regressed`
  (the last two with an empty `component`), and `components` (a JSON array) lists every
  component the test implicates. Group by `component` and `kind` directly.
- When some result has a component diagnosis: `component_summary.csv` (one row per result
  and component: `role`, `implicated` when an isolating test failed, `isolating_failed` of
  `isolating_total`, `shared_failed`) and `component_by_role.csv` (per agent, model and role:
  results that implicate it alone, only together with other components
  (`implicated_shared_only`), or not at all). Components whose variant names no shared role
  are pooled under `(no shared role)`.
- Trajectories, read from the campaign's Inspect logs (`results/campaigns/<name>/
  inspect-logs/`, not in git): `trajectory_steps.csv` (one row per tool call: `kind` is
  explore/edit/build/test/git/other, `error` the tool error type such as `timeout`, `command`
  the first 300 characters), `trajectories.csv` (per result: steps per kind, tool errors,
  `first_edit_step`/`first_build_step`/`first_test_step`, `ran_tests`,
  `edits_after_last_test`, `last_step_kind`) and `trajectory_summary.csv` (per agent, model and
  outcome: means, medians and each kind's share of tool calls), and `agent_attempts.csv` (one
  row per build or test command the agent ran in its own sandbox, in order: `kind`, `runner`,
  `outcome` passed/tests_failed/compile_error/build_failed/timed_out/unknown, and
  `tests_passed`/`tests_failed` of the tests it could see, where the runner reported them).
  `analyze` refuses if a counted result has no transcript.
- `excluded.csv`: excluded results with `excluded_reason`.
- `instances.csv`: gold patch size (files, new files, hunks, lines added/removed,
  dependency files excluded) and fail_to_pass/pass_to_pass counts. Join on `instance_id`.

Per-turn detail (tokens, cost and stop reason for each model call) stays in the run files
under `models[].samples[].turns`. Each run file's `metadata` records the settings, the
Inspect version, the agents and models, and a `campaign` block (name, trial target,
instance fingerprints). It records nothing that identifies the machine.

## Controls and carried-over runs

- `pqcbench check-controls --campaign <name>` grades every instance's reference solution
  (expected correct) and its starting code with no submission (expected: no fail-to-pass
  test passes) through the scorer agents are graded by, and writes `controls.json` with the
  harness revision. Run it on the commit the campaign will run from.
- `pqcbench campaign carry-over <name> --from <campaign> --run <id> --log <.eval> --reason
  ...` rescores another campaign's run with the current scorer and adds it as a new run,
  when only grading changed since: the agent-facing harness files, the model's
  `models.yaml` entry and the instance fingerprints are unchanged, and the pinned settings
  are equal except a per-instance budget this campaign raises that no sample reached.
  `--dry-run` runs only the checks; `--accept-change <file>` accepts a reviewed
  agent-facing change. `--skip-instance <id>` leaves an instance out of the carried run, e.g. one
  re-measured since, to be run again with `campaign run -i <id>`. The new run's `metadata.campaign.carried_over` records the source
  campaign, run, harness and settings.

## Runs from elsewhere

`pqcbench campaign import <name> <run-*.json>...` copies run files from ad-hoc `pqcbench
run`s (another machine, or before campaigns existed) into a campaign. Every sample has to
belong to one of its cells, and the recorded settings have to match the pinned ones. Such
runs have no instance fingerprints, so a later re-measured instance isn't detected for
them. `initial-2026-09` holds the runs formerly in `results-collected/`.
