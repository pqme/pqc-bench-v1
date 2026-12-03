# pqc-bench-v1

PQC Bench evaluates coding agents on real-world migrations to post-quantum
cryptography. Each task starts from a pinned repository commit. The harness runs
the agent in Docker, then grades its submitted patch against held-out tests in
separate containers.

## Setup

Use Python 3.13 or later and a running Docker daemon for evaluations.

```bash
conda env create -f environment.yml
conda activate pqc-bench
```

In an existing Python environment, run `python -m pip install -e ".[dev]"`.

Copy `.env.example` to `.env`, set `OPENROUTER_API_KEY`, and enable at least one
per-task message, token, or cost budget for ad hoc runs. The example file lists
the settings and their defaults. For tasks backed by private GitHub repositories,
install the GitHub CLI and run `gh auth login` with an account that can read them.

## Run the benchmark

```bash
pqcbench list-instances
pqcbench run --model anthropic/claude-sonnet-5 --path keycloak-df76eea1 --limit 1
pqcbench view
```

`models.yaml` lists the available OpenRouter models. `--agent` selects the
evaluation agent and defaults to `react`. Run `pqcbench run --help` for the
available options. The harness saves run summaries, Inspect logs, and submitted
patches under `results/`. If grading fails after the patch has been saved,
`pqcbench rescore <log.eval>` retries the unscored samples from that log.

Use [campaigns](campaigns/README.md) to run a fixed set of tasks and trials or
analyze recorded runs.

## Read the results

A task is resolved when every expected fail-to-pass and pass-to-pass test passes.
Fail-to-pass tests measure the target behavior. None-to-pass tests are the subset
introduced by the migration. Pass-to-pass tests check for regressions. Inspect
reports whether each expected test passed, failed, or was absent from the report.

## Repository layout

- [`bench/instances/`](bench/instances/README.md) contains the benchmark tasks and
  their build and test environments.
- [`campaigns/`](campaigns/README.md) contains evaluation specs, run records, and
  analysis.
- `src/pqcbench/` contains the CLI, evaluation harness, and scoring code.
- `schemas/` contains the generated YAML configuration schemas.
- `tests/` contains the unit tests.

See [Contributing](CONTRIBUTING.md) for coding guidelines and checks.
