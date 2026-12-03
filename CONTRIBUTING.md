# Contributing

Use Python 3.13 or later. Install the development dependencies with
`python -m pip install -e ".[dev]"` and run these checks after editing Python code.

```bash
black src tests
pylint src/pqcbench
pyright
pytest
```

- Keep formatting, lint, and type fixes scoped to the code you touch. If a
  diagnostic is a false positive, use a narrowly scoped suppression and explain
  why.
- Cover parsing, validation, scoring, and other nontrivial logic with unit tests.
  Inject subprocess and Docker clients so tests can exercise decision logic
  without running containers or making network requests.
- Use Pydantic models for validation. After changing a model with a checked-in
  JSON Schema, regenerate it with `pqcbench gen-schemas`.
- Let validation, build, and test errors surface with enough context to diagnose
  them. Keep abstractions proportional to the behavior they support.
- Keep credentials in environment variables or a local `.env` file.
