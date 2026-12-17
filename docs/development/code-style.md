# Code style

Repo-specific rules for agents editing and reviewing `qqtools`. Root [AGENTS.md](../../AGENTS.md) owns gates; [pyproject.toml](../../pyproject.toml) owns Ruff config. Apply only to new/changed code—do not rewrite unrelated files.

## Format and lint

- Ruff owns layout and import sorting (`line-length = 120`, LF, `target-version = py311`). Assigned lambdas are permitted; do not add lint rules for preference.
- Before validation: `ruff check --fix <changed>` + `ruff format <changed>` (never `--unsafe-fixes`).
- Repo checks (see [developer tooling](developer-tooling.md)):

```bash
ruff check src tests scripts
ruff format --check src tests scripts
```

## Public API, naming, and versions

- Preserve existing `q`-prefixed public names (`qDict`, `qPipeline`); use `q` prefix only when extending an existing family.
- Public API changes must update re-exports, `__all__`, `.pyi` stubs, tests, and docs together. Assess breaking renames under [compatibility governance](compatibility-governance.md).
- Python version split: package metadata declares `>=3.11`, CI tests `>=3.12`, standard dev tooling uses `3.13`. Keep library code compatible with the declared minimum; prefer `list[str]`, `dict[str, int]`, `str | None` in new code without bulk-converting untouched files.

## Imports, errors, and output

- Keep optional dependencies behind feature boundaries; importing unrelated modules must not require optional extras. Catch `ImportError` narrowly so broken installed deps are not masked as absent extras.
- Prefer normal explicit imports over new dynamic global injection or lazy proxies unless startup cost or optional-dep isolation requires deferral.
- Validate external inputs explicitly (do not rely on `assert` or type hints for runtime safety—`assert` is stripped under `-O`). Do not mask unexpected failures with success-shaped defaults.
- Comments/docstrings: English only; explain non-obvious invariants/contracts, not line-by-line narration. Do not propagate author-specific comment prefixes.
- Temporary compatibility requires a [compatibility-registry.toml](../spec/compatibility-registry.toml) entry + marker, never a bare `TODO`.
- Keep CLI presentation at CLI boundaries; avoid `print` in reusable library code and preserve documented structured-output contracts.
- For `qexp` human CLI output, follow [qexp CLI design §6.4](../spec/qexp/qexp_cli_design.md#64-visual-language-and-core-command-surface) and check sibling commands in `CORE_COMMAND_FAMILIES` (`src/qqtools/plugins/qexp/cli/command_spec.py`).
