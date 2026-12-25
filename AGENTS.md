<!-- qqtools-governance:branch-model=v1 -->
<!-- qqtools-governance:strip-dot-dev=v1 -->
<!-- qqtools-governance:agents-owner=kzhoa -->
<!-- qqtools-governance:no-pr-required=v1 -->
<!-- qqtools-governance:workflow-policy=v1 -->
<!-- qqtools-governance:release-model=v1 -->

# AGENTS.md

Shared execution contract for agents working on qqtools. Private config (read `.codex/AGENTS.md` if present) may supplement preferences, never override public contracts or gates. Public development, validation, and release must not depend on private or git-ignored files.

## Engineering boundaries

- Inspect relevant code, tests, and specs before editing; keep changes scoped, preserve unrelated work, and report material assumptions.
- Keep affected public contracts and docs aligned with behavior; private planning docs are never public deliverables.
- Use standard project tooling; do not modify shared/system environments, dependency installs, or unrelated external files unless explicitly required.

## ADR-protected behavior

- A spec behavior that cites an ADR is protected. Read the cited rationale before changing it. Obtain explicit repository owner approval for the specific behavior change in the current task **before editing**. Approval to refactor, harden, or upgrade does not authorize adding prerequisites or changing the workflow.
- Never remove a citation, rewrite an ADR, or weaken a test to bypass approval. Behavior-preserving edits need no additional approval. Keep one concise, current rationale per decision. Put behavior in the spec and leave history in Git.

## Scenario navigation

Load only the guide needed for the current task:

| Scenario | Reference |
| --- | --- |
| Implementation and code review | [Code style](docs/development/code-style.md) |
| qexp CLI output, visual language, and Core commands | [qexp CLI design §6.4](docs/spec/qexp/qexp_cli_design.md#64-visual-language-and-core-command-surface) |
| Commits, feature state, promotion, release | [Development workflow](docs/development/development-workflow.md) |
| Environment setup, dependencies, tool maintenance | [Developer tooling](docs/development/developer-tooling.md) |
| Writing or moving documentation | [Documentation guide](docs/development/documentation-guide.md) |
| Test selection, isolation, execution, evidence | [Test governance](docs/development/test-governance.md) |
| Temporary compatibility, persisted formats, upgrades (L0–L3) | [Compatibility governance](docs/development/compatibility-governance.md) |
| Protected files, workflow changes, owner credentials | [Repository governance](docs/development/repository-governance.md) |

## Branch model

- Branch substantial changes as `feat/*` or `feature/*` from current `dev`.
- Promote `feat/* -> dev` by squash, then `dev -> main` by validated fast-forward. Keep `main` an ancestor of `dev`. Never merge features directly into `main` or force-push `dev`/`main`. PRs are optional for owner-driven development.
- **Owner release-metadata commit**: Once release contents are on `dev`, the owner may commit version metadata (`src/qqtools/version.py` and `CHANGELOG.md` only) directly to `dev`; that exact SHA must pass `release preflight` before `dev -> main` promotion.
- **Manual release exception**: The owner may explicitly use [administrator manual release](.github/publish.md), preserving validation gates, public-history integrity, `.dev/**` exclusion, and `main` ancestry in `dev`.

## Feature-local agent state

- Optional `.dev/**` stores disposable, non-sensitive feature context only (no secrets or private plans).
- Promotion must strip `.dev/**`; CI rejects `.dev/**` on `dev` and `main`. Features must remain self-contained without private docs.

## Feature promotion

- Except for the owner release-metadata commit, ensure the feature contains current `dev` and passes governance + complete preflight (with `.dev/**` stripped) via the promotion workflow before `dev` advances.
- Create one squash commit with current `dev` as parent, attest that exact commit through the promotion workflow, and delete the feature branch only after push succeeds.
- Reserve `promote:` commit subjects strictly for ready-to-integrate promotion requests.

## Dev release promotion

- Dispatch from current `dev` and validate `release preflight` on that exact SHA; abort if `dev` advances.
- Verify `main` ancestry and fast-forward `main` to the validated commit (no extra squash or merge-back). Release tags must point to commits reachable from `main`. Follow [Development workflow](docs/development/development-workflow.md) for dispatch commands and owner-credential workflow promotion.

## Validation

- Commands (Python 3.13, Linux required for preflight; missing prerequisites must fail, not skip):
  - `./scripts/dev test [pytest args]` — selected tests (Unit by default)
  - `./scripts/dev preflight` — **`feature preflight`** (`--profile feature`): static/governance, Unit, `tests/unit/torch`, non-`qexp` integration, and representative `qexp` subset in `.[full]`
  - `./scripts/dev preflight --profile release --release-actor kzhoa` (optional `--release-base`/`--release-head`) — **`release preflight`**: sequentially runs `unit` (`scripts/ci/run_preflight.py --profile release-source`, including `check_release_commit.py validate`, static/governance, Unit, `tests/unit/torch`, non-`qexp` integration, `RELEASE_SLOW_INTEGRATION_NODES`) and `qexp-integration` (`scripts/qexp_integration_gate.py`) in minimal `qexp` env (no optional `rich`). `feature preflight` does not satisfy `release preflight`.
  - `./scripts/dev env` — optional IDE environment
- During development, run checks appropriate to changed behavior (and applicable static checks for docs) and report actual results.
- Before validation, run `ruff check --fix` (never `--unsafe-fixes`) and `ruff format` on changed files only; review the diff and preserve unrelated edits. Final validation and CI checks must remain read-only.
- Before requesting integration, run governance (`python3 scripts/checks/check_repository_governance.py`), `ruff check src tests scripts`, `ruff format --check src tests scripts`, and focused tests locally. Local `./scripts/dev preflight` is recommended (required only when explicitly requested by task/policy); the promotion workflow runs complete preflight on the exact candidate before `dev` advances.
- Add/update regression tests for fixed executable defects; record unrelated defects without expanding scope. Never weaken assertions, hide failures, skip required coverage, or waive mandatory gates on known baseline failures.

## Workflow governance

Agents must not create, delete, rename, or modify any file under `.github/workflows/**` unless the repository owner has explicitly approved that workflow change in the current task.

- Workflows are stable infrastructure: never add temporary, one-shot, recovery, or code-editing workflows. If existing workflows cannot support a task, pause and ask the owner.
- Approved changes must preserve ownership checks and update the allowlist per [Repository governance](docs/development/repository-governance.md). Owner credentials alone are not approval.

## Compatibility governance

- Declare an operational level (**L0–L3**, default ceiling **L1** machine-rolling upgrade; **L2/L3** require explicit owner approval) for any persisted-format, runtime-protocol, or upgrade-path change per [Compatibility governance](docs/development/compatibility-governance.md#operational-compatibility-gate).
- Register temporary compatibility behavior in `docs/spec/compatibility-registry.toml` before integration with stable IDs, code markers, and tests; remove shims as early as possible.
- Before changing qexp CLI, init, registration, lifecycle, migration, or ownership, read protected workflows in [qexp_product_spec.md](docs/spec/qexp/qexp_product_spec.md) and invariants in [qexp_runtime_spec.md](docs/spec/qexp/qexp_runtime_spec.md). Breaking protected behavior requires explicit approval and public delivery notes; never rewrite protected tests or specs to hide a regression.

## Protected governance surface

Protected files: `AGENTS.md`, `.github/CODEOWNERS`, `.github/workflows/**`, `scripts/checks/check_release_commit.py`, `scripts/checks/check_repository_governance.py`, `scripts/ci/promotion_provenance.py`.

Only GitHub actor `kzhoa` may intentionally modify this protected governance surface.

- Owner-authorized agents may prepare explicitly approved local edits on the owner's behalf (without granting publication rights to other actors); otherwise pause and request approval. Preserve all governance markers and pass the governance checker.
