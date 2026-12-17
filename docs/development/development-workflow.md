# Development workflow

Execution sequence for feature work, promotion, and release. Root [AGENTS.md](../../AGENTS.md) owns branch rules and mandatory gates; see [developer tooling](developer-tooling.md), [code style](code-style.md), [test governance](test-governance.md), [compatibility governance](compatibility-governance.md), and [repository governance](repository-governance.md).

## Feature development

1. Branch `feat/*` or `feature/*` from current `dev`. Reuse the shared default `~/.local/share/qqtools/tox/unit` env ([environment ownership](developer-tooling.md#environment-ownership)).
2. Keep disposable, non-sensitive feature state in `.dev/work-item.md` if useful (no secrets, credentials, or private pitches). Promotion strips `.dev/**`; CI rejects `.dev/**` on `dev`/`main`.
3. Update affected specs/guides alongside code ([documentation guide](documentation-guide.md)); register any temporary compatibility before integration.
4. Run smallest disproving tests + `ruff check --fix` / `ruff format` on changed files. Before requesting promotion, run locally:
   - `python scripts/checks/check_repository_governance.py`
   - `ruff check src tests scripts` and `ruff format --check src tests scripts`
   - relevant focused tests (`./scripts/dev preflight` is recommended for risky changes, required only when explicitly specified).
5. Commit with a descriptive subject (no `Co-Authored-By` or AI trailers). **Reserve `promote:` commit subjects strictly for ready-to-integrate promotion pushes**—never use `promote:` just to save work or request review. Never rebase `dev`/`main` or merge a feature directly into `main`.

## Feature promotion (`feat/*` → `dev`)

- Preconditions: feature contains current `origin/dev`; candidate tree with `.dev/**` stripped passes governance + full preflight in the promotion workflow before `dev` advances.
- Workflow mechanics (see `.github/workflows/repository-governance.yml` and `preflight.yml` for exact job definitions):
  - Classifies paths against `origin/dev`, strips `.dev/**`, validates exact `candidate_tree` (including 6 minimal-env `qexp` shards when `qexp`/shared CI/packaging paths change, plus slow `qpipeline→qexp` node when `qpipeline` changes).
  - Verifies `origin/dev == base_dev_sha` and tree equality before creating 1 squash commit, emitting GitHub OIDC/Sigstore provenance, pushing via `OWNER_PROMOTION_TOKEN` ([credentials](repository-governance.md#workflow-publication-credentials)), and deleting the feature branch.
  - `dev` push verifies provenance to avoid repeating the feature gate; unverifiable provenance falls back to full preflight.
- Local session need not stay open after dispatch; retain run URL + candidate SHA. Failed gates leave `dev` unchanged.

## Dev promotion (`dev` → `main`)

```bash
gh workflow run repository-governance.yml --ref dev -f operation=promote-dev-to-main
```

- Exact `dev` SHA must pass `Release preflight (Python 3.13)` (source checks + all 6 latest-attempt `qexp` shards + exact-SHA/stripped-tree provenance + 100% nodeid coverage).
- Aborts if `dev` advances mid-run. Verifies `main` is an ancestor and fast-forwards `main` to that exact commit (no re-squash, force-push, or merge-back).
- **Evidence reuse:** Only `kzhoa`-requested & `kzhoa`-rerun completed `Release preflight (Python 3.13)` runs on `dev` within 24h for the identical SHA are reusable (feature preflight and provenance-only runs never satisfy release evidence; in-progress runs wait up to 20 min; failures/timeouts fail closed).

## Standard administrator version release

Owner-only metadata exception after all release features reach `dev` (never mix code/tests/config/workflows into the metadata commit):

1. **Freeze & inspect:** Fetch `main`, `dev`, tags; verify `main` is ancestor of `dev` and no promotion is in flight.
2. **Plan compatibility** on clean checkout at `origin/dev` ([commands](compatibility-governance.md#commands)):
   ```bash
   python scripts/checks/check_compatibility_registry.py plan --release-version X.Y.Z
   ```
   Resolve every due action before bumping the version.
3. **Commit release metadata directly to `dev`** (strictly `src/qqtools/version.py` + `CHANGELOG.md`, no `promote:` prefix):
   ```bash
   release_base=VALIDATED_DEV_SHA
   git fetch --no-tags origin main dev
   test "$(git rev-parse HEAD)" = "$release_base"
   test "$(git rev-parse origin/dev)" = "$release_base"
   git add src/qqtools/version.py CHANGELOG.md
   test "$(git diff --cached --name-only | sort)" = \
     "$(printf '%s\n' CHANGELOG.md src/qqtools/version.py)"
   git commit -m "release: prepare vX.Y.Z"
   git push origin HEAD:dev
   ```
4. **Wait for `release preflight`** on that exact `dev` SHA (`preflight.yml` runs full release profile because there is no feature provenance). Do not promote to `main` until green.
5. **Promote `dev` → `main`:**
   ```bash
   gh workflow run repository-governance.yml --ref dev -f operation=promote-dev-to-main
   ```
6. **Tag the validated commit** (never move a published tag):
   ```bash
   release_tag=vX.Y.Z
   release_commit=VALIDATED_COMMIT_SHA
   git fetch origin main dev
   test -z "$(git ls-remote --tags origin "refs/tags/$release_tag")"
   test "$(git rev-parse origin/main)" = "$release_commit"
   git merge-base --is-ancestor "$release_commit" origin/dev
   git tag -a "$release_tag" "$release_commit" -m "Release $release_tag"
   git push origin "refs/tags/$release_tag"
   ```
7. **Verify `publish.yml`:** Confirms tag reachability from `main`, version/changelog match, isolated clean-venv wheel smoke test outside repo (`PYTHONPATH` unset), GitHub Release, and PyPI publish of untouched `dist/*`. On failure follow [same-version retry rules](../../.github/publish.md#retry-a-failed-release-with-the-same-version).

For non-standard releases, the owner may explicitly authorize the [administrator manual release](../../.github/publish.md).
