# Repository governance

Root [AGENTS.md](../../AGENTS.md) defines mandatory execution rules; [development workflow](development-workflow.md) defines promotion/release commands.

## Protected governance surface

Owner-controlled paths (`kzhoa` only):

- `AGENTS.md`, `.github/CODEOWNERS`, `.github/workflows/**`
- `scripts/checks/check_release_commit.py`, `scripts/checks/check_repository_governance.py`, `scripts/ci/promotion_provenance.py`

Rules:
- Explicit owner instruction authorizes local edits scoped to that request only (not unrelated governance edits, workflow edits, or publication). Local git author config is not owner authorization.
- `.github/workflows/**` changes require explicit owner approval for the workflow change in the current task—even when owner credentials exist.
- Without authorization, pause the protected edits and request owner approval while continuing independent authorized work.

## Stable workflow set

Allowlist (must stay synchronized with [check_repository_governance.py](../../scripts/checks/check_repository_governance.py)):
- `.github/workflows/preflight.yml`
- `.github/workflows/publish.yml`
- `.github/workflows/repository-governance.yml`

Never add temporary, one-shot, recovery, or code-editing workflows. PRs are optional for owner-driven development.

## Workflow publication credentials

- `OWNER_PROMOTION_TOKEN` (Actions secret, created by `kzhoa` as a repo-scoped fine-grained PAT with **Contents: R/W** and **Workflows: R/W**) authenticates final promotion pushes so approved workflow edits and post-promotion push triggers work (no fallback to `GITHUB_TOKEN`; exposed only to the final job after validation). `ACCESS_TOKEN` remains the separate PyPI/publishing secret.
- Automatic promotion requires `kzhoa` as both requesting and rerunning actor, verified against the token's GitHub user API identity.
- Feature promotion emits a GitHub OIDC/Sigstore attestation binding squash commit, tree, parent, source ref/SHA, and run; `dev` push verifies provenance and falls back to full preflight on any mismatch.
- Owner-authorized [administrator manual release](../../.github/publish.md) is a release-route exception only; it never waives validation gates, `.dev/**` exclusion, or `main`-in-`dev` ancestry.

## Validation

```bash
python scripts/checks/check_repository_governance.py
```

Checks root markers, required sections/policy clauses, `CODEOWNERS`, workflow allowlist, and `.dev/**` exclusion on `dev`/`main`. Remote branch/ruleset protection remains owner-managed outside local checks.
