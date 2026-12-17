---
doc_type: spec
status: active
updated_at: 2026-12-17
archived_at:
---

# Compatibility Governance

Governs temporary compatibility shims and persisted/protocol upgrade paths. Machine-readable ledger: [compatibility-registry.toml](../spec/compatibility-registry.toml).

## Scope and registry rules

- Register every temporary reader, writer, CLI alias, migration path, protocol adapter, warning, or legacy behavior fixture as one `QQTOOLS-COMPAT-NNNN` item before integration. Permanent multi-format support is a product contract, not a registry item.
- Public repo must suffice to build, test, release, and advance every item—never add `pitch_refs`, `decision_refs`, `action_refs`, or top-level `schema_version` (forbidden).
- Allocate `next_id` monotonically; never reuse retired IDs. Completed/purged items leave the ledger permanently (validator checks current checkout only).
- Code markers: `QQTOOLS-COMPAT-NNNN` scanned across tracked `src/`, `tests/`, `scripts/`. `planned` MUST have 0 markers; `compatibility_active` and `legacy_removed` MUST have `>= 1` marker.

## Lifecycle

```text
planned -> compatibility_active -> legacy_removed -> removed from registry
```

- `planned`: public intent registered; no shim code or marker yet.
- `compatibility_active`: new contract is write/default; temporary legacy path active.
- `legacy_removed`: legacy public entry/writer removed; only explicit reader/migrator/adapter/warning remains.
- **Purge (registry removal):** target release reached `transition_purged_in` and all shims, markers, warnings, legacy fixtures, and legacy-rejection tests are deleted so code reads as if the retired contract never existed (keep only invariants needed by fresh projects).
- Versions: exact `X.Y.Z`, with `introduced_in < legacy_removed_in <= transition_purged_in`.
- **Required fields:** `id`, `marker` (identical), `component`, `kind`, module `owner`, public `summary`, `status`, 3 release versions, existing repo-relative `verification` paths; optional append-only `extensions` (`approved_in`, `reason`, chained later version—never overwrite original deadlines) and structured rollout fields.

## Operational compatibility gate

Any change to persisted formats, runtime protocols, or upgrade paths MUST declare normal (and optional recovery) operational levels, supported source versions, mixed-version range, normal/recovery commands, workload continuity, and measurable interruption budget.

### Operational migration levels

| Level | Name | Max operator action (machine scope or broader) | Running workloads | Policy |
| --- | --- | --- | --- | --- |
| **L0** | Hot compatible | Upgrade package only; no restart or migration command | Uninterrupted | Allowed when old running processes remain safe with no durable activation |
| **L1** | Machine rolling | Upgrade package + restart global agent one machine at a time (`pip install --upgrade` + `qexp agent restart`); agent auto-discovers all registered projects | Continue; restarted agent recovers supervision & terminal pub | **Default ceiling** for new `qexp` persisted/protocol changes |
| **L2** | Coordinated agent stop | Stop all agents, run one machine-level coordinator for all discoverable projects, restart agents | Continue (never stop/drain training) | Requires evidence that L1 is unsafe + explicit owner approval |
| **L3** | Workload drain | Stop admission and wait/terminate workloads before migration | Interrupted/drained | **Forbidden** for `qexp` unless explicitly owner-approved per-item (historical exceptions: `QQTOOLS-COMPAT-0024` 1.3.27→1.3.28, `QQTOOLS-COMPAT-0029` 1.3.35→1.4.0) |

Hard constraints:
- Per-project manual migration (`cd`, `doctor`, activation IDs, manual journal loops) cannot satisfy L0/L1/L2. Never advertise a higher recovery level as the normal path.
- Major-version bumps do not waive running-workload continuity. Build required migration infrastructure before introducing a new persisted writer—never ship a drain-required schema first.
- Verification must exercise the declared normal level using **real released source packages and live writers** (not just target code reading static old files). Cover all writers (agents, runners, CLIs, recovery, unfinished ops) and long-lived legacy Attempts.
- Concurrent-write safety: prove backfill preserves writes before/after scan; a new marker cannot fence an old writer that does not consult it; verify old readers *and* whole-record writers against additive defaults/projections.
- Runtime isolation: migration must never block supervision, lease renewal, terminal reconciliation, or compatible scheduling; bound resource/I/O budgets and isolate failed project writes without disabling unrelated projects.
- Removing a live writer and removing historical-data migration require separate evidence; do not drop needed adapters solely on release count.

## Commands

```bash
python scripts/checks/check_compatibility_registry.py validate
python scripts/checks/check_compatibility_registry.py plan --release-version X.Y.Z
python scripts/checks/check_compatibility_registry.py check --release-version X.Y.Z
```

- `validate`: checks schema, markers, rollout metadata, and verification paths.
- `plan`: lists state transitions/removals due for `X.Y.Z` (run and resolve before release bump).
- `check`: enforced in release preflight for the committed version (fails on wrong state or past-purge items).
