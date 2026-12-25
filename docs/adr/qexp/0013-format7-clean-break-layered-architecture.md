---
doc_type: adr
adr_id: ADR-QEXP-0013
status: accepted
updated_at: 2026-12-23
archived_at:
supersedes: [ADR-QEXP-0002, ADR-QEXP-0003, ADR-QEXP-0009, ADR-QEXP-0010]
superseded_by:
---

# ADR-QEXP-0013: Format-7 Clean-Break Layered Architecture and Class A Mount Qualification

## Context

After repeated L1/L2 transitions across `1.3.x`–`1.5.0`, the pre-cutover `qexp` codebase had
accumulated deep cross-layer coupling, multiple compatibility layers (`format_5_6`, `cursor_v1`,
`ranked-queue-v1` activation fences, `qexp admin migrate`, `MachineRuntime` v1/v2 bridges,
`SOCK_SEQPACKET` project I/O workers, SQLite local observation caches, and a machine-rolling
upgrade coordinator carrying legacy migration plugins). Maintaining concurrent old-writer safety
across those overlapping protocols created significant complexity and prevented simplifying core
durability primitives, lock hierarchies, and bounded shared-FS queries.

## Decision

Execute an owner-approved **L3 clean-break cutover** to the Format-7 layered architecture:

1. **Flat Format-7 Project schema and `MachineRuntime` v2 (zero legacy runtime fallback):**
   - Shared Projects initialize flat `schema/version.json` (`name: "qexp-runtime"`, `format: 7`,
     `minimum_reader_format: 7`) with zero `required_capabilities` wrapper. Legacy Format 5/6 and
     nested-Format-7 roots fail closed before mutation (`FailClosedError`).
   - Local `MachineRuntime` adopts `schema_version: 2` (`projects-registry.json`, single-file
     10-state `LocalResponsibilityRecord`, Option C single-file `preemptible-lease.json`).
   - All pre-Format-7 migration coordinators, plugin journals, and activation bridges are retired;
     `qexp admin upgrade` retains a static Format-7 `NoActiveUpgrade` shell (with fail-closed
     explicit `-p` Project schema inspection). This supersedes
     [ADR-QEXP-0009](0009-staged-cpu-lane-rollout.md) and
     [ADR-QEXP-0010](0010-machine-rolling-upgrade-coordinator.md).

2. **Strictly acyclic L0–L4 10-package architecture with AST-enforced gates:**
   - Organize `src/qqtools/plugins/qexp/` into L0 (`kernel`, `storage`), L1 (`machine`, `project`,
     `isolation`), L2 (`execution`, `projections`), L3 (`agent`), and L4 (`app`, `entry`), alongside
     the 3-file pure-stdlib `src/qqtools/qexp/` progress SDK.
   - Enforce layer DAG imports, L4 boundaries (`agent ↛ project/projections`, `execution ↛ project/isolation`,
     `entry/worker ↛ machine` and `app` except the two AST-allowlisted advisory publishers
     `app.notifications.delivery` and `app.progress.projector`), and explicit shared (15) + local (9)
     lock-rank ownership via static unit gates (`tests/unit/qexp/gates/`).
   - Replace `SOCK_SEQPACKET` project I/O with `AF_UNIX SOCK_STREAM` `QXP2` 4-slot isolated workers
     governed by explicit `OperationContract` bounds, executor epoch fencing, and binding authority
     guards.

3. **Reinstate Class A two-endpoint filesystem qualification for multi-writer Projects:**
   - Reverse [ADR-QEXP-0003](0003-remove-filesystem-qualification-gate.md) for multi-writer shared
     Projects. Before enrolling multiple machines on a shared filesystem, operators run two-endpoint
     qualification (`qexp admin qualify-mount --mode two_endpoint --role alpha|beta`) proving
     exclusive link creation, `fsync` durability, cross-endpoint `flock` mutex, handoff visibility,
     and Class A exclusive isolation, persisted at `project/mount-qualification.json`.
   - Shared truth adopts pinned `O_NOFOLLOW` directory-fd primitives, `VersionedCasCell`, and
     pre-write `ScopeFence` pending marks, building on the foundational locking and fencing rules of
     [ADR-QEXP-0001](0001-shared-filesystem-coordination.md).

4. **Pure shared-FS CoW projections and bounded queries (zero SQLite):**
   - Replace the legacy partition/slot ready index ([ADR-QEXP-0002](0002-ready-index-and-portable-work-budget.md))
     and SQLite `LocalObservationCache` (deleting Local Lock Rank `90`) with monotonic `ScopeFence`-fenced
     CoW page stores (`projections/ready/`, `projections/dependencies/`, and 6-view
     `projections/observation/` over 16 `obs:00..0f` shards) plus `kernel.WorkBudget` bounded
     admission and bounded cursor pagination.
   - All read-only query paths operate strictly read-only (`read_only_guard(process_wide=True)` and
     `chmod 0555` safe) with zero local cache writes or lock creation.

5. **Clean progress channel naming:**
   - Standardize the runner-injected progress mailbox environment variable to `QEXP_PROGRESS_PATH`
     pointing to `<MachineRuntime>/evidence/<project_id>/<attempt_id>/progress.json` (carrying wire
     `protocol_version = 3` JSON), with `DEFAULT_PROGRESS_INTERVAL_SECONDS = 30.0` and fail-closed
     no-mailbox launch behavior on unreadable/malformed `progress-policy.json`.

## Rejected Alternatives

- **Continue incremental L1/L2 dual-format evolution in place:** Preserving simultaneous support for
  Format 5/6/nested-7 schemas, legacy `ready_v3`, SQLite observation caches, and rolling upgrade
  plugins would have prevented enforcing a clean L0–L4 DAG and doubled test/maintenance surface.
- **Keep SQLite `LocalObservationCache` for bounded observation queries:** SQLite WAL caches
  cannot be created under read-only/networked runtimes, add a local lock rank (`90`), and duplicate
  truth already served with bounded CoW secondary views directly from shared `obs:00..0f` shards.
- **Allow unqualified multi-host shared filesystems:** Silent NFS/FUSE lock or rename anomalies
  corrupt concurrent claims; explicit two-endpoint Class A qualification fails closed before
  multi-writer corruption can occur.

## Consequences

- **Operator cutover cost (L3):** Upgrading from pre-Format-7 installations requires draining
  workloads, stopping all legacy agents/clients, archiving legacy roots, and initializing fresh
  Format-7 roots (and qualifying multi-host mounts). See the
  [Format-7 cutover runbook](../../spec/qexp/qexp_upgrade_guide.md#format-7-clean-break-cutover-owner-approved-l3).
- **Stronger mechanical invariants:** Layer DAG, L4 isolation, and lock-rank totality are checked
  mechanically on every unit test run; zero `qexp` temporary compatibility shims remain in
  [compatibility-registry.toml](../../spec/compatibility-registry.toml).
- **Future protocol changes:** Once Format-7 is released, subsequent persisted-format or runtime
  changes resume the standard L1 default compatibility ceiling under
  [compatibility governance](../../development/compatibility-governance.md).

## References

- [qexp Architecture](../../development/qexp-architecture.md)
- [qexp Product Spec](../../spec/qexp/qexp_product_spec.md)
- [qexp Runtime Spec](../../spec/qexp/qexp_runtime_spec.md)
- [qexp Upgrade Guide](../../spec/qexp/qexp_upgrade_guide.md#format-7-clean-break-cutover-owner-approved-l3)
