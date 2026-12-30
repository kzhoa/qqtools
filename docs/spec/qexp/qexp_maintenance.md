---
doc_type: spec
status: active
updated_at: 2026-12-26
archived_at:
---

# qexp Resumable Maintenance and Obligations

`qexp` separates routine obligation stepping, targeted projection rebuild, and bounded full-Project
audit. Routine maintenance consumes durable active obligations from the shared outbox
(`obligations/outbox/`) and affected `ScopeFence` regions without scanning retained Task history.
Explicit `qexp --project PATH admin repair` drives the 11-phase `FullAuditCoordinator` with
durable cursors under `kernel.WorkBudget`.

## `admin repair` contract

`qexp --project PATH admin repair` is the explicit whole-Project audit and repair operation:

- `--max-work-items` (`1..64`) bounds semantic items across the entire invocation rather than
  granting that allowance to each phase. Every examined source record, phase transition, projection
  rebuild step, or completion proof consumes budget.
- Exit matrix: `outcome="completed"` with `healthy=true` exits `0` (even with `--strict` and
  warnings); `outcome="partial"` exits `0` (`1` under `--strict`); `outcome="blocked"` (or
  non-zero `blocked_count`, or `complete=true` with `healthy=false`) exits `1` in either mode.
- JSON output reports `complete`, `incomplete`, `healthy`, `outcome`, `rerun_required`,
  `scope` (`kind`, `project_id`, `work_generation`), active `phase`, `phases_completed`,
  `next_cursor`, `budget` (items, operations, bytes, elapsed time, exhaustion evidence),
  authoritative `blocked_count`, bounded `findings`, `findings_omitted`, `next_due_at`,
  and `coverage`.

## WorkBudget admission

All maintenance stepping, obligation selection, Group-control scanning, `repair_project()`,
and full-audit phases (`FullAuditCoordinator`, obligation runner 4 phases, and resumable CoW
candidate dir-node checkpoint recovery handling both small-to-large and large-to-small
`checkpoint_refs` with strict prefix/bounds verification) share
[kernel/budget.py](../../../src/qqtools/plugins/qexp/kernel/budget.py) (`WorkBudget`), enforcing
operation, byte, item, and cooperative soft-deadline limits across one invocation:

- A delegated step receives the caller's existing `WorkBudget` instance; it never resets the
  deadline or expands the parent's operation/byte ceiling (see
  [ADR-QEXP-0012](../../adr/qexp/0012-shared-work-admission-and-local-progress.md)).
- `WorkBudget` is cooperative at I/O admission boundaries (`elapsed_ms()`, `remaining_ms()`,
  `deadline_exceeded()`), not a hard syscall preemption timeout; indefinitely blocked shared
  filesystem calls are isolated by the `QXP2` worker pool (`isolation/`).
- An invocation that hits a budget boundary or lock contention returns pending/partial work
  (`more=True`), never proving an empty or clean scope.

## Registration retention

A worker renewal holds SCHEMA shared and MACHINE exclusive. Its durable read
selects the 64 oldest regular versions when at least 128 remain. After a direct
CAS win and durable typed readback in the same incarnation, use the remaining
worker budget to remove those obsolete versions by inode, reserving parent sync
first. Preserve the predecessor and head. The same mutation fence governs each
removal. A cleanup I/O failure leaves the renewal committed. The next renewal
recomputes eligibility from disk.

A full batch removes 63 net files per renewal. Under steady full batches, counts
after cleanup cycle from 65 to 128. Partial batches can leave more.
If publication consumes the deadline, that renewal adds one version and skips
cleanup. Backlog shrinks only when subsequent sweeps outpace new versions. Validation,
unbudgeted renewal, conflicts and advanced heads do no cleanup. Stopped machines
accumulate no new renewals and retain their backlog until renewal resumes.
ScopeFence compaction remains a maintenance operation.

## Runtime ownership boundaries

Format-7 splits maintenance cleanly across L1 `project/` and L2 `projections/runner/`:

| Component | Owner | Responsibility |
| --- | --- | --- |
| Durable outbox & obligation items | `project/obligations.py` (`ObligationStore`, `SharedObligationLockRank.OBLIGATIONS = 70`) | Paged active outbox (`obligations/outbox/`), revisioned obligation records (`obligations/items/<op_id>/`, advancing via fenced atomic updates; only designated payload fields and immutable historical versions are immutable), retired proofs (`obligations/retired/`), `OutboxTailProof`, and 4-phase step commit |
| Obligation execution engine | `projections/runner/engine.py`, `projections/runner/handlers_workloads.py`, `projections/runner/handlers_lifecycle.py` | Bounded 4-phase obligation stepping, `ScopeFence` projection catch-up/rebuild, `compact_cells` CAS compaction, and CoW garbage collection |
| Full-Project audit & repair | `projections/runner/audit.py` (`FullAuditCoordinator`, `ProjectAuditEngine`) | 11-phase resumable audit (`format_identity`, `registrations`, `submissions`, `groups`, `tasks`, `dependencies`, `gathers`, `obligations`, `rank_authority`, `projections`, `final_verification`) with bounded `<= 64 KiB` durable cursors |
| Local cleanup bridge | `projections/runner/contracts.py` (`LocalCleanupPort`, `LocalCleanupIntent`, `LocalCleanupAckEvidence`) | Strict ack-before-retire boundary between shared `task_cleanup` obligations and machine-local evidence/reservation removal |
| Host-local eligibility store | `projections/runner/local_eligibility.py` (`LocalMaintenanceEligibilityLockRank.MAINTENANCE_LOCAL_ELIGIBILITY = 80`) | Per-host deferral of `peer_local` and `local_blocker` obligations without polluting shared retry state |

Domain step handlers accept only their explicit `RunnerContext`, `WorkBudget`, and durable cursor;
they never import CLI/app orchestration or mutate authority without re-verifying locks and fences.

## Obligation lifecycle and 4-phase stepping

Active obligation states are `PREPARED`, `PENDING`, and `WAITING` (up to `MAX_ACTIVE_OBLIGATIONS = 4096`,
paged in 64-item outbox pages); terminal states are `COMPLETED`, `INTERVENTION`, and `SUPERSEDED`.

Every obligation step executes through four explicit phases:

1. **Select (under `SCHEMA(10, SH) -> OBLIGATIONS(70, SH)`):** Perform read-only selection of one
   due active slot from `ObligationOutboxSnapshot` using host-local eligibility/rotation ordering,
   capture the item's `progress_rev`, and release `OBLIGATIONS(70)` before domain execution without
   rewriting shared outbox slots on selection.
2. **Execute (domain locks only):** Run the kind-specific bounded handler (`group_cancel`,
   `worker_remove`, `task_cleanup`, `submission_finalize`, `projection_repair`, `gather_recovery`,
   `closed_gc`; explicit whole-project verification runs separately via `FullAuditCoordinator`)
   under `WorkBudget`, producing an `ObligationBusinessStepResult` carrying typed `ProgressScope`,
   `WaitScope`, and durable cursor updates.
3. **Commit step (under `SCHEMA(10, SH) -> OBLIGATIONS(70, EX)`):** Re-verify the obligation's
   `progress_rev` via CAS so a late worker cannot rewind or overwrite a peer's newer checkpoint;
   persist cursor, retry/due-time updates, or terminal retirement (`obligations/retired/` before
   removing the active outbox slot).
4. **Local eligibility settlement (local lock `80`, non-nested with shared locks):** Record or clear
   host-local `peer_local` / `local_blocker` deferrals and host-local rotation cursors so this host
   does not spin on peer-owned waits while other hosts remain unaffected.

### `task_cleanup` ack-before-retire and tombstone-first invariant

- Shared `task_cleanup` (`project/cleanup.py`) waits until every participating required machine
  (explicit placement and historical claim/attempt machines; non-participating CLI initiators are
  excluded) acknowledges removal of matching local responsibilities, process/exit evidence,
  progress mailboxes, and GPU/CPU reservations. Peers with durable `retired` or `superseded` shared
  registrations receive automatic proven waivers without manual intervention; unregistered machines
  and lease-expired offline peers require explicit guarded operator waivers
  (`--waive-unregistered-machine` or `--waive-offline-machine`).
- `LocalCleanupPort` deletes local evidence only after verifying terminal Task/Attempt identity
  and writer quiescence, returning durable `LocalCleanupAckEvidence`. Shared finalization writes
  and verifies the permanent tombstone at `tombstones/<task_id>.json` **before** deleting shared
  Task/Attempt records so interrupted deletion remains deterministically recoverable.
- Publish preparation to Observation and Ready immediately, including while waiting for ACKs.
  If that publication was lost, a permanent delete covers pending `prepare_task_cleanup` intents
  for the same Task through its final revision. An ordinary Ready removal cannot do so.
- Only `cleanup_receipt` and `verified_no_local_residue` are real ACK proofs. All verified
  Attempt IDs must parse, belong to this Task and cover the frozen machine requirements.
  Reserve future ACK space on new plans and operator waiver additions. For ordinary ACKs and
  automatic waivers check the accumulated evidence against the 8 KiB tombstone limit.
- After the matching tombstone, the same obligation removes outgoing edges and shared files
  (Task directory last), publishes the cleanup event and finishes its own pending projections.
  If graph publication was interrupted, check the graph catalog and fixed dependency shards,
  including overflow intents. Rebuild stale shards from truth, clearing only this transaction.
  Other pending transactions keep coverage incomplete.
- The cursor carries optional traversal hints only. Verify the original cursor digest for CAS,
  then write only active hints on progress. Late ACKs without a Task or Attempt hint use the
  retired operation and generation to locate the Task. Settlement requires matching tombstone
  evidence. Lookup and outbox confirmation share one budget.

## Retry and service rules

Routine agent maintenance runs independently of free GPU/CPU capacity and rotates fairly across
enabled Projects and due obligations within each Project:

- **Host-local rotation and `OutboxTailProof`:** Each host maintains local fairness rotation across
  due active slots without extra shared-filesystem writes on selection. A sleeping/idle verdict
  requires a verified `OutboxTailProof` distinguishing `more`, `idle_blocking`, and
  `confirmed_global_empty`; a budget-exhausted or contended scan never authorizes sleeping as idle.
- **Outcome scopes and retry backoff:**
  - `ProgressScope.SHARED` / `OBLIGATION_COMPLETE`: advances `progress_rev`, resets
    `retry_count = 0` on `ObligationRecord` (which persists `progress_rev`, `due_at`,
    `retry_count`, `wait_scope`, `state`, `phase`, `cursor`, `cursor_digest`, and
    `retirement_proof`), and clears delay only when no `wait_scope` requests a further
    delay (`PEER_LOCAL`, `LOCAL_BLOCKER`, `RETRY_BACKOFF`, `SHARED`, or configured skip waits
    other than `BUDGET_EXHAUSTED` with shared progress).
  - `progress_scope="local"`: leaves shared retry/failure state clean and yields `more=True` for
    the calling host's next local slice.
  - `wait_scope=WaitScope.PEER_LOCAL`: leaves shared backoff untouched and defers locally (`15 s`)
    in `LocalEligibilityStore` (`local_eligibility.py`).
  - `wait_scope=WaitScope.LOCAL_BLOCKER`: defers locally (`5 s`) in `LocalEligibilityStore`
    without shared backoff or retiring the shared obligation into `INTERVENTION`.
  - `wait_scope=WaitScope.LOCK_CONTENDED`: uses a fixed `1 s` delay without incrementing
    `retry_count`.
  - `wait_scope=WaitScope.RETRY_BACKOFF` / `WaitScope.SHARED` (shared retry for transient shared
    storage error): increments `retry_count` (when no forward shared progress occurred) and applies
    unified revision-derived exponential backoff `min(60 s, 2^k)` with deterministic SHA-256 jitter
    in `[0.8 * base, base]` keyed on `(obligation_id, progress_rev)` so restarts do not redraw due
    times.
  - Unrecoverable corruption, schema/identity mismatch, or explicit operator intervention markers
    transition to `INTERVENTION` with sanitized diagnostic evidence rather than retrying forever.
- **Maintenance-only `ScopeFence` compaction and CoW GC:** Normal `ScopeFenceStore._publish` writes
  never run `VersionedCasCell.compact()`. Compaction uses a depth trigger threshold
  (`CAS_NO_REUSE_DEPTH_THRESHOLD = 128`, not a hard retention cap): once `head_rev > 128`,
  `VersionedCasCell.compact()` sweeps eligible versions `<= head_rev - 2` with bounded batched
  deletions (`max_unlink = 64` per batch). Version count may temporarily exceed `128` between
  maintenance turns before converging over subsequent turns. Compaction runs across three
  maintenance paths:
  1. **Automatic background scope compaction:** `ADVANCE_OBLIGATION_STEP` workers run bounded,
     nonblocking (`blocking=False`) scope probes and at most one compaction batch per scope per
     rotation pass (preventing hot-scope starvation) once the outbox tail is settled, persisting a
     lock-separated local cursor under `<runtime_root>/maintenance-cursors/scope-compaction-<project_id>.json`.
     In always-running (`daemon`) mode, `AgentReactor` schedules fair maintenance turns across both
     resident and dormant enabled bindings using a two-tier cadence (`10 s` backlog continuation
     after shared progress, relaxing to `300 s` idle cadence); in `on_demand` mode, compaction runs
     boundedly during pre-quiescence obligation settlement without recurring during idle-proof exit.
  2. **Resumable full-scope `FullAuditCoordinator` compaction (`qexp admin repair`):** Compacts all
     writable scope kinds (`ready:catalog`, `dep:graph`, deduplicated `ready:<owner>`,
     `ready:gather.<machine>`, `obs:00..0f`, and `dep:00..0f`) within the caller's `WorkBudget`
     without adding serialized keys to `full_audit_cursor.json`.
  3. **`closed_gc` lifecycle handler:** Implements `compact_cells` and unreachable CoW page
     traversal (`_collect_live_cow_paths_resumable` traversing Views `0..5`) in
     `projections/runner/handlers_lifecycle.py`.
- **Full-audit 11-phase coverage:** `FullAuditCoordinator` walks `format_identity` →
  `registrations` → `submissions` → `groups` → `tasks` → `dependencies` → `gathers` →
  `obligations` → `rank_authority` → `projections` → `final_verification`. Any dirty or corrupt
  projection shard (including Format-7 Observation View `5` `deletion_floors` carryover while
  pending intents remain) is rebuilt monotonically from authoritative truth and verified read-only
  before completion.
