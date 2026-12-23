---
doc_type: spec
status: active
updated_at: 2026-12-23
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
- Partial non-strict invocations exit `0` with `complete=false`, `outcome="partial"`, and
  `rerun_required=true`; `--strict` exits `1` on incomplete runs; `outcome="blocked"` exits `1`
  in either mode.
- JSON output reports `scope` (`kind`, `work_generation`), `budget` (items, operations, bytes,
  elapsed time, exhaustion evidence), current `phase` and durable cursor, `findings`, and
  `next_due_at`.

## WorkBudget admission

All maintenance stepping, obligation selection, Group-control scanning, and full-audit phases share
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

## Runtime ownership boundaries

Format-7 splits maintenance cleanly across L1 `project/` and L2 `projections/runner/`:

| Component | Owner | Responsibility |
| --- | --- | --- |
| Durable outbox & obligation items | `project/obligations.py` (`ObligationStore`, `SharedLockRank.OBLIGATIONS = 70`) | Paged active outbox (`obligations/outbox/`), immutable obligation items (`obligations/items/<op_id>/`), retired proofs (`obligations/retired/`), `OutboxTailProof`, and 4-phase step commit |
| Obligation execution engine | `projections/runner/engine.py`, `projections/runner/handlers_workloads.py`, `projections/runner/handlers_lifecycle.py` | Bounded 4-phase obligation stepping, `ScopeFence` projection catch-up/rebuild, `compact_cells` CAS compaction, and CoW garbage collection |
| Full-Project audit & repair | `projections/runner/audit.py` (`FullAuditCoordinator`, `ProjectAuditEngine`) | 11-phase resumable audit (`format_identity`, `registrations`, `submissions`, `groups`, `tasks`, `dependencies`, `gathers`, `obligations`, `rank_authority`, `projections`, `final_verification`) with bounded `<= 64 KiB` durable cursors |
| Local cleanup bridge | `projections/runner/contracts.py` (`LocalCleanupPort`, `LocalCleanupIntent`, `LocalCleanupAckEvidence`) | Strict ack-before-retire boundary between shared `task_cleanup` obligations and machine-local evidence/reservation removal |
| Host-local eligibility store | `projections/runner/local_eligibility.py` (`LocalLockRank.MAINTENANCE_LOCAL_ELIGIBILITY = 80`) | Per-host deferral of `peer_local` and `local_blocker` obligations without polluting shared retry state |

Domain step handlers accept only their explicit `RunnerContext`, `WorkBudget`, and durable cursor;
they never import CLI/app orchestration or mutate authority without re-verifying locks and fences.

## Obligation lifecycle and 4-phase stepping

Active obligation states are `PREPARED`, `PENDING`, and `WAITING` (up to `MAX_ACTIVE_OBLIGATIONS = 4096`,
paged in 64-item outbox pages); terminal states are `COMPLETED`, `INTERVENTION`, and `SUPERSEDED`.

Every obligation step executes through four explicit phases:

1. **Select (under `SCHEMA(10, SH) -> OBLIGATIONS(70, EX)`):** Select one due active slot from
   `ObligationOutboxSnapshot`, advance rotation, capture the item's `progress_revision`, and
   release `OBLIGATIONS(70)` before domain execution.
2. **Execute (domain locks only):** Run the kind-specific bounded handler (`group_cancel`,
   `worker_remove`, `task_cleanup`, `submission_reconcile`, `projection_rebuild`, `full_audit`,
   `gc_sweep`, etc.) under `WorkBudget`, producing an `ObligationBusinessStepResult` carrying
   `progress_scope` (`"shared"` / `"local"`), optional `wait_scope` (`PEER_LOCAL`, `LOCAL_BLOCKER`,
   `SHARED`), and durable cursor updates.
3. **Commit step (under `SCHEMA(10, SH) -> OBLIGATIONS(70, EX)`):** Re-verify the obligation's
   `progress_revision` so a late worker cannot rewind or overwrite a peer's newer checkpoint;
   persist cursor, retry/due-time updates, or terminal retirement (`obligations/retired/` before
   removing the active outbox slot).
4. **Local eligibility settlement (local lock `80`, non-nested with shared locks):** Record or clear
   host-local `peer_local` / `local_blocker` deferrals so this host does not spin on peer-owned
   waits while other hosts remain unaffected.

### `task_cleanup` ack-before-retire invariant

- Shared `task_cleanup` (`project/cleanup.py`) waits until every required machine acknowledges
  removal of matching local responsibilities, process/exit evidence, progress mailboxes, and
  GPU/CPU reservations (or until an offline peer is explicitly waived after verified `retired` /
  `superseded` registration status).
- `LocalCleanupPort` deletes local evidence only after verifying terminal Task/Attempt identity
  and writer quiescence, returning durable `LocalCleanupAckEvidence` before the shared cleanup
  obligation can delete shared Task/Attempt records and write the permanent tombstone at
  `tombstones/<task_id>.json`.

## Retry and service rules

Routine agent maintenance runs independently of free GPU/CPU capacity and rotates fairly across
enabled Projects and due obligations within each Project:

- **FIFO rotation and `OutboxTailProof`:** Each selected slot rotates to the tail before execution
  so new arrivals and retries cannot starve already-due peers. A sleeping/idle verdict requires a
  verified `OutboxTailProof` confirming that every active slot is delayed beyond `now_utc` (or the
  outbox is empty); a budget-exhausted or contended scan never authorizes sleeping as idle.
- **Outcome scopes and retry backoff:**
  - `progress_scope="shared"`: advances `progress_revision`, resets `retry_count = 0`, clears
    `failure`, and sets `due_at = now_utc`.
  - `progress_scope="local"`: leaves shared retry/failure state clean and yields `more=True` for
    the calling host's next local slice.
  - `wait_scope=WaitScope.PEER_LOCAL`: leaves shared backoff untouched and defers locally (`15 s`)
    in `local_eligibility.py`.
  - `wait_scope=WaitScope.LOCAL_BLOCKER`: defers locally (`5 s`) without shared backoff or
    retiring the shared obligation into `INTERVENTION`.
  - `wait_scope=WaitScope.SHARED` (transient lock contention or shared storage error): applies
    capped exponential backoff `min(60 s, 1 s * 2^k)` with deterministic jitter in `[0.8 * base, base]`,
    persisted once per `progress_revision` so restarts do not redraw due times.
  - Unrecoverable corruption, schema/identity mismatch, or explicit operator intervention markers
    transition to `INTERVENTION` with sanitized diagnostic evidence rather than retrying forever.
- **Maintenance-only `ScopeFence` compaction and CoW GC:** Normal `ScopeFenceStore._publish` writes
  never run `VersionedCasCell.compact()`. Cell version compaction (`compact_cells` GC and
  `qexp admin repair` calling `compact_authority_cell`) and unreachable CoW page sweeps
  (`_collect_live_cow_paths` traversing Views `0..5`) run exclusively on maintenance turns, keeping
  retained fence versions within the operational envelope (`<= 128` versions/fence).
- **Full-audit 11-phase coverage:** `FullAuditCoordinator` walks `format_identity` →
  `registrations` → `submissions` → `groups` → `tasks` → `dependencies` → `gathers` →
  `obligations` → `rank_authority` → `projections` → `final_verification`. Any dirty or corrupt
  projection shard (including Format-7 Observation View `5` `deletion_floors` carryover while
  pending intents remain) is rebuilt monotonically from authoritative truth and verified read-only
  before completion.
