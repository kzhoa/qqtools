# qexp resumable maintenance

qexp separates routine recovery, explicitly targeted repair, and full-history
audit. Routine service consumes durable active obligations and affected
projection regions. It does not enumerate retained Task or operation history.
A targeted repair certifies only its declared object or partition. A full audit
may read all retained authoritative truth, but its capture and audit cursors are
durable and every invocation is bounded.

## `admin repair` compatibility contract

`qexp --project PATH admin repair` remains the explicit whole-Project repair
operation. The resumable implementation does not silently narrow an existing
successful repair to active records. A new invocation either creates a durable
full-audit request or attaches to the current unfinished request. Completion
certifies every phase in that request's captured scope; writes after its capture
watermark are successor work.

`--max-work-items` retains its integer range of 1 through 64. It limits semantic
items across the complete invocation, rather than granting that allowance to
each nested phase. A source record costs one item before it is examined,
including skipped, invalid, terminal, and replayed records. A durable capture,
empty-phase transition, descriptor initialization, or completion proof also
costs one item when it advances persisted work.

A partial non-strict invocation retains exit status 0 for compatibility and
sets `complete=false`, `outcome=partial`, and `rerun_required=true`. With
`--strict`, the same incomplete result exits 1. A genuine blocked repair exits
1 in either mode. Human output never describes a partial slice as a completed
repair.

JSON results retain the established repair fields and add:

- `scope.kind`, `scope.capture_id`, and `scope.work_generation`;
- semantic-item, filesystem-operation, elapsed-time, remaining-budget, and
  exhaustion evidence under `budget`;
- the current `phase` and phase-specific `cursor`;
- a bounded `deferred_phases` page and its total count;
- `next_due_at`; and
- `remaining_work`, which is `null` when no captured inventory supports an
  estimate.

Remaining budget is not an estimate of remaining work.

## Invocation ledger

One ledger starts before descriptor resolution and covers setup, capture,
operation reconciliation, projection validation and rebuild, and final status.
The default limits are the requested semantic-item count, 256 initiated
filesystem operations, and a 50 ms cooperative admission deadline. Context
resolution, bounded descriptor loading, lock handling, one admitted checkpoint
commit, and bounded rendering cost no semantic items, but still consume the
operation and elapsed-time budgets.

Before descriptor or execution-context resolution, the caller admits the first
semantic step by reserving its worst-case operations together with setup and
status costs. In `maintenance_service._advance_maintenance_body()`, the ledger
and initial `FULL_AUDIT_OPERATION_RESERVATION` admission are acquired before
group working-set, gather recovery, stale-cursor sweep, and eligibility
snapshot setup. If local admission is unavailable, the worker returns a
host-local 5 s `waiting` response (`idle_blocking=True`, `more=False`) without
writing shared retry state. Outbox service transfers that same reservation to
full audit; subdivision transfers existing allowance without resetting the
deadline or increasing the operation limit. Each later semantic step
independently reserves the maximum operations required for its safe checkpoint.
Unused reservations are released. After the deadline, no new semantic step is
admitted; the already admitted first step may finish its work and reserved
commit and report an overrun. This is not a hard syscall timeout. Indefinitely
blocked I/O requires separate execution isolation.

An N=1 invocation can advance every phase over repeated calls. It may initialize
one descriptor, examine one source record and checkpoint its cursor, advance one
empty phase, or commit one completion proof. No phase runs an unmetered
transition loop, and ready-index reconstruction no longer loops to completion
inside one repair invocation.

## Runtime ownership boundaries

`runtime.maintenance` is the stable internal entry surface for existing callers.
Full-audit orchestration owns capture, phase rotation, successor policy, ordered
audit checkpoint publication, and repair progress. Outbox service orchestration
separately owns due-work selection, prepared producer handoff, and per-kind
descriptor outcomes. A full audit selected from the outbox delegates to the same
full-audit implementation used by explicit repair and retains the caller's
invocation ledger.

Bounded domain steps accept only their required continuation and context and
return explicit progress and evidence updates. They do not import full-audit,
outbox-service, repair-command, or CLI orchestration. Cleanup's bounded domain
step likewise belongs to the runtime rather than the cleanup command module.
These dependency rules are enforced by runtime-organization tests.

Audit descriptor validation and checkpoint publication stay
cohesive with full-audit orchestration. One checkpoint operation preserves the
existing descriptor-write, current-pointer publication, and outbox synchronization
order; these separate durable writes are not claimed to be atomic.

## Descriptor identity and persistence

The shared descriptor identity is
`(project_id, kind, target_id, work_generation)`. Machine-local work additionally
includes runtime and registration generation. There is no maintenance authority
epoch. The Project activation epoch and sequence identify wake transport only.

Operation-backed work uses its immutable operation ID as both `target_id` and
`work_generation`. Repeatable projection repair and audit requests allocate one
maintenance-only request token with the existing identifier allocator. Tokens
have no ordering meaning. A current-target pointer and durable retirement or
supersession evidence fence older work.

Descriptors live under `operations/maintenance-v1/` and contain their identity,
source capture or revision, applicable projection/build generation, phase,
cursor, monotonic progress revision, last meaningful progress, due time, retry
count, sanitized failure evidence, and lifecycle state. Descriptor records are
bounded to 64 KiB. Missing or untrusted identity is unknown work requiring
scoped reconstruction; it never means complete.

The JSON identity index, active or retired descriptor, immutable queue-slot
record, and `queue.json` active-slot table are authoritative recovery evidence.
`queue.json` is protected by the maintenance outbox lock, tracks `next_position`,
`revision`, `selection_revision`, active slot mappings, due order,
negative scan position, remaining entries and earliest delayed due time, and may be reconstructed
from immutable JSON queue slots and active descriptors if absent. Every enqueue,
state/due-time update, and retirement advances `selection_revision`, allowing
process-local `select_due_work` polling to skip redundant reads when idle or
delayed. Legacy `queue-index.sqlite3` files are retired under the outbox lock
during L2 upgrade.

Selection releases the outbox lock before execution. A consumer settling a
step through the service must match the selected descriptor progress revision
under the lock. A late result cannot rewind a peer checkpoint, postpone it,
or retire the newer revision. Full audit owns its own checkpoint synchronization.

Descriptor preparation writes immutable JSON slot evidence first, commits the
active-slot allocation in `queue.json`, writes the active descriptor, and
publishes its identity index before the authoritative mutation. A retry after
any interrupted preparation reattaches to that exact identity and queue
position; it does not allocate a duplicate slot.
A prepared descriptor is not executable until the matching truth mutation is
provable. After truth commits, activation publishes a recoverable Project wake
transaction before advancing the descriptor revision. Its bounded reason is
`mw:<descriptor-identity-sha256>:<progress-revision>`. A crash before explicit
activation is recovered from kind-specific truth evidence; a descriptor with
no such proof remains prepared and retries rather than applying an uncommitted
intent.

When the authoritative mutation itself publishes the business wake, its activation
transaction first persists the pending wake and then marks the prepared descriptor
with `cursor.activation_mode=business` before changing authoritative truth. The
producer and prepared-descriptor recovery then advance the descriptor silently:
they must not publish a second `mw:*` wake that overwrites the business reason.
Crashing before the activation transaction leaves no marker and recovery publishes
the ordinary `mw:*` wake. Crashing after the marker therefore keeps
both the committed wake and enough durable provenance to recover the descriptor.
Later meaningful maintenance progress may publish its ordinary descriptor wake.

Agent and CLI advancement use the existing authority locks plus current-work
and projection/build fences. Effects and replay evidence commit before cursor
advancement. If an indexed active descriptor loses its latest JSON progress,
the immutable initial queue slot supports fail-closed intervention; recovery
never resets it to the initial cursor. Terminal retirement writes the retired
descriptor first, flips the identity index second, then removes active queue
evidence. Recovery adopts a terminal descriptor left before the index flip.

Completed or superseded evidence remains until every relevant activation
consumer permits compaction, or an authoritative checkpoint retains outstanding
descriptors and retirement fences. A stale notification cannot reopen a retired
generation.

## Retry and service rules

Routine resident service gives maintenance a turn independently of free CPU or
GPU capacity. It rotates due Projects, then due descriptors within each Project;
new arrivals and retries join the tail and cannot overtake already due work. One
turn advances at most one descriptor with the same ledger primitive used by the
CLI. Routine service reserves a bounded descriptor-step cost, including audit
setup and status costs, before queue selection. Selection, prepared-truth
verification, and the selected domain step form one admitted unit: slow queue I/O may overrun the soft deadline
but cannot repeatedly prevent the selected obligation from making progress. The
256-operation hard limit still includes setup and the reserved step. Empty or
uncommitted selections release the reservation. Full-audit selections transfer
it to the audit, which keeps per-step admission checks for subsequent steps on
the same ledger. An invocation that could not examine the audit because of a
budget boundary or lock contention is pending work, not evidence of idleness.
Only a successfully checked absent audit scope can return idle. Full audit owns
its outbox checkpoint updates; a yielded invocation does not create a second
synthetic progress revision. A complete pass over active descriptors with none
due returns the persisted earliest `next_due_at` instead of keeping the Project
hot.

**L1 machine rolling.** The optional `ready_order` array records active positions
in service order. The queue lock protects selection and rotation. A selection
moves to the tail before returning and invalidates any negative scan. It cannot
commit the business effect. A deferred retry rejoins behind already eligible
peers. With stable membership evidence and continued successful turns, an item
with k eligible entries ahead is visited after at most k such entries. New
arrivals cannot extend that prefix. Unknown metadata requires inspection.
Changes to a descriptor's state or due time invalidate its old summary durably
before replacement. Retirement, activation and replay retain their own fences.

A future-only pass checks descriptors in position order. Its optional
`pass_revision` binds the consecutive `verified_prefix` to the current selection
revision. A hit, repair, changed membership, missing proof or elapsed deadline
invalidates the pass. The current slot summary can veto waiting. A selected
descriptor's own delay covers a Project only when its just-checked identity,
state and due time match the sole active slot. Otherwise the worker requires
another turn before publishing a Project timer. An absent audit scope retires
only the corresponding unchanged obligation and requires confirmation too.

These fields are expendable. Older writers can discard both. New readers
reconstruct order and restart verification when hints are lost. Finite revisit
bounds apply after the last such reset. Mixed installations retain the old
binary's scheduling limitations until restarted. Queue files remain bounded to
512 KiB. New registration checks the previous indented representation without
hints before writing an immutable slot. Compact JSON can accommodate extra
metadata within the same limit. Legacy cycle counters stay neutral. Downgrade
readers ignore the optional fields. An older writer still needs enough room for
its own indented encoding when timestamps or revision numbers grow. At the
limit, drain entries with an upgraded writer before downgrading.
No descriptor or execution format changes are required.

Indexed Group control writers hold the Group writer fence while admitting and
settling a step. Operation metadata carries an optional `group_effect_revision`.
A domain transition records its revision and timestamp (`group_effect_at`) in
the same atomic replacement as its
cursor or receipt. A strengthened intent also saves that revision as
`group_service_revision` so recovery can request immediate service. Maintenance stores the last accounted
revision in the descriptor cursor. A later step can register outstanding progress
even when it only finds a dependency. Registration preserves the committed
effect timestamp across delayed recovery. Missing revisions mean zero for both new
and existing operations. These are permanent optional metadata fields.

The descriptor's progress revision identifies a particular retry schedule.
A step samples its deadline before examining dependencies and settles against
that exact revision. Only an unchanged, admitted due retry advances an existing
wait. Early checks retain the sampled deadline. Rotation persists independently
of progress. A certified member, journal entry or pending policy pass gets
another scheduling turn even when another Task already blocks completion.

Transient failure k uses a capped exponential base
`min(60 seconds, 1 second * 2^k)` and persists one jittered due time in
`[0.8 * base, base]`. Restart does not redraw an already persisted retry.
Meaningful committed progress resets k and clears the current failure. Group
control steps waiting for unchanged membership coverage or acknowledgment
report a dependency wait; timestamp updates and lane rotation alone do not count
as progress. An omitted failure update preserves existing evidence, while an
explicit null clears it. Successful completion or supersession clears retry and
failure state; intervention retains its diagnostic evidence. Malformed
authority, incompatible schema, ambiguous ownership, and unrecoverable storage
evidence enter
intervention instead of retrying forever.

An ordinary rerun attaches to the same intervention descriptor and remains
blocked. After inspecting the intervention evidence, the operator may run
`qexp --project PATH admin repair --retry-intervention` to leave that descriptor
as terminal evidence and create a fresh full-audit generation with a new source
capture. The flag does not reinterpret the legacy cursor or discard Task and
Attempt truth.

The full phase set covers Submission, cleanup, availability, Group cancellation,
deadline indexes, ready audit/build, group-ready members, Task
observation, Submission control, and final verification. Phase rotation and
per-phase cursors persist across CLI calls and agent restarts.

## Multi-machine cleanup execution ownership and local eligibility (L1)

Cleanup separates shared coordination truth (`operations/cleanup/active/<task_id>.json`)
from machine-local continuation, eligibility, and diagnostic snapshots. No
`maintenance-v1` descriptor schema bump or `ProjectIO` wire-protocol change is
required.

### Unified execution-outcome scopes

Domain steps across ordinary outbox service and `full_audit` report explicit
progress and wait scopes:

- `full_audit` schema v3 (`v1.4.12`): `DESCRIPTOR_SCHEMA_VERSION = 3` (8 phases;
  `"orphan_recovery"` is retired). Completed schema-v2 descriptors (frozen
  9-phase v2 layout) are recognized as valid read-only historical ancestors for
  atomic v2→v3 supersession; non-terminal v2 descriptors fail closed with
  guidance to settle the audit under `v1.4.11` before upgrading to `v1.4.12`.
  Pointer repair writes the target descriptor's own `schema_version`
  rather than stamping the global version.

- `progress_scope="shared"` updates the shared descriptor (`state="running"`,
  `due_at=now`, `retry_count=0`, `failure=None`, `meaningful_progress=True`).
- `progress_scope="local"` skips shared `update_work()` when the descriptor is
  already `running` with `retry_count==0` and `failure is None`, returning
  `more=True` so the calling host immediately takes its next local slice. In
  `full_audit`, `progress_scope="local"` slices also skip `_persist_progress()`
  when shared phase and cursor are unchanged.
- `wait_scope="peer_local"` leaves the shared descriptor and `full_audit`
  checkpoint untouched (zero shared backoff and zero vacuous
  `_persist_progress()`, including an initial default-normalized
  `cleanup_child` wait). In `full_audit`, cleanup breaks cleanly out of the
  audit loop and returns `wait_scope` plus `pending_operation_id`,
  `pending_task_id`, and `observed_cleanup_revision` (CLI `admin repair`
  reports `complete=false`, `outcome="partial"`, `rerun_required=true`).
- `wait_scope="local_blocker"` (`writer_capture_pending`,
  `local_writer_unresolved:*`, `local_cleanup_pending:*`,
  `unmatched_local_cleanup_pending`, `local_directory_churn_retry`,
  `cleanup_operation_unavailable`, or `CaptureBusy`) never applies shared
  backoff and never retires the descriptor into `intervention`.
- `wait_scope="shared"` (`schema_lock_busy`, `dependency_lock_busy`,
  `progress_lock_busy`, transient NAS `OSError`) uses standard shared
  `next_descriptor_retry()`.

### Host-local eligibility store and `local_order` FIFO fairness

Each host persists local scheduling state under
`<runtime_root>/maintenance-cursors/outbox-eligibility-<project_key>.json`
(`format: "outbox-eligibility-v1"`), fenced on
`{machine_name, runtime_id, registration_generation}`:

- Fixed revisit intervals replace exponential local backoff: `15s` for
  `peer_local` and `5s` for `local_blocker` (or `CaptureBusy` in-memory wait).
- `local_order` stores per-host `[queue_position, saved_due_at]` pairs using
  `_refresh_ready_order` semantics scoped to the host: when `eligible_ready` is
  non-empty, an entry stays in the kept prefix only while it remains in
  `eligible_ready` and its `queue.json` `due_at` matches `saved_due_at` (so an
  expired local deferral rejoins the tail rather than retaining stale front
  priority). Newly eligible retries and arrivals append to the tail in
  `ready_order` sequence. When `eligible_ready` is empty (a pure filtered
  sleep turn), existing active entries with unchanged `due_at` are preserved.
  `select_due_work()` returns the unrotated `effective_order` plus the chosen
  position/deadline so `maintenance_service` settles rotation once under the
  eligibility lock.
- `_effective_slot_due()` is shared by `select_due_work()` and
  `project_wait_summary()`. When at least one active known-metadata slot is
  locally deferred, `_SELECT_CACHE` is bypassed and shared negative-pass state
  is left untouched; when no slots are eligible, selection terminates in one
  turn (`more=False`, zero descriptor reads, zero `queue.json` writes).
- `<runtime_root>/locks/maintenance-local-eligibility.lock` is strictly
  non-nested with shared locks. `_snapshot_eligibility()` performs an O(1)
  single read of the eligibility file without upfront shared cleanup JSON
  reads. The eligibility file is retained (never unlinked) when `entries`
  becomes empty, and `merge_seq` advances on entry mutations, `clear_key` (even
  when the key is already absent), and `local_order` changes so delayed stale
  workers holding an older `snap_seq` cannot restore a cleared blocker.
- When `cur_seq != snap_seq` or `current["local_order"] != snap["local_order"]`,
  stale merges never replace `current["local_order"]` with `local_order_update`:
  they compose `rotate_choice` directly onto `current["local_order"]` and apply
  snapshot-scoped pruning (removing only positions present in
  `snap["local_order"]` and absent from `active_positions`) so concurrent
  rotations and newly admitted entries are preserved.
- `full_audit` post-step eligibility settlement reads the committed outbox
  descriptor (`due_at` and `progress_revision`) after `advance_full_audit()`,
  and clears stored blockers only on terminal states, `meaningful_progress`, or
  an increased `progress_revision`. Local progress slices in `full_audit`
  propagate `meaningful_progress`, `progress_scope="local"`,
  `pending_operation_id`, `pending_task_id`, and `observed_cleanup_revision`.
  At equal `progress_revision`, `clear_key` requires
  `obs_clean is not None and obs_clean >= stored_clean` (unless
  `force_clear=True` for terminal outcomes).
- Registration replacement resets eligibility cleanly when
  `registration_generation` changes. `cli/project_handlers` forwards resolved
  `(runtime_id, registration_generation)` into `doctor.repair_metadata()` via
  optional `local_identity`.

### Entry-to-exit `cleanup_runtime_guard` (`CaptureBusy`) boundary

`cleanup_runtime_guard(cfg.runtime_root)` is acquired before any partition-local
write: Gather recovery cursor persistence, eligibility lock/read/write, local
cleanup cursor I/O, and both diagnostic blocker snapshot writers
(`publish_project_maintenance_blockers()` and its exception fallback
`publish_project_maintenance_blockers_unavailable()`).

- If `runtime_root.parent` does not exist yet, `advance_maintenance_work()`
  returns a 5 s `CaptureBusy` `waiting` response (`idle_blocking=True`,
  `skip_local_partition_writes=True`) immediately without entering the guard or
  writing locally.
- If `runtime_root.parent` exists but `runtime_root` itself is absent,
  shared-only maintenance work (such as `group_cancel`) may still advance with
  zero local reads, writes, or sweeps (including Gather cursor reads, which
  return `{}` immediately when `runtime_root` is absent); pending local cleanup,
  `drain_local_cleanup_handoff()`, and the CLI cleanup reconciler/archived
  recovery check `runtime_root.is_dir()` inside `cleanup_runtime_guard()` and
  return `writer_capture_pending` (`wait_scope="local_blocker"`) with zero
  local writes and no acknowledgement.

`publish_project_maintenance_blockers()` reads active `local_blocker` entries
through the runtime-owned `read_local_eligibility_view()` helper (1 MiB read
limit, bounded lazy validation capped at `max_validations=16`, explicit error
reporting that degrades snapshot coverage to `"partial"` when the eligibility
file is corrupt, unreadable, or truncated). Beyond 16 validations, remaining
unvalidated `cleanup`/`full_audit` `local_blocker` entries are skipped rather
than presented as verified blockers, returning
`error="eligibility_validation_truncated"`. It shares cleanup-blocker validity
checks with eligibility loading, invalidating `full_audit` and `cleanup`
`local_blocker` entries when the underlying `cleanup/<task_id>.json` advances
in revision, is acknowledged, or completes, while keeping `peer_local` entries
valid across turns and preserving terminal `intervention` evidence during
deduplication.

### Fenced local cleanup continuation, downgrade drain, and monotonic snapshots

- Host-local continuation state lives at
  `<runtime_root>/maintenance-cursors/cleanup-local-<operation_id>.json`
  (`format: "qexp-cleanup-local-cursor-v1"`), fenced on
  `{machine_name, runtime_root, runtime_id, registration_generation}` (corrupt
  JSON fails closed as `intervention: cleanup_local_cursor_corrupt`). Registration
  replacement on the same `(machine_name, runtime_root)` preserves
  `active_handoff`, `queued_handoffs`, and `consumed_legacy_handoffs` while
  resetting traversal hints to `stage="attempts", offset=0`.
- Known Attempts clean local progress directly by `attempt_id` (`O(1)` fixed
  paths plus bounded residual mailbox enumeration) and, in maintenance mode,
  persist a durable `all_versions=True` `progress_artifacts` `active_handoff`
  before unlinking contexts so a mid-drain downgrade leaves residual artifacts
  discoverable. Unmatched orphan progress contexts likewise persist
  `active_handoff` before unlinking the context. Both paths unlink in strict
  context-first order: `contexts` -> `coordinator` -> bounded mailbox children
  (`<= 16` unlinks per slice, including crash temporaries) + `rmdir` ->
  `observed` and `progress-diagnostics` (for v1, v2, and v3). Handoff
  deduplication compares covered progress versions (`all_versions` vs
  `(version, extended_progress_version)`).
- Missing-locator dense-page verification (`verify_missing_locator_absent()`)
  is bounded to `max_pages=1` per slice even when `max_local_ops=None`, and runs
  for both unmatched `receipt_child` and known-Attempt cleanup (including
  `is_replay=True` receipt replays, which also require evidence absence and
  `writers_are_quiescent()` before completion) whenever `ledger.find(identity)`
  returns `None` (and always finishes an in-flight `bucket_page_cursor` scan
  even if evidence disappears mid-scan). All cleanup paths (including
  synchronous unmatched CLI cleanup) open the Ledger via
  `Ledger.open_or_create()` under `responsibility-initialize.lock` so
  interrupted initialization markers recover before mutation. In bounded mode
  (`max_pages is not None`), cold 16-bucket initialization runs in its own
  slice (returning `in_progress` before `complete_cleanup()`); when prior scan
  misses or mailbox unlinks occurred in the current slice, initialization is
  deferred by enqueuing `known_attempt_verify` while keeping the scan offset
  advancing. Evidence-free known Attempts with no Ledger root skip cold Ledger
  deferral, and archived `known_attempt_verify` drains with no Ledger root,
  absent evidence, and quiescent writers complete directly.
- After deleting an orphan context or completing an `active_handoff`, local
  traversal resets `offset=0` and clears `stage_dir_stamp` and
  `stage_saw_unlink` so the next pass from `offset=0` serves as the single
  verifying EOF pass — except when finishing a `known_attempt_verify` handoff
  during the read-only shared `attempts` stage, which intentionally preserves
  `cursor["offset"]` to avoid re-scanning and livelocking.
- Legacy `v1.4.10` `cursor["child"]["machine_scope"]` / `consumed_legacy_handoffs`
  adoption (`QQTOOLS-COMPAT-0041`) is retired in `v1.4.12`. Active per-host
  `active_handoff`, `queued_handoffs`, and `receipt_child` (including
  `local_progress_artifacts`) remain intact, and malformed or mismatched
  `task_id` payloads fail closed.
- `resolve_cleanup_handoff_authority()` runs at the top of
  `_drain_active_handoff()` (shared by ordinary maintenance and standalone
  drain) using the actual persisted `local_cursor` dict (never a synthetic
  probe), rejecting any contradiction across `operation_id`,
  `local_cursor.task_id`, `handoff.operation_id`, `handoff.task_id`, and
  `handoff.payload.task_id` with `cleanup_handoff_identity_mismatch` while
  verifying `cfg.machine_name in required_machines` via O(1) direct lookup.
  `drain_local_cleanup_handoff()` acquires `capture_cleanup_guard()` using
  `_cleanup_capture_roots()`, reports `"destructive_attempted": bool`, and
  retains the cursor with `wait_scope="local_blocker"` when unavailable or busy.
- `advance_maintenance_work()` starts a single `InvocationLedger` and reserves
  `FULL_AUDIT_OPERATION_RESERVATION` before `_sweep_one_stale_cleanup_cursor()`
  (`PHASE_OPERATION_RESERVATIONS["cleanup"] = 176`,
  `FULL_AUDIT_OPERATION_RESERVATION = 212`, `32 + 212 = 244 <= 256`). If the
  sweep attempts any destructive handoff drain (`destructive_attempted`,
  `drained`, `waiting`/`in_progress`/`intervention`, non-empty `removed`, or a
  non-`CaptureBusy` exception), it commits the cleanup reservation and yields
  immediately (`maintenance_state="running", more=True`) so sweep and
  descriptor cleanup never stack in one invocation. Malformed `local_order`
  entries in `outbox-eligibility-<project_key>.json` are strictly discarded
  during decoding (`error="eligibility_local_order_malformed"`), degrading
  diagnostic coverage to `"partial"`. The sweep uses bounded `directory_stream`
  traversal with `cleanup-sweep-offset.json` (inspecting at most 8 raw
  directory entries per turn). Managed CLI `admin clean` binds
  `maintenance_hooks(capture_roots_resolver=cleanup_capture_roots)` and loops
  synchronously across 16-child slices (including archived-operation recovery
  when Task truth has already been deleted) to drain any residual
  `active_handoff` before unlinking `cleanup-local-<operation_id>.json`.
- All-patched finalizers capture `group_discovery_outcome` monotonically across
  two-step `group_snapshot_task` -> `group_snapshot_attempt` and CLI
  `_finalize_cleanup_operation()` via a shared helper. To keep
  `cleanup/<task_id>.json` single-copy and within the exact 1 MiB
  `persisted_json_bytes` write guard (enforced at initial creation in
  `_start_cleanup_operation()`, on all active cleanup updates via
  `_write_operation_checked()`, before advancing into `attempts_delete`, and
  before Task/projection/event mutation and archival in
  `_finalize_cleanup_operation()`), the Attempt backup witness is stored in
  sibling `.qexp/operations/cleanup/witness/<operation_id>.json` (backfilled
  for pre-existing non-null snapshots and unlinked only after
  `archive_operation()` succeeds). Post-Task-deletion finalization restores a
  missing `attempt` snapshot from the sibling witness after validating the full
  inner `AttemptRecord` (`task_id` and expected `attempt_number`), failing
  closed with `Conflict("cleanup_attempt_witness_corrupt")` if invalid or
  corrupt. (`v1.4.10`-only finalization retains its legacy non-monotonic
  behavior until restarted.)
