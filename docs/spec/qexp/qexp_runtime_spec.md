---
doc_type: spec
status: active
updated_at: 2026-12-16
archived_at:
---

# qexp Runtime Spec

## Project format in 1.5.0 (`ranked-queue-v1`)

`initialize_shared_root` (`layout.py`) initializes new Projects at Project format `7` with:

- `schema/version.json` carrying `required_capabilities: ["task-events-v2", "ranked-queue-v1"]`
- `scheduling/rank-authority.json` initialized at `{min_rank: 0, max_rank: 0, revision: 0}`
- `ready_v3/` initialized in `state: "active"` (with no legacy `.qexp/indexes/ready/`,
  `.qexp/indexes/offer-deadlines/`, or `.qexp/operations/availability/` directories)

`validate_project_schema` (`runtime/project_format.py`) requires both capabilities in
`required_capabilities` (`SUPPORTED_REQUIRED_CAPABILITIES = {"task-events-v2", "ranked-queue-v1"}`)
for all ordinary readers and writers. Opening an un-activated `cursor_v1` Project or a Project
carrying the `"ranked-queue-activating-v1"` activation fence fails closed with `UnsupportedFormatError`
before any mutation. Exclusive activation and recovery entrypoints (`ranked_queue_activation.py`,
`agent/upgrade_discovery.py`, `commands/upgrade_ops.py`) validate `schema/version.json` through
`validate_ranked_activation_schema()`, classifying roots into `"legacy"`, `"activating"`, or
`"ranked"` and advancing ranked activation after the L2 observation upgrade once all active peers
advertise `"ranked-queue-v1"` (or explicitly via
`qexp admin upgrade advance --project PATH --enable-ranked-queue`). The `1.4.0` offline Task ID
converter (`task_id_migration.py` / `qexp admin migrate`, `QQTOOLS-COMPAT-0029`) is retired and
removed in `1.5.0`.

Task, Group, and Attempt metadata keeps record schema 6. Shared registrations use version 1 with a
boolean `recovery_prepared`. Enrollment publishes a new eligible registration as unprepared until the
local rollback journal has been retired durably. A Project can be inspected or accept unactivated
submissions before this machine registers. MachineRuntime storage is unchanged.

## Registration replacement protocol design

The shared registration envelope retains `registration`. Its integer version
is 1. A boolean `recovery_prepared` records the result of the local rollback
barrier for the registered generation. Validation checks Project and machine
identity, state, generation, expiry and the 64 KiB size limit. A retired
registration must identify its retiring machine, timestamp, reason and matching
generation. Supersession must name its successor generation. A returning retired
machine may settle its local rollback transaction after proving the shared
retirement matches the transaction identity. For interrupted first-time registration,
an absent prior snapshot is accepted only when the saved roster has no binding
for that Project/name and the retired record belongs to the current runtime
identity and root. Replay preserves the shared retirement and machine metadata.
This recovery correction is L0 and uses the existing persisted formats.

The local registry target is version 2, retaining its revision and binding shape.
Source registry version 1 is prepared under its existing registry guard before
mutation. Pending source registration snapshots are interpreted under local
registry and shared registration ownership. Before replay, snapshot data is
converted durably and current shared identities are checked. A rollback may not
overwrite a successor runtime/generation, a replacement reservation, or an
unrecognized target record. An absent prior snapshot cannot authorize deleting
another owner's current record. Conversion preserves the journal until all
effects and their directory barriers complete. The prepared journal records
`replay_state: "rollback_prepared"` before replay; an equal restored roster with
an advanced revision may finish that rollback, including an empty roster after
interrupted first-time registration. Uncertain ownership is diagnosed,
never resolved by deleting the journal.

For a source journal, an uncached registry equal to its saved revision and
bindings proves the precommit state. Under the source transaction's sole local
registry ownership, a current shared publication for an affected name owned by
this exact runtime/root can then be rolled back to the converted snapshot.
If the registry differs, preparation instead recognizes a committed publication
only when its affected bindings and machine records match the current shared
names, runtime identities and generations; a replaced old name must be
superseded by that exact successor. In that case preparation retains the committed
bindings, converts current shared records, and clears the stale journal durably.
It never rolls back committed admission or its recovery obligations. Any other
revision/identity combination retains the journal and blocks. This attribution
depends on the downtime precondition and mandatory local preparation before
every target registration mutation, not merely a matching runtime string.

### Retired per-Project rename records

Releases after 1.4.0 never write the machine-local
`project-registration-replacement.json` slot. Project-owned
`project/registration-reservations/NAME.json` remains part of Project format 7.
Current releases write no reservation, but ordinary registration, adoption and
peer retirement still refuse a reserved name inside the
`registrations.lock`-then-machine-lock fence, so a 1.4.0 peer's pending rename
stays protected.

### Registration conversion and deployment

Enrollment on schema 7 validates the current registration under its ownership lock.
A successor generation must prepare its own recovery registration.

## Record schema 6 clock-capability authority contract

This section supersedes prior chrony-only and single-skew lease rules.
Each authority operation obtains a provider observation with a conservative UTC error interval,
monotonic observation age, drift bound, provider margin, and immutable ID. Chrony and Linux
`adjtimex(2)` are the supported providers; configured priority selects one only after all
qualifying provider intervals overlap. Missing, stale, over-limit, or conflicting evidence is
fail-closed for cross-machine time authority.

Active claims and Attempts explicitly record `authority_mode`. `bounded_lease` persists holder
clock evidence and permits pre-launch reclaim only at `expiry + holder_bound + reclaimer_bound`.
`holder_bound` has null lease evidence, can only be supervised or restarted by its holder
machine with matching process identity, and never expires, enters remote Recovery, or receives
an automatic successor.

Schema-5 cutover on the historical 1.3.35 bridge was fully drained, backed up and fsynced before
final schema-6 configuration was staged; old pre-format-7 roots are not runtime-readable on `1.5.0`.

## 1. Purpose and Authority

This document defines the runtime contract for `qexp` on Project format `7` (`ranked-queue-v1`),
covering Experiment Group, flat Task, Attempt, `rank-authority`, and `ready_v3` truth.

It owns:

- shared and machine-local storage boundaries
- authoritative record shapes and permanent historical-terminal decoding rules
- lock ordering and atomic transition requirements
- Submission Operation commit and idempotency mechanics (including `1.4.6 -> 1.5.0` digest replay)
- Fork B+ placement, monotonic `queue_rank`, `ReadyIndex` (`ready_v3`) First-Fit, claim, lease, fencing, and launch protocols
- local GPU and CPU reservation compensation
- crash recovery, automatic peer-gated L1 `ranked-queue-v1` activation, and `doctor` convergence
- schema validation and fail-closed admission behavior

User-facing concepts, command names, and product behavior belong in
[qexp_product_spec.md](qexp_product_spec.md). This runtime spec may reference canonical
commands to identify a transition, but it must not define a competing CLI surface.

Where documents overlap:

- the Product Spec is authoritative for user-visible behavior
- this Runtime Spec is authoritative for persistence, concurrency, and recovery mechanics

## 2. Status and Cutover

This is the installed schema-7 (`ranked-queue-v1`) Project runtime contract. The Batch-era transition
was intentionally destructive:

- no Batch-era truth is read or migrated
- no Batch-era Task, retry-lineage, index, claim, or operation record is imported
- no mixed-schema runtime is supported outside registered L1 rolling-upgrade boundaries (`QQTOOLS-COMPAT-0037`)
- an unsupported or un-activated `.qexp` schema fails before any ordinary reader or mutating command proceeds
- on the released 1.3.35 bridge, a drained schema-5 root could be upgraded with `qexp admin migrate schema --project PATH --to-schema 6`; pre-format-7 offline conversion (`QQTOOLS-COMPAT-0029`) was retired and removed in `1.5.0`

Loss of Batch-era scheduling metadata is a known and accepted product risk.

## Compatibility-sensitive runtime invariants

This section protects only runtime semantics whose regression would break a protected workflow or
misassign process or GPU ownership. It does not promote general implementation details into public
API.

1. **Legacy classification**: if any project machine record carries legacy metadata, `init`,
   registration, and agent startup must not implicitly reclassify or overwrite it; only
   the released 1.3.35 bridge performs that conversion with
   `qexp admin migrate agent --project PATH --machine NAME`.
2. **Agent ownership**: one shared `MachineRuntime` root has one global agent and one unified GPU
   reservation set. Projects join it only through controlled bindings. A logical `--machine` name
   is not physical-host identity; projects share this arbitration boundary only when they use the
   same `MachineRuntime`.
3. **Running task ownership**: initialization, registration, global-agent lifecycle operations,
   and migration must not take over, terminate, or reinterpret running work outside the target
   binding. The global agent continues its established supervision only for registered projects.
4. **GPU reservation ownership**: reservations retain stable project ID and MachineRuntime
   ownership. Another project or an incomplete migration must not release, overwrite, or treat a
   valid reservation as available capacity.
5. **Migration transition**: verified legacy-agent stop, reservation and local-evidence import,
   and binding enablement are ordered and recoverable. If migration replaces a registration owned
   by another machine runtime, its shared write eligibility must first expire; local PID and
   runtime-path observations cannot shorten that interval. A failure leaves a diagnosable
   incomplete state.

Identity validation reads and validates the persisted identity before operational configuration
loading. Missing identity permits fresh initialization only when a read-only inspection finds
no durable runtime data; inaccessible evidence cannot prove an empty runtime. Initialization
rechecks this condition under the lifecycle lock, without bypassing a validated replacement
transaction's resume protocol. Read/format failures never authorize a replacement identity.

The machine-level `qexp admin check --identity` diagnostic is read-only
and independent of Project selection and Agent configuration. It checks the
identity representation, current-generation pointer, local binding registry and
host continuity before reporting `healthy`. For a seed-derived identity, the
host-bound digest can be checked against the current generation. An explicit
stored runtime ID may have been staged independently of its seed during
replacement; a matching ID and generation alone leave host continuity
unverified. Such a record is blocked rather than treated as healthy. A pending
replacement retains its own resume protocol and blocks identity diagnosis.
The command does not create layout, identity or lock files and does not certify
Agent readiness. Automatic restoration is not supported by this diagnostic
contract; no local archive or observed runtime ID is a trusted recovery source.

## Lifecycle terminal boundary and notifications

Every attempt-backed terminal transition (`succeeded`, `failed`, or `cancelled`) is committed
through one locked terminal-transition primitive. The primitive validates task/attempt identity,
fencing and source phases, writes Attempt and Task truth, archives an active claim, and returns an
immutable lifecycle event. Reservation release, local process-manifest updates, and lifecycle hook
dispatch occur after Group/Task locks are released. Hook and notifier failures are isolated from
authoritative state.

The process that successfully commits the transition dispatches using its own MachineRuntime
notification policy; therefore a controller cancelling a remote pre-launch Attempt sends the
notification. Events retain both execution and dispatching machine names. The canonical global
policy is default-off and Projects inherit unless an explicit sparse override exists. A destination
is a complete provider/source/webhook/signing bundle. New webhook credentials are immutable,
owner-private files beneath that runtime, not files on a Project shared control root; environment
sources and signing variables remain process-local. Policy revisions atomically activate already
published credentials. The policy lock protects reads of credential bytes against concurrent
publication and cleanup; network I/O happens only after releasing it. Reset preserves a tombstone;
never-activated orphans become eligible for cleanup after 24 hours, formerly referenced credentials
seven days after last reference removal. Unknown reachability retains credentials. Notification
records still use an atomic claimed key and provide at-most-one automatic HTTP send attempt,
without retry or exactly-once delivery guarantees.

Notification configuration uses only the canonical private MachineRuntime policy. Shared legacy
notification records, their migration command, and mixed-writer conflict states are unsupported.

## 3. Deployment Model

### 3.1 Project Shared Root

One project has one shared control root:

```text
<project_root>/.qexp
```

The same root is visible to every participating machine. Group is a logical object inside
that root, not a separate filesystem control plane.

Unsupported truth layouts include:

```text
<project_root>/.qexp/<group>/
<project_root>/.qexp/groups/<group>/shared/
<project_root>/<experiment>/.qexp/
```

### 3.2 Shared Project Filesystem

The primary deployment assumes:

- project code and configurations are visible on all machines at the same absolute path
- `.qexp` truth is visible through the same shared filesystem
- machine identities are registered explicitly and are administratively trusted
- processes, PIDs, local launch backend state, GPU reservations, and wrapper state remain local

The agent launches runners directly with its current environment. Execution, fencing, and
recovery do not depend on interactive-shell readiness. Continuous Task and log commands observe
shared truth and Attempt logs directly.

qexp does not snapshot source code. A Task executes the files visible on its execution
machine at launch time.

### 3.3 Project-Local Runtime Root

Standalone operation retains its existing project-local `RootConfig.runtime_root` for its agent
PID, reservations, process manifests, wrapper controls, and recovery evidence. It remains local
and never becomes shared project authority.

For a machine-managed operational command, the verified binding instead selects the disposable
project partition beneath `MachineRuntime`; caller-supplied standalone runtime roots remain
non-authoritative compatibility inputs.

### 3.4 MachineRuntime Root and Project Registry

Machine-agent hot service follows the binding residency and durable activation
contract in [qexp_working_set.md](qexp_working_set.md). Dormancy is scoped to one
runtime, Project, and registration generation; it does not alter registration,
enablement, placement, reservations, or shared truth. Readiness retains its
current-generation validation even when a binding is dormant.

The shared activation journal uses a recoverable pending/event/checkpoint
transaction. Consumer membership and bounded snapshot compaction share its
Project lock; a snapshot is durable before its event prefix is deleted. Machine
registry parsing reuses an immutable tuple while the file witness and revision
remain unchanged, and resident loops do not enumerate dormant bindings on that
steady-state path. See the working-set contract for the exact replay, retirement,
fallback polling, and stopped-agent guarantees.

Machine-agent operation adds one disposable, user-local `MachineRuntime` per qexp Machine. Its
root is `QEXP_MACHINE_RUNTIME_ROOT` when set, otherwise:

```text
~/.qqtools/qexp-machine/
```

The resolver canonicalizes the path without creating it. It rejects an existing non-directory or
a project `.qexp` root. Scheduling and registry mutations create the layout and fail before their
first write if it is not writable. Read-only project commands do not initialize this runtime.
Deployment must provide user-local rather than shared control storage. It has no fallback to a
project's runtime root.
Every qexp agent process uses this resolver to acquire the same lifetime-held machine scheduler
lock.

Temporary compatibility readers, migrations, and protocol adapters in this runtime must be
registered under the project-wide [compatibility governance](../../development/compatibility-governance.md); the
registry's release state does not replace the runtime invariants in this specification.

Operational project commands resolve a canonical shared root and stable Project ID, then require
one matching local registry binding before constructing an authoritative execution context. The
binding supplies the submitting machine and the `MachineRuntime` project-local runtime partition;
saved-context machine/runtime fields, `--runtime-root`, and identity assertions cannot replace
those values. Read-only project commands may observe shared truth without a local binding.

The local CLI context is only a canonical `shared_root` locator. Unknown legacy machine/runtime
fields do not participate in resolution. The 1.3.35 bridge’s `qexp admin migrate agent --project PATH --machine NAME` workflow required
explicit machine input and could receive an explicit custom legacy runtime. Neither path selects
ordinary execution or reservation authority before a verified binding exists.

`MachineRuntime` owns a versioned Project inventory distinct from its effective binding registry,
one random current runtime generation, revisioned global agent configuration, scheduler/registry/
lifecycle locks, one unified GPU reservation set, global-agent PID/status, round-robin cursor, and
project-ID-partitioned local process,
launch, observation, termination, and recovery records. It does not own or duplicate Task,
Group, Attempt, claim, lease, log, or terminal truth.

A version-2 Project inventory entry contains exactly `project_id`, canonical `shared_root`, and
operator enablement. A registry binding contains the same stable identity and path, its
`machine_name`, enablement, a registration generation, and current runtime identity. Every binding's
`machine_name` equals the runtime's `agent.name`: enrollment uses that name, and a rename is
rejected under the registry guard while any binding uses another one. A binding that differs (left
by 1.4.0) is `name_mismatch`. The agent keeps supervising and renewing it, excludes it from
admission, and CLI Project writes fail before mutation. Inventory is reusable intent and never
proves current registration authority.
The effective runtime identity combines the runtime-local random identity with the current Linux
host identity. Copying only a machine-runtime directory to another host therefore cannot renew its
registration generation; uncertain continuity must use explicit adoption after eligibility expires.
Ordinary agent restarts on the same host retain the effective identity.
`project_id` is the stable value in the project's `project/identity.json`; paths are only location
and diagnostic data. Registry changes are serialized and revisioned. Duplicate stable IDs and
duplicate canonical roots are rejected. The project also owns a logical-machine registration
record under `machines/<name>/registration.json`, with a bounded write-eligibility expiry. A
repeated registration by the same runtime renews its generation and retains the operator's
enabled/disabled state. A different runtime cannot reclaim an owned name without running
`qexp project register PATH --adopt-existing` under that same `agent.name` after the previous
eligibility is invalid. The explicit command accepts one Project and preserves the active-eligibility fence.
Superseded generations cannot dispatch or publish machine-authoritative state. A claim or
machine-state publication holds the registration fence from current-generation validation through
its authoritative commit, so a
replacement generation cannot activate between validation and commit. Runtime state is derived as
`enabled`, `draining`
(disabled with local blockers), or `disabled` (disabled with no blockers). A binding may be removed
only when disabled and all associated reservations, process/launch/observation records,
termination decisions, and pending local convergence evidence are absent.
Before committing removal, `MachineRuntime` atomically persists an exact versioned
retirement intent containing the runtime ID, Project ID and canonical root,
logical machine name, and registration generation. Registry removal and later
intent discovery perform no Project-root I/O. The common Project-I/O arbiter
admits `activation_consumer_retire` as bounded background work; its worker proves
the exact old binding absent under a short registry guard, releases that guard,
and repeats the epoch-and-absence fence before every shared mutation. Missing or
already-retired consumer state is successful. Only a completed `retired` result
clears the exact local intent; stale, failed, ambiguous, or interrupted work is
retained for replay. A pending exact intent forces same-runtime re-registration
to allocate a new generation rather than reuse the generation being retired.
After shared terminal truth commits, the agent consumes the corresponding process,
registration, observation, launch-intent, and completed termination records. Successful removal
deletes the binding's disposable project runtime partition before removing the registry entry.
`qexp agent init --machine NAME` publishes a new runtime generation only after a versioned replacement
transaction has recorded the reset policy, staged configuration/inventory, old/new IDs, archive,
and obligation summary. Existing-generation evidence is moved into an immutable archive and never
supervised by the new generation. The current-generation pointer is the atomic publication boundary;
an interrupted transition resumes the recorded target and rejects a different target or policy.
Replacement and transaction recovery hold the runtime scheduler lock under lifecycle
exclusion through publication. An activating Agent rechecks its original runtime identity
and absence of pending replacement under scheduler authority before opening an executor epoch.
The scheduler lock alone cannot identify a signal target. If stop cannot verify the owner
or establish its absence, it preserves the PID evidence and reports `recovery_blocked`.
A restart must resolve that uncertainty before launching a successor.

`qexp project register` resolves confirmed inventory intent and may create or renew only the
current runtime's shared registration. It never uses the recovery-adoption path for image-clone
expansion. Legacy registry bindings become inventory entries; re-enrollment uses `agent.name`.
`project enable` revalidates current registration authority before enabling admission. Legacy
`cursor_v1` Project metadata activates `ranked-queue-v1` through peer-gated upgrade discovery or
`qexp admin upgrade advance --project PATH --enable-ranked-queue`.

### 3.1 Registry-authoritative enablement convergence

For each exact live binding, registry enablement is authoritative and inventory
enablement is a mirror. Inventory-only entries retain reusable intent. A missing,
malformed, unreadable, or unsupported registry never changes a live entry into
inventory-only intent and never permits inventory fallback.

Enablement mutations serialize in lifecycle -> inventory -> registry lock order.
The caller validates current runtime identity/generation and registration
generation, then durably replaces the registry with the requested value and an
incremented registry revision. This registry replacement is the operation commit
point and remains under the registry guard that also fences new claims. Enable
additionally retains shared registration-authority validation; disable does not
require a successful shared Project read.

Enable snapshots the local binding and registry revision under those guards,
releases all three guards for shared registration validation, and reacquires
them before committing. The exact binding and registry revision must still
match; otherwise the command fails without enabling and requires a fresh retry.
A non-returning registration check cannot retain machine-wide authority locks
or prevent a peer Project's local disable operation. Persisted canonical paths
are reconstructed lexically without shared-filesystem resolution under these guards.

After commit, the caller copies only the effective registry value to the exact
inventory entry matched by both Project ID and canonical shared root. It
preserves name provenance, all unrelated entries, and advances the independent
inventory revision only when content changes. Success is reported only after
both replacements return durably. Inventory failure never rewrites registry.

Before startup consumes inventory enablement, and before registration/pool
replay, removal, runtime replacement, or another enablement mutation consumes or
replaces enrollment intent, the same lock order loads fresh records and repairs
each exact live binding from registry. Reconciliation holds the registry guard
through comparison and inventory publication. It creates or deletes no inventory
membership, stores no desired-state journal or recovery payload, and never
writes registry. A newer registry revision or replacement generation is consumed
fresh. Missing exact inventory membership, identity/path conflict, or independent
binding-loss evidence is a blocker rather than permission to reconstruct state.

While a mirror write is pending, existing valid registry-authorized scheduling
and supervision may continue. Operations that consume or replace stale
enrollment intent remain blocked. Agent readiness reports incomplete convergence
and does not accept stale inventory as ready.

Registry publication classifies failures by the atomic primitive's observed
stage. Positive pre-replace failure plus an uncached validation of the exact old
revision is `not_committed`. A normally returned durable replace is direct commit
proof. Failure during or after replacement, directory-fsync failure, unreadable
state, unexpected revision, or identity/generation drift is `outcome_unknown`.
An uncached reread may report a visible revision but cannot convert a failed
parent-directory fsync into durability proof.

## 4. Runtime Invariants

The implementation must preserve these invariants:

1. One project uses one schema version (format `7` with `"ranked-queue-v1"`) and one shared control plane.
2. Batch does not exist in runtime truth.
3. Group, Task, Attempt, Machine, and Submission Operation have distinct records.
4. Task truth is authoritative for Fork B+ `placement`, `scheduling` (`queue_rank`, `paused`, `gather`), current claim, fencing epoch, and current Attempt reference.
5. At most one claim is authoritative for a Task at a time.
6. At most one Attempt may be active for a Task at a time.
7. No process launches before the fenced `claimed -> starting` authorization commits.
8. A stale fencing token cannot update Task or Attempt truth.
9. A queued Task is claimable only when its Submission Operation is committed and `not task.is_paused`.
10. Agents never broaden a Task's `placement.machines` or unpause a paused Task on their own.
11. A running Attempt is never migrated by clearing its claim, and single-Task `pause` applies strictly to unclaimed `queued` Tasks.
12. Group pause, single-Task pause, and cancellation linearize against claim and launch authorization.
13. GPU and CPU reservation failures converge without permanently leaking qexp capacity.
14. Lease expiry after launch authorization never creates an automatic replacement.
15. `ready_v3`, `indexes/task-dependencies/`, `indexes/task-observation/`, and summaries are rebuildable from durable truth; `scheduling/rank-authority.json` self-heals monotonically from Task truth under exclusive `schema_lock`.
16. Every consumer of derived data must establish what committed facts the result covers and whether incomplete publication could invalidate its use. Unknown coverage limits the claims the consumer may make.
17. Missing evidence alone does not prove absence. If permission to execute, replace or reclaim depends on something being absent, the runtime must establish that absence before granting permission.
18. For every continuously eligible background obligation, identify which facts must stay stable,
    which service opportunities it requires and what demonstrates progress. Given those opportunities
    and returning dependencies, bounded work must advance toward completion or expose a concrete
    blocker with its retry or intervention condition. Repeated admission, elapsed time and retries
    alone do not demonstrate progress. Waiting requires evidence that no covered work is runnable
    before the next wakeup or a wakeup mechanism covering changes.

### 4.1 Coverage of derived data

This invariant applies to shared indexes, local caches, summaries and internal decisions.
For each use, identify the authoritative records, the commit point that makes a change
visible, and the scope and revision or interval covered by the result. For example,
a staged Task becomes visible on Submission Operation commit. Its file or index entry
alone cannot establish visibility.

- **Exact results and negative answers.** An exact count or a conclusion that no work
  exists requires evidence of complete coverage for the claimed scope. If an unfinished
  publication could change the answer, verify against authority within the operation's
  budget or use its defined unknown, incomplete or unavailable outcome. An unchanged
  event watermark alone cannot rule out a missing publication.
- **Live and bounded reads.** State only what the inspected range establishes. An empty
  page with a continuation does not establish absence. Counts and sample identities
  attributed to one revision must come from the same view. Later live enrichment and
  successive pages need not share a snapshot.
- **Advisory results.** A hint with unknown coverage may guide a search where the
  operation permits it. It cannot establish completeness or replace the authoritative
  checks required for mutation, claim or launch.

If a committed change can outlive an interrupted publication, readers and recovery
must be able to detect the gap or revalidate the affected facts before relying on
coverage. Finishing one writer's publication must preserve evidence of other pending
changes. Verify these properties across interruption between commit and publication,
overlapping writers, restart and rebuild.

### 4.2 Agent publication attribution

A status or startup observation can attribute a publication to a live Agent
only when active state, runtime, instance, integer PID and process start ticks
agree with independently verified identity. A different live instance may
establish liveness, but cannot inherit readiness, version, policy acknowledgement,
reconciliation or scan diagnostics from the sampled publication. This applies
to timeout and refusal output as well. Process readiness and current Project
coverage remain separate. A new policy may leave a ready Agent with a pending
Project sample.

Startup requires an integer inventory revision matching the capture, including
the transition to an empty enabled roster. For an initial empty machine only,
an omitted revision is acceptable when both inventory and registry exist,
are empty at revision zero in both observations, and the publication lists
no reconciled Projects. Only in this case may an omitted state rely on the
independent active verification. Explicit inactive state, malformed revisions
and missing records fail closed. All policy and recovery gates still apply.

Restart reports the launched instance. The child handle establishes whether
that replacement has exited. Only a matching live publication can supply its
readiness. These observations confer no execution or replacement authority
and require no persisted format or protocol change (L0).

## 5. Coordination Primitives

### 5.1 Required Abstract Operations

The runtime requires a filesystem-backed implementation of:

```text
create_if_absent(path, value)
compare_and_swap(path, expected_revision, new_value)
atomic_replace(path, value)
acquire_exclusive(lock_path, owner, timeout)
acquire_shared(lock_path, owner, timeout)
release_exclusive(lock_path, owner)
```

Required semantics:

- exclusive creation has one winner across participating hosts
- a successful compare-and-swap validates and replaces one authoritative record
- readers never observe partial JSON
- lock ownership is not inferred only from wall-clock age
- all truth writes carry a monotonic object revision
- durable-write behavior is validated on every supported filesystem profile

Transition locks are short-lived serialization tools, not execution ownership. The
selected primitive must either release automatically when its holder process disappears
or provide a separately fenced recovery protocol. File existence alone must never be
treated as proof that a lock is still owned, and agents must not delete an apparently old
lock solely from wall-clock age.

### 5.2 Lock Order

All implementations use this global lock hierarchy:

```text
schema_lock (exclusive for schema/capability activation and rank-authority repair; shared via schema_writer_lock for active narrow writers)
  -> idempotency_lock (submission only)
  -> dependency_lock (dependency writers and Task cleanup only)
  -> sorted Group locks, ordered lexicographically by Group name
       -> sorted Task locks, ordered lexicographically by task_id
            -> sorted Gather slot locks (locks/gathers/<machine>.lock), ordered lexicographically by machine_name
                 -> rank_authority.lock (leaf lock; never held while acquiring Group, Task, or Gather locks)
                 -> ready_v3_catalog.lock
                      -> sorted ready_v3_owner.<owner_key>.lock
                           -> sorted ready_v3_bucket.<bucket_hash>.lock
                                -> task-observation.lock
```

Rules:

- active `ranked-queue-v1` narrow writers acquire `schema_writer_lock(cfg, require_narrow=True)` (shared side of `schema.lock`) before any identity, Group, Task, or leaf lock; schema/capability activation and `rank-authority.json` repair acquire exclusive `schema_lock`
- a grouped Task control operation acquires Group then Task; an ungrouped Task operation acquires only the Task lock
- submission acquires its keyed `idempotency_lock` before `dependency_lock` (when applicable) and before any Group or Task lock; same-key retries serialize on that lock while unrelated keys do not
- dependency submission and editing, reverse-dependency projection repair, and Task-cleanup start acquire Project `dependency_lock` before every affected Group and Task lock
- operations that cover several Groups acquire each non-null Group lock in stable lexicographical name order; an ungrouped Task contributes no Group lock
- a multi-Task operation acquires Task locks in sorted `task_id` order
- no code path may acquire `dependency_lock` or a Group lock while holding a Task lock
- `rank_authority.lock` and the `ready_v3` locks (`ready_v3_catalog.lock -> sorted ready_v3_owner -> sorted ready_v3_bucket`) are leaf locks: no holder of `rank_authority.lock` or any `ready_v3` lock may wait on a Group, Task, or Gather slot lock
- Gather slot locks (`locks/gathers/<machine>.lock`) sit strictly between `sorted Task locks` and `rank_authority.lock` / `ready_v3` locks. No code path may acquire an old occupant Task's lock while holding a new Task's lock or a Gather slot lock; slot reconciliation must pre-read `scheduling/gathers/<machine>.json` unlocked to discover any prior occupant `T_old`, compute the full sorted affected Group and Task lock set (`{T_new, T_old}`), acquire locks in global order, and re-read under lock (retrying up to a bounded limit if the occupant changed)
- Task cleanup holds `schema_writer_lock -> [dependency_lock ->] [group_lock ->] task_lock` and
  must never acquire `registrations.lock` or `machine_lock` (which pre-launch recovery and machine
  retirement acquire outside Group/Task or schema locks); cleanup waiver checks read peer
  `machines/<peer>/registration.json` lock-free via atomic `read_registration_document` validation
  and fail closed on missing, unreadable, corrupt, `eligible`, or `expired` records
- machine-local reservation locks are outside the shared lock order and must not be held while waiting indefinitely for a shared lock

The Group lock linearizes dispatch barriers, membership sequence allocation, Worker Set
changes, and grouped launch authorization. The Task lock linearizes claim, queue-rank/pause/placement
mutations, retry, cancel, lease, and current-Attempt transitions.

## 6. Shared Directory Layout

The canonical `ranked-queue-v1` shared layout is:

```text
<shared-root>/
  schema/
    version.json
    group-authority.json
    attempt-log-generation.json
    attempt-log-readiness.json
  project/
    identity.json
    writer-capabilities.json
    lease-policy.json
  groups-v2/
    <group-name>.json
  tasks/
    <task-id>.json
  attempts/
    <task-id>/
      <attempt-number>.json
  scheduling/
    rank-authority.json
    gathers/
      <machine-name>.json
      generations/
        <machine-name>.json
  ready_v3/
    state.json
    owners.json
    dirty/
      <op-id>.json
    owners/
      <owner-key>/
        manifest.json
        subsets.json
        buckets/
          <bucket-name>/
            pages/
              <page-index>.json
  operations/
    submissions/
      <operation-id>.json
    group-control/
      active/<operation-id>.json
      <operation-id>.json
    cleanup/
      active/<task-id>.json
      <task-id>.json
    upgrades/
      ranked-queue-activation.json
      ranked-queue-migrated-claims/
        <task-id>.<fencing-token>.json
  idempotency/
    submissions/
      <key-digest>.json
  claims/
    archive/
      <task-id>/
        <fencing-token>.json
    pending/
      <task-id>/
        <fencing-token>.json
  machines/
    <machine-name>/
      machine.json
      registration.json
      state/
        agent.json
        gpu.json
        summary.json
      events/
        <date>/
          <event-id>.json
  locks/
    schema.lock
    rank_authority.lock
    ready_v3_catalog.lock
    ready_v3_owner.<owner-key>.lock
    ready_v3_bucket.<bucket-hash>.lock
    task-observation.lock
    groups/
      <group-name>.lock
    tasks/
      <task-id>.lock
    gathers/
      <machine-name>.lock
    idempotency/
      <key-digest>.lock
  events/
    <date>/
      <event-id>.json
  indexes/
    task-dependencies/
      state.json
      generations/<generation>/records/<prerequisite-task-id>.json
    task-observation/
      state.json
  logs/
    <task-id>/
      <attempt-id>.log
```

Layout rules:

- legacy `.qexp/indexes/ready/`, `.qexp/indexes/offer-deadlines/`, and `.qexp/operations/availability/` are retired and never created on `ranked-queue-v1` Projects (including during `doctor` / `admin repair`)
- object truth is organized by object type, not by experiment directory
- active claim truth is embedded in the Task record, not split across machine-private claim directories
- archived claim records are immutable audit history
- pending claim records retain an archive retry payload; they must be reconciled before Task cleanup deletes the corresponding Attempt truth
- machine state is writable only by that machine, except repair metadata explicitly written by `doctor`
- `ready_v3`, `indexes/task-dependencies/`, and `indexes/task-observation/` are rebuildable sidecar projections; Task, Group, Attempt, and Submission truth remain authoritative
- unfinished Group control and cleanup truth lives below its type-specific `active/` directory; completed truth is published at the stable history path before active truth is removed
- captured Attempt stdout/stderr logs are shared observability artifacts; process evidence, PIDs, reservations, wrappers, and locks remain machine-local

## 7. Common Record Envelope

Every mutable shared truth record uses:

```yaml
meta:
  schema_version: int
  revision: int
  created_at: str
  updated_at: str
  updated_by:
    actor_type: cli | agent | doctor
    machine_name: str
    process_id: str
```

Rules:

- `revision` starts at one and increases on every accepted mutation
- the object identifier inside the record matches its path
- timestamps use UTC RFC 3339 form
- timestamps support observation and soft deadlines; revisions and locks decide ordering
- unknown required schema fields fail validation
- writers must not silently discard unknown fields from a newer schema

## 8. Authoritative Object Contracts

### 8.1 Schema and Project Identity

`schema/version.json` contains:

```yaml
schema:
  name: qexp-runtime
  version: 7
  minimum_reader_version: 7
  created_at: str
  required_capabilities:
    - task-events-v2
    - ranked-queue-v1
```

`validate_project_schema()` requires exact `version: 7`, `minimum_reader_version: 7`, unique string
capabilities matching exactly `{"task-events-v2", "ranked-queue-v1"}`.
During fenced ranked queue activation (`QQTOOLS-COMPAT-0037`), `"ranked-queue-activating-v1"`
temporarily fences ordinary readers and writers until `ready_v3` and `rank-authority.json` are active
and `"ranked-queue-v1"` is atomically published.

`project/identity.json` contains a stable project ID and canonical shared-root identity.
Every local runtime root is namespaced by that project ID so two projects using the same
machine name cannot share reservations or process manifests.

`project/writer-capabilities.json` (L1) records the Project-wide one-way writer capability ledger:

```yaml
version: 1
task_env_v1: bool # fresh v1.5.0+ Projects initialize true; upgraded older Projects require explicit advance
```

When `task_env_v1` is `false` or absent, submitters reject explicit `-e`/`--env` or non-`auto`
environment inheritance before mutating Project state; advancing it to `true` via
`qexp admin upgrade advance --project PATH --enable-task-env-writers` is a one-way switch once
participating machines have upgraded.

### 8.2 Group Truth

Group truth lives at:

```text
groups/<group-name>.json
```

Required logical shape:

```yaml
group:
  name: str
  creation_operation_id: str | null
  dispatch_state: active | paused
  dispatch_epoch: int
  worker_set_epoch: int
  next_membership_sequence: int
  pending_submission_commit: null | object
  worker_set:
    <machine-name>:
      state: active | borrow | draining | removing
      scheduling_role: primary | borrow
      gpu_limit_gpus: int | null
      state_epoch: int
      added_at: str
      added_by_operation: str | null
      drain_requested_at: str | null
      remove_requested_at: str | null
      terminate_running: bool
  cancellation_barriers:
    - operation_id: str
      membership_high_watermark: int
      terminate_running: bool
      created_at: str
```

Group rules:

- `creation_operation_id` is null for administratively created and historical Groups; a non-null
  value permanently identifies the Submission Operation that created the Group
- a marked Group is effective only when that exact Submission Operation is proven committed;
  missing, corrupt, unreadable, or noncommitted operation truth fails closed
- ordinary list/show, status, Worker, scheduling, placement, admission, discovery, ready-member,
  and aggregate readers share this visibility proof; diagnostic and repair paths may request raw
  provisional truth while reporting its owner and recovery state
- Group membership is derived from Task truth
- each grouped Task receives one immutable `group_membership_sequence`
- membership sequences are allocated only during commit under the Group lock
- `pending_submission_commit` reserves one operation's sequence range and Worker Set
  changes while its cross-file commit is being completed
- every Group-lock operation must finish or abort an existing pending submission commit
  before performing unrelated Group control
- cancellation captures the current membership high watermark
- Tasks committed later have a higher sequence and are outside that cancellation snapshot
- pause increments `dispatch_epoch`
- every Worker Set role, quota, or lifecycle-state change increments `worker_set_epoch` and
  records the resulting value as that worker's `state_epoch`
- Worker Set state is authoritative eligibility input, not a display-only summary
- removed machines remain auditable through events or tombstone history

A Worker member contains `scheduling_role: primary | borrow` and
`gpu_limit_gpus: positive-int | null`. Its persisted `state` is one of
`active | draining | removing`: claimable Workers use `active`, while `scheduling_role` controls
primary/borrow admission; `draining`/`removing` are not claimable. Both roles may carry a
finite limit. All three fields are required; legacy `state: borrow` and `borrow_limit_gpus`
encodings are unsupported. No Group-wide capability acknowledgement is required.

### 8.3 Task Truth

Task truth lives at:

```text
tasks/<task-id>.json
```

Canonical Fork B+ (`ranked-queue-v1`) logical shape:

```yaml
task:
  task_id: str
  group_name: str | null
  group_membership_sequence: int | null
  submission_operation_id: str | null
  name: str | null
  depends_on_task_ids: list[str]
  ready_generation: int
  spec:
    command: list[str]
    working_directory: str
    lane: gpu | cpu
    requested_gpus: int  # GPU lane only; CPU lane uses requested_cpus instead
  placement:
    mode: group | machines
    machines: list[str]  # empty [] iff mode == "group"; sorted unique machine names iff mode == "machines"
  scheduling:  # required on live/ranked records; null only on decoded historical terminal cursor_v1 records
    queue_rank: int
    paused: bool
    paused_at: str | null
    gather: {gather_id: str, target_machine: str, generation: int} | null  # authoritative Gather overlay (§8.3.2)
  state:
    projection: queued | running | succeeded | failed | cancelled | blocked
    reason: str | null
    phase_changed_at: str
  control:
    cancellation_requested_at: str | null
    cancellation_operation_id: str | null
    terminate_running: bool
    requested_by: str | null
    termination_acknowledged_at: str | null
    termination_result: terminated | already_exited | failed | null
    cleanup_operation_id: str | null
    cleanup_state: preparing | waiting_ack | null
  attempt_control:
    next_attempt_number: int
    current_attempt_id: str | null
    current_attempt_number: int | null
  claim_control:
    fencing_epoch: int
    active_claim: null | object
```

`active_claim` contains:

```yaml
claim_id: str
attempt_id: str
attempt_number: int
machine_name: str
reservation_id: str
fencing_token: int
claimed_at: str
authority_mode: bounded_lease | holder_bound
lease_expires_at: str | null
launch_state: claimed | starting | running
launch_authorized_at: str | null
group_dispatch_epoch: int | null
group_worker_set_epoch: int | null
ownership_transition: object | null
```

Task codec, placement, and invariant rules:

- Task has no `batch_id`; Task identity (`task_id`) and command specification (`spec`) survive retries and in-place queue controls
- `TaskRecord.new_ranked(...)` is the sole runtime constructor; `TaskRecord.to_dict()` emits ONLY canonical Fork B+ `placement` and `scheduling`
- **Permanent terminal codec rule (`TaskRecord.from_dict`):**
  - Non-terminal (`queued`, `running`, `blocked`) legacy `cursor_v1` `TaskRecord`s (`placement_policy` / `placement_runtime`) are rejected unconditionally by ordinary `TaskRecord.from_dict()` (`allow_legacy_non_terminal=False`; `allow_legacy_non_terminal=True` is restricted strictly to `ranked_queue_activation.py` under `QQTOOLS-COMPAT-0037`).
  - Historical terminal (`succeeded`, `failed`, `cancelled`) `cursor_v1` `TaskRecord`s on upgraded Projects decode in memory into canonical Fork B+ `placement` (`sharing_mode == "spillover"` with `fallback_constraint == "group"` on a grouped Task -> `{"mode": "group", "machines": []}`; explicit spillover fallback list -> `{"mode": "machines", "machines": sorted({home_machine, *fallback})}`; otherwise -> `{"mode": "machines", "machines": [home_machine]}`) with `scheduling = None`, avoiding any offline history rewrite.
  - Mixed-shape documents combining `placement_policy`/`placement_runtime` with `placement`/`scheduling` are always rejected.
- **Canonical placement domain queries (`runtime/placement.py`):**
  - `base_placement(task) -> TaskPlacement`: durable placement intent (`mode`, sorted tuple `machines`), ignoring temporary `Gather` overlays.
  - `effective_dispatch_eligibility(task, group, machine) -> bool`: dispatch-time eligibility checking `not task.is_paused`, `projection == "queued"`, no cancellation request, `active_claim is None`, Group `dispatch_state == "active"` and active Worker `gpu_limit_gpus` fit when grouped, `base_placement(task).allows_machine(machine)`, and absence of an active `Gather` overlay targeting another machine.
  - `post_transition_eligibility(task, group_after_change, exclude_machine=...) -> bool`: structural worker-removal stranding check verifying at least one remaining `active` Worker allowed by `base_placement(task)` can fit `requested_gpus`, deliberately ignoring temporary `Gather` overlays.
- `fencing_epoch` increases whenever new ownership authority is issued, and `active_claim.fencing_token` equals `fencing_epoch`
- absence of `active_claim` means no machine owns execution authority
- user-facing Task projection is derived from Task and current Attempt truth; Task truth wins over every sidecar index or machine summary
- `depends_on_task_ids` is a sorted, unique list of exact same-Project Task IDs; Group identity is loaded from current Task truth and is not copied into an edge

### 8.3.1 Project-wide Task dependency protocol

The permanent `task-dependencies-v2` capability expands the dependency graph from one Group to
the complete Project. A grouped or ungrouped downstream Task may reference a grouped or ungrouped
prerequisite in the same Project. An ID absent from the selected Project is missing; dependency
validation never searches another Project. Both committed Tasks and candidates in the same atomic
Submission may be referenced. The complete candidate overlay is visible to validation, and the
Submission publishes the whole graph or none of it.

Every dependency mutation holds the schema writer fence and, for Submission, its idempotency-key
lock before the Project dependency-mutation lock. It then resolves every affected Task's current
Group, locks the distinct non-null Groups by name, locks downstream and prerequisite Task IDs by
ID, and rereads all truth. Validation rejects missing or uncommitted prerequisites, self edges,
cleanup in progress, and cycles. Cycle traversal follows only the complete Project-local closure
reachable from candidate edges. Because all edge writers share the Project fence, two concurrent
edits that would jointly form a cycle serialize and at most one commits.

Claim does not acquire the Project dependency-mutation lock. It resolves the downstream and direct
prerequisites, locks their non-null Groups and Task IDs in the same stable order, then rereads the
downstream dependency identity and every prerequisite before reservation or Attempt creation. A
changed identity restarts or rejects that claim. Locks are released before process launch and
network or other unbounded I/O. The derived gate has this precedence:

1. missing, malformed, cleaning, or inconsistent prerequisite truth is `invalid`;
2. otherwise, a failed or cancelled prerequisite is `blocked`;
3. otherwise, any prerequisite not yet succeeded is `waiting`;
4. only all succeeded prerequisites, including the empty set, produce `ready`.

Only `ready` authorizes claim. A queued downstream retains its ready marker while waiting. Bounded
cyclic candidate traversal advances past it and later rechecks the gate even when the downstream
revision did not change. Dependency-only primary-demand probes use the same recheck behavior.
Notifications and the reverse projection may reduce latency or discovery cost but are never
scheduling authority.

Task truth is the sole edge authority. `indexes/task-dependencies/` contains a rebuildable reverse
projection used only to find cleanup conflicts:

```text
indexes/task-dependencies/
  state.json
  generations/<generation>/records/<prerequisite-task-id>.json
```

Rebuild capture and both audit phases checkpoint bounded edge windows within each Task or
reverse record. A partial cursor stores the directory offset, Task ID, and next edge offset;
legacy directory-only cursors start at the first edge. The directory cursor advances only after
all edges for that record complete. Replaying an interrupted window is idempotent, and canonical
mutations still invalidate the building generation under the dependency fence.

The state binds Project identity, protocol version, active or building generation, phase, cursor,
revision, and `active | building | degraded` status. An active generation contains one record for
every live Task, including Tasks with no dependents. Each record names its prerequisite Task ID and
the sorted direct downstream Task IDs, plus an identity-bound content digest so valid-looking
truncation or omission is rejected as damaged coverage. Edge mutation first durably marks the
projection degraded, changes canonical Task truth, updates all affected records, and only then
republishes active coverage. A crash at any boundary therefore leaves Task truth authoritative and
cleanup disabled; it cannot publish false complete coverage.

Rebuild uses a new generation and bounded resumable passes under the dependency fence: capture
canonical Task edges, audit every forward edge against the reverse records, audit every projected
dependent against live downstream truth, then atomically select the generation as active. Cursors
and generation identity are durable. Missing, malformed, stale, incomplete, or under-repair
coverage fails closed for cleanup but does not affect claim or scheduling safety. Repair never
creates or deletes a canonical edge.

Cleanup start takes the dependency fence, requires active projection coverage, reads the target's
record, then locks the target and projected downstream Groups and Tasks in global order. It rereads
the projection state and validates every projected dependent against live downstream Task truth.
Any confirmed direct dependent rejects cleanup regardless of downstream terminal state. Any
projection mismatch degrades coverage and blocks deletion. The same check and fence precede final
Task deletion, so a new edge and cleanup start cannot both commit. Deleting a downstream Task also
removes its outgoing reverse memberships before coverage returns to active.

`task-dependencies-v2` is additive to `task-dependencies-v1`. Fresh roots install both and an empty
active reverse projection before admission. Existing roots evaluate durable v1 dependencies until
the machine-rolling coordinator proves every eligible writer meets the v2 writer floor, builds and
audits the projection, and installs the v2 required capability. Running Attempts continue during
this L1 rollout. New dependency declarations and edits in 1.3.30 require v2, while replay of
already durable submissions retains its original protocol. The activation turn owns exclusive schema exclusion, which drains admitted
schema-reader writers, and owns the dependency fence from its final projection check through the
capability write. Every later mutation reacquires the schema reader fence and validates the full
required-capability set; unfinished recovery and CLI operations therefore cannot cross the
activation boundary on cached v1 admission. Once installed, an older process rejects the unknown
capability before mutation or scheduling. Activation is forward-only; recovery resumes the same
build or rebuild, while rollback requires restoring a pre-activation root snapshot and compatible
process set.
- `ready_generation` is non-negative and monotonic; additive schema-6 records without the field
  read as generation zero until a ready-producing transition or the ready builder assigns one

### 8.3.2 Gather Overlay, Slot Lifecycle, Claim Evidence, and Fenced Recovery

- **Authoritative vs derived state:** `task.scheduling.gather` (`{gather_id, target_machine, generation}` or `null`) is the sole authoritative Gather binding. `<project>/.qexp/scheduling/gathers/<machine>.json` (`schema_version: 1`, `state: "arming" | "active"`, `project_id`, `machine_name`, `registration_generation`, `task_id`, `group_name`, `requested_gpus`, `gather_id`, `generation`, `created_at`, `created_by_machine`) is a bounded derived lookup, paired with `<project>/.qexp/scheduling/gathers/generations/<machine>.json` which allocates strictly increasing slot `generation >= 1` under `locks/gathers/<machine>.lock` alongside unique `gather_id` (`gth_<uuid4_hex>`).
- **Lookup-ahead arming & authority-first release:** Arming allocates `(generation, gather_id)`, atomically writes `gathers/<machine>.json` with `state: "arming"`, commits `task.scheduling.gather` through `mutation_coordinator` (dirty `ready_v3` intent -> Task truth -> `ready_v3` publish -> clear intent), and flips `gathers/<machine>.json` to `state: "active"`. Release always clears `task.scheduling.gather` via `mutation_coordinator` first (combined into a single transition when paired with claim, cancel, pause, or placement update), then conditionally unlinks `gathers/<machine>.json` only when `(gather_id, generation, task_id)` matches exactly (ABA-safe). Group-level mutations inspect only the bounded set of `gathers/<machine>.json` files for affected Workers.
- **Claim evidence & competing-claim serialization:** Target GPU claims for an actively gathered Task require `kind: "active_gather_target"` wire evidence carrying matching `(gather_id, gather_generation)`; ordinary `ready_v3_bucket_entry` evidence cannot bypass an active Gather binding. Competing GPU claims on `(Project, Machine)` revalidate the active Gather slot under authoritative locks (`Group -> Task -> Gather slot`) and reject with `held_by_gather` (or `gather_unresolved` when Gather/capacity evidence is unreadable/incomplete). Non-target Machines reject with `gather_non_target`.
- **Read-only observation vs fenced maintenance:** Read-only paths (`observe`, `primary_demand`, `quiescence`, `queue`, `why`, `--dry-run`) never create, release, repair, or reconcile Gather state. Bounded fenced maintenance on upgraded peers reconciles abandoned `"arming"` records, stale sidecars, permanent structural infeasibility (`gather_released_infeasible`), and confirmed offline/retired/expired target registrations (`gather_released_target_offline`)—clearing Task authority first and conditionally unlinking the matching slot.

### 8.4 Attempt Truth

Attempt truth lives at:

```text
attempts/<task-id>/<attempt-number>.json
```

Required logical shape:

```yaml
attempt:
  attempt_id: str
  task_id: str
  attempt_number: int
  phase: claimed | starting | running | succeeded | failed | cancelled | orphaned
  machine_name: str
  assigned_gpus: list[int]
  reservation_id: str
  current_fencing_token: int
  token_history: list[int]
  lease:
    claimed_at: str
    renewed_at: str
    expires_at: str | null
    clock_evidence: object | null
  authorization:
    group_name: str | null
    group_dispatch_epoch: int | null
    group_worker_set_epoch: int | null
  process:
    wrapper_pid: int | null
    wrapper_start_time_ticks: int | null
    process_group_id: int | null
    process_group_start_time_ticks: int | null
    local_process_manifest: str
    log_references: list[str]
  termination:
    requested_by_operation_id: str | null
    requested_at: str | null
    acknowledged_at: str | null
    result: terminated | already_exited | failed | null
  timestamps:
    launch_authorized_at: str | null
    process_created_at: str | null
    running_at: str | null
    orphaned_at: str | null
    recovered_at: str | null
    finished_at: str | null
  result:
    exit_code: int | null
    signal: int | null
    category: str | null
    reason: str | null
```

Attempt rules:

- Attempt is materialized idempotently when a claim allocates its attempt number
- `claimed` is pre-launch and revocable
- `starting` means the shared launch gate committed
- `running` means the owning Agent fenced and published immutable local process-creation evidence into shared Attempt truth
- every launch-authorized `starting` or `running` Attempt uses `holder_bound`; its active lease and
  clock evidence are null and its prior bounded evidence is retained in transition history
- `launch_authorized_at` is written once by the Scheduler when the shared launch gate commits
- `process_created_at` is written once by the passive Runner immediately after guardian process creation, in its immutable local registration
- `running_at` is written once by the owning Agent when it accepts that registration and commits shared `running` truth
- a terminal Attempt never returns to an active phase
- `orphaned` records historical ambiguous process ownership imported from supported older sources
- a recovery CAS may issue a new token for the same orphaned Attempt
- every older token remains in immutable history and loses write authority

### 8.4.1 Cancelled Attempt retry diagnostics

The ordinary retry transaction acquires the existing Group/Task authority locks
and reloads Task and its current Attempt. A cancelled Task cannot transition to
queued. Active ownership, absent or nonterminal Attempt truth is reported as
`termination_recovery_pending`; malformed/unreadable or contradictory terminal
identity is `termination_evidence_conflict`. Exact cancelled terminal records with
`result.reason = terminated_by_agent` return `unsupported_evidence`, because the
retained records lack immutable cancellation history. Other cancelled execution
returns `retry_not_eligible`.

These are diagnostic rejections: Task revision, fencing, current/next Attempt
identity, frozen specification and Attempt result remain unchanged. Cancelled
retry diagnosis precedes ready-generation reservation and creates no queue state.
No successor or new persisted receipt is emitted.
Existing exact terminal cleanup proceeds independently; eligibility diagnostics
neither replay signals nor release resources. A future historical import/retry
protocol needs a separate public compatibility decision and an independently
retained cause/intent authority before introducing a writer.

### 8.5 Submission Operation Truth

New submission Task IDs encode 60 independent random bits with the lowercase Crockford
alphabet `0123456789abcdefghjkmnpqrstvwxyz`. Before freezing a plan, the allocator checks
each candidate against that Project’s Task truth, cleanup tombstones and earlier batch
allocations. It may retry eight collisions. Manifest keys and local dependency references
participate in the raw request digest. The resolved context contains allocated IDs and
concrete edges. Publication stages prerequisites before dependents, and returns committed
IDs and Group membership sequences in input order. A conflict with a frozen ID fails the
submission. Replay uses the persisted plan.

Submission Operation truth lives at:

```text
operations/submissions/<operation-id>.json
```

It is an internal diagnostic object, not a daily CLI resource.

Required logical shape:

```yaml
live_progress_selection: object # frozen live-progress policy per task_id
task_env: # L1 additive top-level namespace; absent on historical operations -> legacy environment
  version: 1
  submitting_runtime_id: str | null # 64-hex runtime_instance_id when available
  captured_present: dict[str, str] # allowlisted submitting environment entries (keys/values bounded, never on TaskRecord)
  captured_unset: list[str] # allowlisted keys explicitly unset at submit time
  tasks:
    - task_id: str
      inherit_mode: auto | inherit | none
      explicit_env: dict[str, str | null] # null unsets inherited key
  env_digest: str # SHA-256 over canonical task_env body (version..tasks)
submission:
  operation_id: str
  kind: single | bulk
  idempotency_key: str
  raw_request_digest: str
  resolved_context_digest: str
  original_submitting_machine: str
  target_group: str | null
  scheduling_model: ranked_queue_v1 | null # optional; null on historical pre-activation operations
  state: preparing | committing | committed | aborted | blocked
  resolved_context:
    task_ids: list[str]
    task_specs: list[object] # carries resolved placement_mode & placement_machines
    create_group: bool
    worker_set_additions: dict[str, object]
    worker_set_declared: bool # optional on historical operations
    default_grouped_placement: group | null # optional
    group_precondition:
      exists: bool
      revision: int | null
      worker_set_epoch: int | null
      group_digest: optional SHA-256 of the published Group identity and group fields
    planned_worker_set: list[str]
  commit_plan:
    group_membership_sequences: list[int] | null
    pending_group_revision: int | null
    allocated_ranks: list[int] | null
  staged_task_count: int
  committed_at: str | null
  failure_reason: str | null
  failure_diagnostic: null | object # absent only on historical operations
```

The idempotency mapping lives at:

```text
idempotency/submissions/<sha256(project-id + key)>.json
```

It maps one project-scoped key to one operation ID and is created exclusively.

Submission rules:

- the canonical raw request covers normalized Fork B+ `placement: {"mode": "group" | "machines", "machines": [...]}` (or CLI placement intent), `position_intent: "front"`, `default_grouped_placement: "group"`, manifest content, and submission-affecting CLI arguments
- legacy 1.4.x `task_observation` metadata on historical operations is ignored by 1.5.0 readers
  without compatibility shims (L1 read-tolerant); similarly legacy `AttemptRecord.process["tmux_reference"]`
  and `<project>/.qexp/tmux-policy.json` are tolerated without crashing
- `task_env` (L1) is stored at top level outside `resolved_context` and `TaskSpec`:
  - absent on historical operations -> launch resolves the legacy environment path
  - present but malformed (invalid version, digest mismatch, missing task entry, reserved key, or invalid mode) -> runner launch fails closed with exit `78` (`EX_CONFIG`), never `launch_unverifiable`
  - compaction preserves `task_env` (including malformed `task_env` records rather than silently dropping them) so fail-closed launch semantics remain intact
- YAML formatting, key order, and manifest path are not semantic input
- explicit `--group` overrides manifest `group.name`; omission of both selects no Group
- `--expect-machine` and `QEXP_MACHINE` assert the verified local binding. Conflicting flag or
  environment values fail before mutation. Repeatable `--worker MACHINE` (or YAML `placement`) selects Task placement
- `"current"` inside `placement.machines` resolves to the verified submitting machine; non-current
  target machine(s) on ungrouped Tasks require valid current-generation shared Project machine records
  and never trigger remote activation or write target-machine local state
- manifest Worker Set changes come only from `group.workers`; root `workers` and
  `defaults.placement.workers` are invalid
- the first operation resolves `"current"`, generated Task IDs, Fork B+ placement
  (`placement_mode`, `placement_machines`), original submitting machine, planned Worker Set, Group revision/worker-set epoch, and
  explicit Worker Set additions exactly once
- either input mode may create a missing Group; without a Worker declaration the exact initial
  Worker Set is the verified submitting machine, while an explicit declaration is exact
- retries load the existing operation before resolving machine-relative values
- `submission_request_matches_existing()` verifies `raw_request_digest` across machines and across
  `1.4.6 -> 1.5.0` upgrades (matching both native `1.5.0` Fork B+ digests and semantically identical
  `1.4.6` persisted SHA-256 raw-request envelopes via `_matches_v146_persisted_digest()`, while still
  rejecting any semantic difference with `IdempotencyConflict`; see
  [qexp_upgrade_guide.md](qexp_upgrade_guide.md#submission-schema-lock-and-146---150-idempotency-replay))
- retries never reinterpret `current`, regenerate Task IDs, reallocate `commit_plan.allocated_ranks` once reserved, or recompute Worker Set changes
- supported whole-operation writers retain unknown additive fields without temporary dual-format writers

### 8.6 Group Control Operation Truth

Group cancellation operation truth lives at:

```text
operations/group-control/<operation-id>.json
```

Required logical shape:

```yaml
group_control:
  operation_id: str
  operation_type: cancel
  group_name: str
  state: preparing | converging | waiting_ack | completed | blocked
  group_revision_at_start: int
  dispatch_epoch_at_start: int
  membership_high_watermark: int
  terminate_running: bool
  progress:
    target_tasks: int
    already_terminal: int
    queued_cancelled: int
    prelaunch_cancelled: int
    running_allowed: int
    termination_pending: int
    termination_acknowledged: int
    blocked: int
  pending_machine_acknowledgements:
    <machine-name>: list[str]
  created_at: str
  updated_at: str
  completed_at: str | null
  blocked_reason: str | null
```

Rules:

- Group truth stores the cancellation barrier and operation ID
- Task and Attempt truth store authoritative per-Task cancellation and termination result
- operation progress and pending-machine maps are durable, revisioned projections that can
  be recomputed from Task and Attempt truth
- default cancellation completes after every in-snapshot Task is classified as already
  terminal, cancelled, or allowed to continue running
- terminating cancellation completes only after every targeted active Attempt has a
  terminal acknowledgement
- unreachable or ambiguous active processes keep the operation in `waiting_ack` or
  `blocked`; they are never counted as acknowledged
- completed operations remain immutable audit history

### 8.7 Machine Truth

Machine declaration lives at:

```text
machines/<machine-name>/machine.json
```

Required fields include:

- stable `machine_name`
- project and shared-root identity
- local runtime root
- agent mode
- GPU inventory or discovery configuration
- optional administrative tags

In shared mode, machine identity is explicit:

```bash
qexp agent init --machine gpu2a
qexp project register /path/to/project
```

### 8.8 Agent and Snapshot Truth

`machines/<machine>/state/agent.json` is the machine-owned shared lifecycle record.

It contains:

- configured mode: `on_demand | daemon`
- observed state: `stopped | starting | active | draining | idle | stale | failed`
- agent instance ID and PID
- started, heartbeat, idle, and transition timestamps
- current active Attempt IDs
- stop or drain reason

`state/gpu.json` and `state/summary.json` are advisory snapshots. They must not authorize a
claim, prove physical GPU idleness, or override local reservation truth. The agent refreshes
the snapshots with its heartbeat; observers may mark a machine stale without treating that as
proof that a local process stopped.

When agent-side NVML external VRAM probing is active, the machine GPU snapshot includes an
additive advisory `external_vram` section under `gpu_policy` (`status`, `reason`, `threshold_mib`,
`policy`, `busy_gpu_ids`, `blocked_gpu_ids`, and per-GPU `gpus.<id>.{gpu_id, external_vram_mib,
busy, excluded_reason}`). Older readers ignore this additive field cleanly, and it never replaces
`gpu-reservations.lock` truth.

### 8.9 Cross-Record Ordering

Task truth is the ownership authority. Attempt truth is durable execution history and
process evidence.

Required write order:

- claim, launch authorization, and lease renewal update Task authority first, then
  reconcile Attempt truth idempotently
- terminal process reconciliation validates the Task token, writes the Attempt terminal
  result, then clears Task claim and publishes the Task terminal projection
- Submission Operation state decides staged Task visibility
- Group truth decides dispatch, membership ordering, and Worker Set eligibility

Project-I/O lease renewal uses the same Task-first rule. Its request ID identifies
one immutable clock observation and one renewal plan, including the policy's
renewal cadence. The Task commit stores the
expiry, clock evidence, and request marker before Attempt reconciliation; replay
must finish a Task-only partial commit from those exact fields and must never
derive a later expiry from an old clock marker. A clock-only partial request is
reusable only while current clock capability has the same boot identity and the
stored observation remains within the configured age and error bounds.
After a definitive result, the machine-local router must not issue another
renewal for that exact process identity before the returned cadence is due.

This renewal is the sole narrow exception to ordinary Task observation-index
publication. It may write Task truth directly only when a structural guard proves
that the mutation changes exactly `meta.revision`, `meta.updated_at`, and the
active claim's lease expiry and clock-evidence fields. Those fields are excluded
from every Task observation membership and page payload. Any other Task change
must use the normal dirty/revision/publication transaction.

If a crash leaves only the first write complete, no reader may infer new execution
authority from the second record. `doctor` reconciles the lagging record from the
authoritative token and immutable evidence.

## 9. Machine-Local Runtime Contracts

### 9.1 Local Directory Layout

```text
<local-runtime-root>/
  agent/
    state.json
    agent.pid
  diagnostics/
    metadata.json
    last-exit.json
    instances/
      <agent-instance-id>.json
  reservations/
    provisional/
      <reservation-id>.json
    active/
      <reservation-id>.json
    released/
      <reservation-id>.json
  processes/
    <attempt-id>.json
  wrappers/
    <attempt-id>/
  locks/
    gpu-reservations.lock
```

### 9.2 GPU Reservation Record

Required shape:

```yaml
reservation:
  reservation_id: str
  acquisition_id: str
  project_id: str | null
  group_name: str | null
  machine_name: str | null
  task_id: str
  attempt_id: str | null
  fencing_token: int | null
  gpu_ids: list[int]
  admission:
    worker_scheduling_role: primary | borrow | null
    gpu_limit_gpus: int | null
    group_worker_set_epoch: int | null
    worker_state_epoch: int | null
  state: provisional | active | released
  created_at: str
  expires_at: str
  released_at: str | null
  release_reason: str | null
```

Rules:

- allocation is serialized by the local GPU reservation lock
- provisional reservations have a short TTL
- grouped reservations retain Group identity even when initially admitted as primary, so a later
  primary-to-borrow role change observes their GPU usage
- attaching to an authoritative Attempt records Attempt ID and fencing token
- active reservations remain until terminal process reconciliation or verified cleanup
- releasing an already released reservation succeeds idempotently
- `unreserved` means visible GPU capacity not reserved by qexp, not physically idle GPUs

#### Machine GPU policy record and admission fence

The MachineRuntime stores its permanent local GPU admission policy at:

```text
<machine-runtime-root>/gpu-policy.json
```

The version-1 record contains `schema_version`, monotonic `revision`, `mode` (`auto` or
`explicit`), sorted unique nonnegative `configured_gpu_ids` for explicit mode, and `updated_at`.
Reset persists an auto-mode revision with null configured IDs, so compare-and-swap revisions remain
monotonic while environment or discovery fallback is active. Writes use atomic replacement while
holding `gpu-reservations.lock`. Strict readers reject malformed or unsupported records and fail
closed for new GPU admission; they never reinterpret a bad explicit policy as automatic discovery.

The effective source precedence is persisted explicit policy, the agent process's nonempty
`QEXP_VISIBLE_GPUS`, then raw local discovery. Raw discovery does not consult the environment
allowlist. A configured source admits only its intersection with a successful discovery result.
Invalid environment policy or unavailable discovery leaves GPU admission unavailable while CPU
admission, supervision, terminal reconciliation, and repair observation continue.

Candidate selection is advisory. Every provisional GPU reservation holds `gpu-reservations.lock`,
rereads the current local policy, resolves it against the raw discovery and inherited-environment
observation obtained before locking, and rejects requested IDs outside the resulting visible set
before writing. Discovery, PyTorch import, and shared Project I/O never occur under this lock. The
policy write and this reservation check are the linearization points: after a successful removal,
no later-linearized reservation contains the removed GPU. Earlier provisional and active
reservations remain valid and continue through their normal attachment, recovery, and release
protocols.

Machine GPU snapshots add policy revision, mode and source, configured and discovered IDs,
discovery and visibility status, draining IDs, and bounded warnings. Existing
`visible_gpu_ids`, `reserved_gpu_ids`, and `free_gpu_ids` retain their meanings. These snapshots
remain advisory and cannot authorize admission.

Terminal Task cleanup uses `operations/cleanup/<task-id>.json` as authoritative coordination
truth. The Task record also carries `control.cleanup_operation_id` and
`control.cleanup_state`; submission, retry, claim, launch authorization, cancel, and offer must
reject any Task with cleanup intent or a cleanup tombstone. Task IDs are permanently reserved
by cleanup tombstones and cannot be submitted again.

The cleanup operation freezes `required_machines` to the Task placement/home machines, all
historical Attempt machines, and the machine that prepared cleanup. It progresses from `preparing`
to `waiting_ack` and records a per-machine acknowledgement after that machine has removed matching
active or provisional reservations, exited process manifests, and logs—or after a peer waiver is
recorded inside `acknowledgements[<machine>]`. To preserve L1 mixed-version compatibility and
responsibility-ledger tombstone proofs, waivers never remove machines from `required_machines`;
instead `acknowledgements[<machine>]` records a non-empty UTC `acknowledged_at`, `removed: []`,
`waived: true`, `waived_reason` (`machine_retired`, `machine_superseded`, or
`operator_waived_unregistered_machine`), `waived_by_machine`, and additive registration provenance
(`retired_at` and `retired_generation` for `machine_retired`; `superseded_at`,
`superseded_by_machine`, `superseded_generation`, or `superseded_by_generation` when present for
`machine_superseded`). Automatic peer waivers are evaluated lock-free via
`read_registration_document` during cleanup preparation, `waiting_ack` reconciliation, and
finalization (`pending_machines` is recomputed from `required_machines - acknowledgements` rather
than trusted as an immutable cache); `eligible`, `expired`, missing, or corrupt registrations and
the local machine fail closed. Guarded unregistered-machine waivers validate absence of
`registration.json`, absence of a name reservation, and zero unresolved shared Task/Attempt
ownership before cleanup, and re-verify `read_registration_document is None` lock-free under the
Task lock before writing `acknowledgements[<machine>]`. Shared Task and Attempt truth is deleted
only after all required machines have entries in `acknowledgements`; the operation then becomes
`completed`. Agent and doctor reconciliation are idempotent and resume interrupted local cleanup,
peer-waiver resolution, or shared finalization. A live or unverifiable local process prevents
acknowledgement.
Acknowledgement updates, cleanup startup, and final shared deletion acquire
`Schema -> Group -> Task` for grouped Tasks or `Schema -> Task` for ungrouped Tasks. These
schema-lock sections ensure cleanup tombstone creation and Task truth deletion cannot interleave
with submission staging, while the Group lock prevents grouped Task deletion from racing Group
control enumeration.
All writes to `operations/cleanup/<task-id>.json` are serialized by the Task lock for the same
`task_id`; the operation revision is not an independent compare-and-swap authority.

### 9.3 Local Process Manifest

Before or immediately after process creation, the owning agent persists:

```yaml
process:
  attempt_id: str
  task_id: str
  fencing_token: int
  wrapper_pid: int
  wrapper_start_time_ticks: int
  process_group_id: int
  process_group_start_time_ticks: int
  gpu_ids: list[int]
  command: list[str]
  working_directory: str
  created_at: str
  observed_state: starting | running | exited | missing | quarantined
  supervisor: runner | agent
  exit_code: int | null
  signal: int | null
```

This manifest is machine-local recovery evidence. PID identity requires both the PID and
the Linux `/proc/<pid>/stat` start-time ticks to match. It does not supersede the shared
Task fencing token.

Before `Popen`, the runner writes an immutable `launch-intents/<attempt-id>.json` containing
the Attempt/token, wrapper PID/start-time, GPU assignment, command and lease expiry. On Linux,
the runner starts a private-session guardian, which owns the training process group and receives
a parent-death notification if the runner dies. The guardian then sends `SIGKILL` to its entire
process group, covering the training leader and descendants that remain in that group. The immutable
`process-registrations/<attempt-id>.json` is still written immediately after creation. If an
agent recovers an intent whose wrapper identity is absent but which has no registration, it
materializes only a `launch_unverifiable` manifest, retains the reservation, and records a
local diagnostic. It must not automatically release, recover, retry, or signal that Attempt.
Programs that explicitly leave the guardian process group (`setsid()` / `setpgid()`) are outside
this guarantee and require cgroup-level containment to govern.

The agent directly creates the runner with its current environment and the configured project
working directory, without routing runner startup through a shell.
Runner bootstrap output is appended to the Attempt log. The project launch-handoff policy supplies a
finite 1-to-300-second observation budget, defaulting to 10 seconds, which is frozen for each
initiated runner. The machine agent retains each unconfirmed handoff in process-local state and
polls it across bounded dispatch cycles; it never sleeps for this budget while holding scheduler
authority. The reservation remains occupied, starting recovery excludes the pending Attempt, and
the agent wake-up deadline is no later than the earliest pending handoff deadline. On agent restart,
ordinary starting recovery may replay the launch, while the immutable launch-intent publication
fence prevents two runners from accepting the same authorization. On expiry, the owner rechecks
local evidence under the launch authority fence.
It may commit an unstarted failure, release capacity, and clean the exact launch container only
when no launch intent, process registration, process manifest, or exit observation exists. If
evidence exists or cannot be verified, recovery retains authority and capacity for that Attempt.

Reconciliation distinguishes three outcomes:

- matching identity with a live process permits Recovery CAS
- matching historical identity with a confirmed absent process permits recovery-finalize
- mismatched or unverifiable identity remains blocked and retains its reservation

### 9.4 Machine-Managed Local Identity and Authority

For a machine-managed binding, the reservation and every local execution artifact are namespaced
by stable project ID. Its authoritative local association is the composite
`(project_id, task_id, attempt_id)` and also records canonical shared root and project-local
machine name for validation and diagnostics. Project-local `task_id` or `attempt_id` alone must
never identify a machine-managed reservation, process manifest, launch intent, registration,
observation, wrapper, termination decision, or recovery operation.

The machine scheduler lock is independent of project ID and is held continuously from local
recovery through claim scanning, supervision, and final resource writes. Lock contention fails
before a second agent reserves a GPU or creates a process.

Disable commits only `enabled = false` under the registry lock. Subsequent global-agent cycles
exclude that binding from new candidate scans. Disabled bindings continue reconciliation and
terminal publication while blockers exist; removal remains rejected until those blockers are gone.

Before dispatching an enabled or draining binding, the machine agent performs that project's
durable maintenance: event and claim-archive convergence, cleanup and availability-operation
reconciliation, elapsed-offer evaluation, and reservation reconciliation. Because reservations
are machine-wide, reservation reconciliation filters by the binding's stable project ID before
reading project Task or Attempt truth; it must never release another registered project's
reservation.

Registry, cursor, and PID state may be rebuilt; unresolved execution evidence is not a disposable
cache. Whole-runtime loss may destroy the only durable exit and accounting evidence.
Loss of its registry, cursor, PID, reservation, or process
records neither changes project truth nor proves an old process stopped. A replacement runtime
requires explicit re-registration and may schedule queued work, but it does not recover or write
a terminal outcome for executions evidenced only by the lost runtime. Durable post-authorization
ownership and fencing retain the Attempt and reservation without automatic replacement; explicit
supersession is required to queue a successor while the old execution remains uncertain.

### 9.5 Explicit Legacy Project Migration

An existing Project without the global-agent machine-record marker is migrated only by explicit
`qexp admin migrate agent --project PATH --machine NAME`. On the released 1.3.35 bridge this operation verifies the old PID
through Linux process identity and its configured project arguments before signalling it. Process
exit is checked against the same PID start identity so PID reuse cannot delay the handoff.
Reservation transfer holds both the legacy and unified reservation locks while it re-reads,
validates, writes, and removes records.
After the old agent stops, the bridge moves its local evidence into the machine runtime.
It enables the binding before recording the final `active` migration state. The bridge also
handles late registration, observation, launch-intent, and event records from pre-migration
runners. Complete their reconciliation on 1.3.35 before switching to 1.4.0. The new release
continues capture and cleanup of durable retained source evidence and ledger records.
Migration progress and the operator-controlled binding state are independent: retrying an
`active` migration never re-enables a disabled binding. The operation never automatically
discovers, stops, or registers sibling projects.

### Ready-scan scheduling slices

Project I/O dispatch, primary demand and idle/quiescence probes check the soft
deadline at resumable boundaries. A bounded lookup can finish after 50 ms.
Classification and the first dependency edge can use the rest of that step.
Further edges, slots and partitions yield at checked positions under the same
record and operation caps. Cursor loading and final watermark reads contribute
to elapsed time. Dispatch conditionally commits progress. A primary lookup
resumes after the last examined slot, and borrow admission and quiescence
require final verification of both route revisions. Recovery's one-shot
emptiness check retains its independent deadline.

Ordinary ranked dispatch (50 ms) and primary, idle and quiescence probes (500 ms)
admit work before configuration reads. An expired soft deadline permits the first
bounded resumable unit to finish, including an indivisible dependency lookup and
cleanup check. The ordinary limits of 64 records and 256 charged operations still
apply, as do tighter caller limits. A yield cannot authorize a claim, Borrow or
idle admission. The separate cross-Project primary proof verifier keeps its
existing bounded sequence of verification slices within one request.

For ranked scans, `shared` denotes the shared Project index. A partition tagged
`ranked` identifies the lane, phase and a digest of logical position and validity
evidence across merged owners. Elapsed time, costs and disposable caches do not
identify the position. This diagnostic never authorizes scheduling.

**Compatibility level L1 (machine rolling).** A worker can attach an optional
typed `scan_yield` to the machine-local Project I/O result envelope. Its
scheduling evidence retains the existing closed schema. The executor requests
this field by passing its request ID in the worker environment. Workers started
by earlier executors emit the original envelope. The consuming executor
accepts results with the field absent, including archived results. Each machine
restarts its agent on upgrade. Running Attempts, shared records, claim fences
and reservation ownership keep their existing lifecycle.

The agent counts consecutive budget yields for each Project, operation, lane
and role. The location includes the route, source revision, scan stage, last
examined slot, route completion and dependency progress. On the third yield at
one location it logs `ready_scan_stalled` with elapsed milliseconds and charged
operations. Warnings repeat at most once per minute per service. Progress or
completion clears the active observation. Agent status publishes the active
locations, and `qexp ps` shows the matching scheduling stage for a Project with
queued Tasks and free capacity in the affected lane.

### 9.6 MachineRuntime scheduler diagnostic store

Scheduler diagnostics use the existing MachineRuntime lock and same-filesystem
durable atomic-JSON replacement contract. The container filesystem is not assumed
to be a private physical disk; this format adds no filesystem guarantee beyond
the MachineRuntime contract already required by qexp. SQLite, shared-database
coordination, dual writes, and Project-root diagnostic copies are not used.

The version-1 layout is:

```text
<MachineRuntime>/diagnostics/scheduler-v1/
  metadata.json
  summary.json
  active/<identity-digest>.json
  decisions/<decision-key-digest>.json
  history/index.json
  history/segments/<first-seq>-<last-seq>.json
  pending/<transition-id>.json
```

One writer serializes publication with
`locks/scheduler-diagnostics.lock` and never holds that lock while acquiring a
Project truth lock. Active/decision records, metadata, summary, and the history
index use durable atomic replace. History segments are immutable and become
committed only when the atomic index references them. Digests select paths only;
records validate the complete canonical identity. `summary.json` materializes
status data, so status never enumerates active or decision directories.

Each envelope has `diagnostics.schema_version=1`. New records contain only typed,
allowlisted identifiers and facts, allowlisted exception type, numeric errno, and
numeric JSON location. They never persist a rendered reason, traceback, raw
exception message, path, command, environment value, or hash of a new unknown
error. Sanitization failure becomes a constant unavailable summary. The existing
bounded `degraded_reasons` digest rendering remains unchanged and is not imported
into this store.

Canonical finding identity begins with `(producer, reason_code, component,
stage, check, scope_type)` and adds the producer's exact runtime/binding,
work/build, Task generation, lane, route, or wake fence. Applicable keys are
required; incomplete input remains `identity_incomplete`. A recurrence after
resolution starts a new episode. Resolution names the identity, episode, captured
observation revision, and covered source revision; stale success cannot clear a
new observation or replacement generation.

Resolution is fail-closed across files: publish a bounded pending transition,
publish and index immutable history, remove only the matching active revision,
refresh summary/metadata, then delete pending last. A pre-commit crash leaves the
finding active; a post-history crash may show both records and incomplete
coverage until bounded recovery validates and finishes the transition. If
history capacity is unavailable, retain active evidence and incomplete coverage.

Agent turnover uses the same exact-revision history transition, with additive
history disposition `superseded`. Eligibility requires a validated current agent
instance and a known instance-scoped heartbeat or snapshot finding for the same
MachineRuntime. Records that outlive the agent require their own producer evidence.
The maintenance writer reuses the diagnostic lock, limits automatic work to four
retirements per turn, and can rewrite a valid history index larger than the
ordinary publication byte budget. A maintenance transition admits up to 512 KiB
and 16 writes or unlinks. Live and peak store limits still apply. Pending indexed
transitions are replayed before advancing, with exact active revision checks.

Manual apply copies the capped store to a private sibling
`diagnostics/scheduler-v1-backup-<id>/`, verifies its contents, and durably
publishes it before any live mutation. It rechecks agent ownership after the
backup and during repair. For a process status larger than 64 KiB, the status
publisher writes a bounded ownership projection in `agent/status-identity.json`.
Repair checks its status-file witness, runtime, PID and process start ticks.
Replacing the status file invalidates the previous projection. Interrupted apply
can be retried against the current store. An unverified backup leaves live evidence intact. The operation does not
acquire Project truth locks or change any execution ownership or recovery ledger.

The machine-scoped progress report is bounded and stored separately at
`agent/scheduler-recovery.json`. Its owner is the current runtime and agent
instance. It records retirement progress and a next check time when the retry is
scheduled. The accepted snapshot publisher records the last success for an exact
binding in that binding's local `snapshot-observation.json`. Project status reads
only its selected receipt and verifies the runtime, registration generation, and
agent instance. A complete producer checkpoint in the binding’s local
`snapshot-coverage.json` identifies the covered registration and the accepted
snapshot it follows. A bounded rotating window writes these receipts after the
complete cycle has committed. A fresh checkpoint for the selected
registration is required after retirement. Reusing a cached probe preserves its
original observation time for each binding. Verification also requires a currently
available summary with complete coverage for the selected binding. A later
overflow omission needs new observations before selected status can report complete coverage. The machine-wide
overflow marker remains visible in machine diagnostics.

Machine-wide hard limits are 4 KiB per finding/decision, 256 active findings or
1 MiB, 1,024 resolved entries or 4 MiB or 30 days, 64 decision samples or
256 KiB, 64 KiB per immutable history segment, 8 MiB live store, and 9 MiB
physical peak including atomic temporaries. One coalesced batch is admitted per
5 seconds, with at most 64 KiB newly encoded data, 16 storage operations, and
10 ms cooperative admission work. Active overflow reserves an incomplete marker
and cannot clear until each omitted producer scope is reconciled through its
captured watermark. History evicts oldest complete segments and never treats
eviction as resolution.

After startup recovery the machine-local maintenance thread packs consecutive
history records into immutable segments of up to 16 entries and 64 KiB. Each
maintenance turn takes the nonblocking writer lock and combines at most eight
source segments from one completed sequence window. History indexes require
`layout_version: 2`. Restarted maintenance resumes from the durable index and pending record. A pending compaction
records the source ranges and a digest of the combined contents. The atomic
history index replacement commits the new layout. Recovery validates the
indexed contents and makes the index durable before deleting the redundant
files. Live and physical admission includes the pending record, the combined
segment, the old index and its replacement temporary. A constrained store
keeps its existing layout. Retention uses the oldest resolution in each
segment for age eviction and counts every evicted entry.

The scheduler diagnostics counters `project_io.start.popen.calls`,
`project_io.start.tick_retry.calls` and `project_io.start.tick_retries`
count child spawn attempts, starts entering the retry loop and subsequent
start-clock probes. The corresponding `project_io.start.popen` and
`project_io.start.tick_retry` timings expose total and maximum nanoseconds.
These startup metrics accumulate over the executor instance, including
dispatch turns between diagnostic publications.

An active query holds the shared diagnostic lock, examines at most 256 records /
1 MiB plus metadata, and returns at most 128 KiB. History reads at most four
files / 512 KiB and returns at most 128 KiB including envelope and cursor. Its
versioned cursor is at most 1 KiB and contains store epoch, exact Project filter,
captured maximum sequence, and last examined sequence. Appends beyond the maximum
do not affect the traversal. Epoch replacement or eviction of a required range
expires the cursor explicitly. Output-budget omission never advances past the
omitted matching entry; filtering may advance only past examined nonmatches.

`scheduler_diagnostics` summaries use `schema_version`, `status`, `coverage`,
`observed_at`, `snapshot_revision`, `truncated`, and `reason`. Project status may
include at most eight selected-binding findings/samples within the existing 32
reads / 256 KiB per record / 2 MiB total budget. Agent status uses at most four
reads / 512 KiB and includes at most sixteen machine samples. Diagnostic reads
never open historical Project truth, create a scheduling obligation, or change a
command's otherwise successful exit status.

The active command's JSON object has exactly these required top-level fields;
scope-specific aggregate and item objects may add documented fields:

```text
schema_version: 1
action: diagnostics_active
machine_runtime_root: string
project_id: string | null
coverage: complete | incomplete | unknown
observed_at: RFC-3339 timestamp | null
snapshot_revision: nonnegative integer | null
total: nonnegative integer | null
aggregates: object
items: list
truncated: boolean
reason: stable reason code | null
```

The history object retains the common identity, coverage, items, truncation, and
reason fields, sets `action=diagnostics_history`, omits `total` and `aggregates`,
and requires:

```text
captured_at: RFC-3339 timestamp | null
captured_max_sequence: nonnegative integer | null
end_of_capture: boolean
next_cursor: opaque string | null
retention: object
```

Every persisted object has a top-level `diagnostics` object containing
`schema_version=1`, a record `kind`, the store `epoch`, and kind-specific data.
Metadata owns the monotonically increasing `snapshot_revision`, next history
sequence, coverage/reason, overflow and eviction counters, and retained sequence
window. Active records own canonical identity, episode, severity, first/last
observation times, saturating observation count, source revision evidence, and
sanitized details. Decision records own canonical decision identity, observation
time, lane/route, outcome, capacity context, blocker identities, coverage, and
sanitized details. Summary owns the bounded status projections and aggregates.
History segments own a contiguous ordered list of resolved entries; the index
owns ordered segment names and their first/last sequence and byte count.

Enablement and borrow observations use this store only as derived evidence:

- an admission decision blocked by unresolved enabled primary demand uses
  `reason_code=borrow_blocked_unresolved_primary`, the resource lane, known
  blocking Project ID, probe scope/revision, and coverage; its identity includes
  runtime identity, binding generation, lane, and observation revision;
- registry/inventory disagreement uses `producer=enablement_reconciliation` and
  `reason_code=enablement_mirror_diverged`;
- a committed registry value whose inventory mirror cannot be durably published
  uses the same producer and `reason_code=inventory_mirror_incomplete`;
- malformed, unreadable, unsupported, or publication-unknown registry state uses
  that producer and `reason_code=registry_enablement_unknown`.

Reconciliation finding identity includes runtime identity/generation, Project
ID, registration generation, and observed registry revision. It resolves only
after an exact current reread and durable matching mirror publication; a newer
registry revision begins fresh reconciliation. Unknown registry state resolves
only after a validated registry reread establishes authority. Repeated mirror
failure coalesces into one episode. Recovery progress is one of `detected`,
`mirror_write_pending`, `converged`, or `blocked`. Persisted detail is limited to
the scheduler diagnostic allowlist: identifiers, enums, revisions, booleans,
durations, saturating counts, coverage, and timestamps. Explicit operator
enable/disable is a bounded latest decision, not a fault or audit stream.

Cursor decoding and all filters are validated before store I/O. The cursor's
resume position is the last examined sequence: it equals the last returned
sequence when every examined entry matches, and may advance across examined
nonmatching entries. It never advances across a matching entry withheld by the
output budget. A supplied Project filter must equal the cursor filter; omitting
it reuses the cursor filter.

### 9.7 Project I/O isolation executor

The controller owns local policy, processes, capacity, readiness, and result application. Typed
Project handlers own shared transactions and their existing recovery evidence. The executor owns
transport persistence, subprocess limits, epochs, and exit verification, not Task/Attempt business
decisions. Extract shared-only operations from mixed services rather than giving a worker the old
supervisor's local capacity/process authority. The machine agent has one production orchestration
route; executor absence must not silently select a synchronous shared-I/O fallback.

The agent retains the lifetime scheduler-ownership lock that excludes a second local agent. That
lock is an ownership fence, not a Project-work critical section: the controller never synchronously
waits for a Project worker while holding a transient scheduler-operation, migration, lifecycle,
inventory, registry, GPU-reservation, or CPU-reservation lock, and a worker never acquires the
lifetime ownership lock. The controller does not perform the isolated shared Project operation on a
worker's behalf. Startup/binding validation, scheduling observation and mutation, reservation
reconciliation, maintenance/recovery, authority/supervision, and shared snapshot or acknowledgement
publication use typed isolated requests. Local hardware discovery, registry and policy reads,
process-table inspection, resource-offer allocation, result consumption, diagnostics, and worker
lifecycle remain in the controller. Launch retains its asynchronous handoff; any shared Project
validation before launch is isolated.

During the L1 machine rolling upgrade, an outgoing daemon can still start a
newly installed worker for `idle_job_probe` or `idle_decision_guard`. Retain
the operation identities, request validation, probe handler and guard protocol
(including the synthetic `@idle-decision` identity and digest) for this overlap.
Only a live session can supply guard evidence to the outgoing daemon. A stored
result cannot authorize launch. For the outgoing daemon, the guard binds the
enabled roster to an exact registry revision, runtime and executor epoch.
It yields to training within the four worker slots and exits on disconnect
or after 15 seconds without a check. Only the verified response timestamp
for this request and active epoch informs the 10-second overdue assessment.
Missing diagnostics grant no extra time. Current daemons issue neither request.
Ordinary epoch reconciliation retains live or unverifiable workers and retries
after verified exit. Archive processless prior-epoch read-only requests as
stale, replaying an existing archive after interruption before unlink.
See the [compatibility registry](../compatibility-registry.toml) for retirement.

Each request runs in a persistent pooled worker via `python -m qqtools.plugins.qexp.agent.project_io_worker --pool-fd ... --slot-fd ...`.
This module name is stable across package upgrades so the outgoing agent can publish its final
Project snapshots using the newly installed worker. The agent never forks
its multithreaded controller and does not use a thread pool for this boundary. The controller:

1. captures the exact binding and source identities and, when required, persists one provisional
   CPU/GPU offer under short machine-local locks;
2. durably prepares one typed request, releases every transient machine-local critical-section lock,
   then starts or non-blockingly observes its worker while retaining lifetime agent ownership;
3. consumes a result only after revalidating every request, runtime, epoch, binding, source, and
   offer fence; and
4. performs only bounded machine-local effects during consumption, scheduling any later Project
   work as a new request.

The worker validates its immutable request and canonical Project root, performs only the named
operation using existing Project transactions, checks its executor epoch immediately before every
independent shared mutation, atomically publishes one bounded result, and exits. This protocol is a
closed set of typed operations, not a generic RPC or Python-call interface. Requests and results
must not contain commands, environment values, credentials, or unbounded Project records.

All services use one local, work-conserving request arbiter. Rotate grant opportunities through
`authority, primary, authority, background`, skipping empty or binding-blocked classes. Within a
class rotate eligible bindings, moving a granted binding behind existing peers and appending new
bindings behind them. Within a binding, resumable work cursors cover Attempts, resource lanes, and
background families; repeated arrivals must not reset older work's position. Order the current
finite set of due authority work by its existing safe deadlines without allowing new arrivals to
continually displace already due work. Registration, readiness, or recovery prerequisites inherit
the requesting service class. Skipped opportunities are immediately available to another eligible
class; this is not permanent process-slot partitioning or a separate pool per service.

Machine snapshot intents remain background work and carry a local admission deadline two
heartbeat intervals after their first deferred intent. Repeated offers retain that deadline.
A due snapshot may receive one extra grant when no finite authority-deadline burst or critical
claim/launch continuation is preferred. The override rotates background owners but preserves the
ordinary weighted class cursor; another ordinary grant must occur before the next override.
Within a binding, the existing urgent-family guard preserves the ordinary background cursor and
requires another family opportunity between repeated snapshot preferences. These bounds prevent
continuously due snapshots from excluding renewal, scheduling, or maintenance work. Capacity,
per-binding serialization, retry backoff, and the three-heartbeat stale diagnostic remain unchanged;
a scheduling deadline grants no authority and cannot guarantee freshness under blocked I/O or overload.

The `primary` service-class name covers scheduling requests, including eligible borrow work.
It is an arbiter weight, not an admission role or permission to borrow. Existing machine-wide
primary-demand proofs, lane policy, revision fences, and conservative unknown-demand handling
still determine borrow eligibility before submission and at claim. A primary-class grant cannot
override those rules or preempt an existing borrow Attempt.

A definitive rejected claim releases its matching provisional offer. If rejection
reports changed ready, Task, Group, or admission-role evidence, it retains the
observed dispatch cursor instead of committing the position after the candidate.
A fresh observation must classify the current candidate before it can be skipped;
revision churn must not strand an otherwise eligible queued Task behind a cursor.
The existing exact cursor comparison still prevents overwriting another advance.

If a binding needs validation again while a definitive launch-authorization
result awaits consumption, including after another Project changes the registry
revision, retire that transient request only after exact worker absence. Keep the shared launch identity and active reservation, validate the
binding, and replay authorization for the same claim before launching. The old
request must not occupy the sole owner slot needed by its own validation;
ambiguous results and live or unverified workers remain retained.

Isolated borrow admission uses a dedicated primary probe, never exhaustion of the
ordinary dispatch cursor. Its bounded slices retain the existing primary route
baseline, completion state, and dependency recheck positions (or, on `ranked-queue-v1`
Projects, the versioned `ready_v3` continuation state and slice-persisted
`min_aggregation_needed`). A complete scan requires unchanged primary lane watermarks,
including a final revalidation of both routes (or bounded `ready_v3` emptiness witness
revalidation on `ranked-queue-v1` Projects). On legacy `cursor_v1` Projects, resource
aggregation remains demand; on `ranked-queue-v1` Projects, un-gathered wide Primary Tasks
return `"skip"` and accumulate `min_aggregation_needed` on both GPU and CPU lanes without
blocking borrow (Invariant 2), whereas an actively gathered GPU Primary Task on its target
Machine returns `waiting_for_aggregation` (`active_gather_target`) to block `borrow`
locally while non-target Machines exclude it (`gather_non_target`). Structurally impossible work uses the existing
primary-candidate policy. Every enabled exact binding must
contribute a successful verification to the same admission round. Missing,
changed, unvalidated, dormant, or upgrade-blocked participants deny admission.
The controller binds that round to its registry revision, executor epoch and
local capacity snapshot. Only its current one-turn capability may create a
borrow offer; a GPU or CPU offer durably records `admission.admitted_as_borrow`.
Resource-offer allocation is a bounded machine-local result effect: a current
capability may allocate one provisional offer before the arbiter selects its
shared claim request. The capability expires at turn end; it is not needed again
to submit that exact already-allocated offer. The controller retains at most four
pending offer preparations, with at most one per binding. Every new shared claim
request still passes the common arbiter and executor capacity/fences. If a
capability creates no offer, discovery progress may remain but every participant
must contribute fresh verification before another capability is issued.
Restart discards pending preparation payloads. An exact provisional offer with
no request, process, or result evidence can be released under the executor's
publication lock; any existing or invalid transport evidence prevents that
release and retains the existing ambiguous-claim reconciliation path.
Restart discards incomplete probe rounds and obtains fresh evidence. It retains
already-created or ambiguous offers under the existing reconciliation rules.
`scheduler_primary_probe` is a read-only typed operation with a closed
continuation for the two primary routes, a scan/verify phase, round identity,
capacity digest, lane capacity and per-Group GPU usage. It does not read or
commit the ordinary dispatch cursor, reserve resources, or acquire process
authority. Only an exact completed result with both unchanged primary route
watermarks contributes absence evidence. Invalidated read-only requests may be
reclaimed only after exact worker absence; an overdue or unverified worker
continues to occupy its slot. Registry and local reservation identity are
checked again before the single borrow reservation is created.

`upgrade_service` performs shared journal discovery and a bounded window of
migration phase slices through background admission. The window starts its
monotonic clock before discovery and permits at most eight `advance()` calls
and two seconds before starting another slice. An eligible first slice still
runs when discovery exhausts the window; a slow slice may finish after the
deadline. Each call independently acquires and releases upgrade exclusion and
retains the phase's existing locks, resource budgets and journal commit.

Continuation requires this invocation's committed meaningful progress, the same
migration and phase, runnable state and no future retry or probe deadline.
After reacquiring upgrade exclusion, the coordinator refreshes the journal and
rechecks that identity, state, pause intent and both deadlines before phase work.
Contention, missing progress evidence, failure, pause, waiting, repair or an
identity change ends the window. Dependency rebuild progress uses positive
processed rebuild work items (bounded edge windows or empty records); charged
records, revision changes and progress
observed from a peer cannot justify continuation. Manual `advance()` retains
its single-slice behavior without the optional continuation guard. Binding and
epoch fences remain active for every shared mutation. After a window the slot
returns to ordinary background admission, whose equal-priority Project rotation
gives an eligible waiting peer a turn before renewal. Its closed result contains
only state, pending/runnable flags, admission and idle blockers, and the next
probe timestamp. MachineRuntime applies those summaries for the exact binding,
registry revision, and executor epoch; it does not run shared discovery inline
or start a separate upgrade thread. Unobserved or failed Projects block their
own admission without withholding healthy peers. Worker absence after a possible
journal write remains ambiguous until a fenced retry resumes the durable shared
journal. Restart rebuilds disposable summaries; neither result archival nor a
local summary is migration-completion authority.

`submission_control_service` advances one existing shared Submission proof-repair
or bootstrap slice through the background class. Its closed continuation carries
only the pending/bootstrap lane choice, a disposable directory cookie/inode, and
sweep progress. Parser checkpoints, source revision witnesses, receipts and the
bootstrap cursor remain in the shared Project journal; no source payload or
parser buffer crosses the transport or becomes MachineRuntime truth. Each slice
closes its descriptors. Busy or invalid pending entries do not prevent visiting
other entries, and directory changes cannot produce a false idle acknowledgement.
The controller applies exact results to the local `submission` service lane and
does not start the former shared-I/O maintenance thread. Possible partial writes
remain `outcome_unknown` until worker absence permits a journal-backed retry;
restarting loses only disposable traversal progress, never the canonical proof.

`progress_projection` observes or publishes exactly one captured v3 producer
context through common background admission. Context discovery, payload sampling,
local accepted observations, diagnostics, retirement, and cadence remain in the
MachineRuntime coordinator; it never resolves shared identity inline. At most 64
Project projector owners are retained, directory streams close on each bounded
capture, and only local producer evidence creates shared work. The worker reads
local frozen context without machine guards and does not write local progress
state. It revalidates registration, Task/Attempt/process identity, context and
executor epoch before the atomic shared replacement under the existing progress
cleanup lock. The closed result names only state, exact identity and the bounded
snapshot. Only consumption of the exact published projection advances the local
shared-write cadence. An absent worker after possible publication is unknown;
exact replay is idempotent, and an older sequence cannot overwrite newer evidence.
Restart restores existing local/shared observations without changing either
persisted format or fabricating freshness. Disabled bindings may finish progress
for the same currently owned Attempt; this does not grant launch authority.
The former shared-I/O progress thread is not started.

Cold progress uses one finite two-request continuation. Its observation and, if
that observation produces a concrete projection, corresponding publish request
may take the next two background opportunities. The binding must then grant a
different ordinary background family before another progress continuation can
receive the preference. Continuously updating producers therefore cannot bypass
background-family rotation.

`legacy_capture_read` reads one evidence record already selected by the retained
capture's durable pending batch. Requests name the exact capture, backfill
revision, lane and relative record; they cannot supply an arbitrary source root.
The worker derives the source from fixed local capture metadata, verifies its
existing source hold, and rechecks the local batch, binding and executor epoch
after reading. Each source record is limited to 8 MiB. Results contain only the
source/lane/record and Task/Attempt locator, never command, environment or
credential payloads. Changed capture returns non-authorizing stale evidence;
missing, malformed or inaccessible retained evidence fails closed. The worker
does not acquire MachineRuntime guards or mutate the target ledger. Exact local
consumption applies the locator without reopening the source and remains
idempotent. This read alone proves neither capture completion nor source release,
cleanup permission, launch authority or supervision readiness.

`legacy_capture_scan` discovers at most 64 source directory names for the exact
unfinished capture lane, through the same background arbiter. It derives source
ownership from fixed local metadata and verifies retention before and after
enumeration. The request cursor must equal the existing local checkpoint; a
caller cannot supply an arbitrary source or skip unvisited evidence. Closed
results contain only relative paths, work counts, EOF and a directory cursor.
Directory identities fence cursor reuse; replacement returns stale rather than
certifying an empty lane. Every directory stream closes within its bounded visit.
Local consumption first journals the returned pending batch and continuation in
the existing capture-backfill record. Subsequent reads use `legacy_capture_read`;
only idempotent local locator application removes a pending record. Crashes before
journaling repeat discovery, while crashes after ledger publication replay the
same pending identity. No progress depends on a worker's in-memory iterator, and
neither EOF nor an archived transport result alone certifies capture completion.

`recovery_source_hold` establishes or replays the existing source hold for one
exact pending target capture through common background admission. Its request
names only the capture and machine; the source is derived from local capture and
the binding's completed migration record. The worker rechecks those records,
registration and executor epoch before every source write/durability barrier and
after the transaction. It owns source parent exclusion only, never MachineRuntime
guards or target ledger mutation. Its exact retained-hold result is consumed
locally before process observation. Lost or fenced results after possible source
effects are unknown, not absence; positive worker exit permits exact idempotent
replay. Missing holds after observation and conflicting source ownership remain
failures, not permission to create replacement coverage.
An unfinished capture from a prior registration generation may replay its exact
hold only for the same persistent binding owner. This does not admit source
reads under the old generation: the local owner must first publish fresh
admission and restart the process sweep. Foreign owners and malformed admission
records remain stale. Completed generations use the separate fenced generation
transition, never this unfinished-capture replay.

`recovery_admission` prepares the existing registration protocol and shared root
capability under shared registration ownership, through common background
admission. Requests contain only the machine name. The worker reads fixed local
migration/journal metadata without machine guards and defers unfinished migration.
When a durable registration rollback journal exists, the worker nonblockingly owns
the machine migration and registry exclusions, restores every captured shared
registration and machine record, advances the captured local registry, and durably
retires the journal before recovery preparation can continue. It revalidates the
executor epoch before every rollback or shared preparation effect. A lost epoch or
write failure after a possible rollback effect is `outcome_unknown`; the journal
remains the replay authority. A malformed journal is a retryable error and is never
discarded or treated as readiness.
The closed result distinguishes registration preparation from root fencing;
only both durable outcomes produce `ready`. Pending peers, busy schema or upgrade
ownership produce waiting, not fabricated readiness. This transaction has no
capture, process action, or target-ledger mutation. Local registry mutation occurs
only while replaying the existing CLI rollback journal; the worker returns
`waiting` afterward so the controller reloads the advanced registry before issuing
fresh recovery work.
The closed `superseded` outcome requires a valid shared registration showing
replacement ownership or explicit supersession under registration exclusion,
with current local binding and epoch checks. It settles only that binding's
enrollment obligation and grants no cleanup or execution authority. Missing,
expired, malformed or inaccessible registration is not supersession evidence.

The production recovery coordinator runs inside the dispatch admission turn;
there is no separate enrollment thread or enrollment-worker join. Initial root
recovery admission receives the first ordinary background-family opportunity,
not authority/deadline priority. A waiting admission still rotates through the
other eligible families. A completed `waiting` admission or Group-authority
result defers only that exact binding and operation for one second before a
fresh worker is eligible; productive local capture and healthy peers continue
without sharing that retry deadline. Retryable failures retain their separate
failure backoff. A transient unknown executor poll (including a busy worker lock)
does not prove an epoch change and must preserve pending retry deadlines; observed
registry or executor epoch changes still invalidate stale retry state. At most four
bindings advance local capture per turn,
with 64 process entries or evidence units per binding. The coordinator retains
at most 64 capture owners; unfinished process iterators cannot be evicted before
EOF. Existing target capture/backfill/generation records reconstruct evicted or
restarted owners. Source holds, discovery, record reads, generation phases, Group
activation and release all use common typed worker admission. Local application
rechecks scheduler authority, registry identity and pending registration rollback
before applying results; archived transport alone never certifies completion.

`recovery_group_authority` consumes the exact current binding's local capture
completion digest and activates the existing shared Group namespace transaction.
It holds shared registration ownership followed by nonblocking schema exclusion;
pending upgrades or ready-index rebuild defer activation. JSON publication,
directory moves and durability barriers revalidate ownership, local completion
and executor epoch. No target capture/ledger file is written by the worker.
Group activation does not require source responsibility retirement and does not
authorize source release. Interrupted activation replays the existing shared
Group authority journal; a possibly committed move cannot become an empty result.

`recovery_source_release` uses the existing target-local durable release receipt
and exact capture-completion digest. Local receipt preparation owns target
exclusion only and refuses to retire source ownership while ledger members remain.
The worker reads fixed local metadata without writes or machine guards, then owns
source-parent exclusion only to delete/replay the exact source hold. It rechecks
local receipt/completion and binding before every source effect and after the
transaction. Missing receipt, changed generation or wrong completion digest cannot
release retention. A conflicting hold fails closed; deletion followed by lost
result is unknown and may replay only after positive worker exit. Existing local
receipt and source-hold formats remain unchanged.

`recovery_capture_transition` separates re-registration's source and local
effects while retaining the existing generation-transition format. Its `retain`
phase establishes the existing `generation_pending` source hold before any local
completion can be cleared. Exact consumption authorizes the local transition
intent, completion/receipt retirement and one newer unfinished census revision.
Its `normalize` phase requires that durable local reset and restores the ordinary
pending source hold; only exact consumption permits local intent removal. Both
phases derive source ownership from local migration and capture metadata, recheck
binding/epoch and fail closed on phase/context changes. Worker effects never write
target metadata; local effects never probe the source. Crash recovery finishes the
exact retained transition before admitting a later registration generation.

`observation_service` advances one Task projection build or obsolete-generation
cleanup slice through the same background admission path. Its closed result is
only state, quiescence, and a bounded progress/idle/blocked/closed reason code.
Only exact active-idle evidence acknowledges the captured local `observation`
turn as quiescent. The global agent does not start a separate shared-I/O
observation thread. Build state and capture checkpoints retain their existing
shared format; restarting an isolated worker does not restart the build.
Cleanup retains no directory streams between slices: a descriptor-relative,
no-symlink walk of at most five levels deletes at most one obsolete file or
empty directory. Each deletion rechecks the executor/binding mutation fence
and the attached directory identities. Every descriptor closes before return.
An ambiguous partial write remains `outcome_unknown` until exact worker absence
permits a fenced retry against the shared projection state.

Terminal notification hooks resolve only the canonical private policy. Captured
Project identity avoids creating another MachineRuntime owner in isolated workers,
and the pre-delivery fence preserves exact terminal replay and stale-registration
suppression. Local aged-credential cleanup remains bounded and uses a nonblocking
policy lock.

Admission polling replays executor resolution archives at the turn opening and
before final grants. Intermediate polling still reconciles current workers and
reads a fresh epoch, hang envelope, and capacity under the existing executor
boundaries; it does not repeat archive replay or cache authority across the turn.
Within one locked admission call, the bounded request, process and result maps
include reconciled process states, synthesized worker-exit results and archive
removals. Status projection checks process identity again and the final epoch
read fences the returned evidence. Mutation paths retain their own reconciliation
and authority checks. Final grant
selection rechecks actual unresolved ownership after all producers have run.

Each grant covers one typed transaction-sized request. Subsequent requests re-enter the same fair
admission path. Completion wakes bounded local advancement without waiting an entire agent-loop
interval per step. At most 64 candidate intents are retained per pass; roster/work cursors must
revisit omitted work without an unbounded materialized queue. Existing backoff, enablement,
generation, and one-request-per-binding fences remain authoritative. Local process safety runs
independently of these grants; fairness is not proof that overload permits every renewal deadline.

Scheduler candidate evidence has its own bounded discovery rotation, separate
from the arbiter's grant roster. When all 64 retained candidate positions are
occupied, discovery replaces one rediscoverable cached result so an omitted
binding can be observed. A completed observation receives its same-turn claim
opportunity before another discovery rotation may replace it. Locally
unclaimable evidence is released back to discovery; the shared ready marker,
not the cache entry, remains authoritative. This rotation cannot grant claim or
borrow authority by itself.

A loss of local GPU or CPU launch capacity does not retain finished scheduler
observation requests. The controller reclaims exact completed observations even
when that lane cannot admit new work or the Project is temporarily excluded
from scheduling, including pending activation or validation. This frees the
Project owner for supervision and background services. Selection of one lane
must not erase another lane's retained candidate evidence. Reclamation grants
no claim or launch authority and
does not advance the shared ready cursor; later capacity rediscoveries use the
same durable position. Live, ambiguous, or identity-unverified workers retain
their transport ownership until the existing exact-exit rules permit consumption.

Latency accounting includes slot wait, all dependent worker invocations (including startup and
exit), result consumption, intervening grants, and successor wakeups. The
[product latency qualification](qexp_product_spec.md#blocking-project-io-isolation) requires both
primary claim/admission and applied renewal for one recovered healthy peer while two other bindings
remain blocked. Its baseline request chains are observation/local offer/shared claim/local
application and authority observation/shared renewal/local application. Additional requests or
background contention count toward the same measured budget. No global 15-second promise follows
from four worker slots or two-second individual requests. Multi-Project qualification must check
positive progress of every class and binding under finite competing demand and new arrivals,
including rosters larger than the 64-intent pass limit.

Result archival and local application are separate crash boundaries. Existing durable transaction
and recovery evidence must support idempotent exact-identity application or fresh reconciliation
after a crash between consumption and reservation, process-manifest, or cleanup effects. A consumed
transport result is not proof that those local effects completed. Cleanup that accesses legacy
shared sources remains isolated and must not execute under a local cleanup lock.

Terminal-publication workers run the existing idempotent lifecycle notification hook before
publishing their result, including on exact transaction replay. Delivery retains its existing
shared notification claim and best-effort, at-most-once semantics. The hook may use the existing
short local notification-policy and credential bookkeeping transactions, but no shared storage or
network access may occur while those local locks are held. This narrow bookkeeping exception
does not authorize local scheduling policy, capacity, process control, or successor work. Secrets
are resolved within the worker and never enter executor records. Executor and binding fences apply
before shared notification mutations and immediately before network delivery.
When exact terminal recovery outlives its registration or registry revision, it skips the obsolete
notification but still returns the proven terminal result so the old request can be resolved.

Claim admission is split across authorities. An observation result names the candidate,
Task/Group/registration revisions, resource requirement, and admission evidence. The controller
revalidates local policy and persists an exact provisional offer. A mutation request names that
offer while executing the existing fenced claim/Attempt transaction. The controller then consumes a
current result or rereads exact durable evidence to activate, compensate, or retain the offer.
Timeout, missing or malformed output, process disappearance, stale output, stop, and restart do not
release it. The offer is marked with its executor epoch and request ID and is exempt from ordinary
unattached-provisional TTL expiry while the outcome is ambiguous. Existing reservation
reconciliation releases it only after proving that no matching shared claim committed, or attaches
or compensates it after exact shared evidence identifies the committed claim.

Elapsed home-queue offer maintenance uses the closed `scheduler_due_offer` operation. The
controller admits at most one fairly rotated enabled, validated binding per advancement; the
worker processes at most one durable offer-deadline entry and reuses the existing deadline-index
repair and `offer(..., reason="elapsed")` transaction. It rechecks the executor epoch and exact
current binding immediately before deadline-index mutation and again before the offer transaction.
Its bounded `offered | noop` result names only a stable reason and nullable Task ID, grants no
claim or local capacity authority, and requires no machine-local effect. Missing, stale, fenced,
or outcome-unknown results are retried from durable deadline and Task truth; disabled or replaced
bindings start no new due-offer request. The isolated production dispatch does not call the
synchronous whole-Project maintenance entry to preserve this behavior.
An empty due-offer scan yields for one monotonic second before polling again, so it
does not repeatedly consume worker slots needed by startup and finite service closure.
Admission starts at most one due-offer scan per machine pass. A binding's scan also
yields while that binding has due authority work, a finite scheduler claim/launch
chain, or an authorized launch handoff in progress, preserving its serialized Project
I/O slot for finite work without starving deadline discovery behind ordinary service.
Ready-route quiescence does not suppress due-offer scans on a resident binding:
another machine's home-queued Task may become runnable here only after its deadline
is offered. The due-offer family receives an ordinary background turn before
service-lane closure; final binding retirement stops new scans for dormant Projects.

Initial ready-index activation uses the closed `scheduler_ready_index_build` operation. A request
names only the exact enabled, validated binding; it carries no source revision or provisional
resource offer. When GPU or CPU capacity is locally available, the controller fairly rotates a
window of at most 64 bindings and admits at most one new build request per advancement. The worker
rebases local maintenance state to that Project's MachineRuntime directory and advances one
`max_tasks=64`, bounded-initialization slice of the existing resumable build. Executor-epoch and
binding identity are rechecked immediately before every JSON replacement and every directory,
rename, removal, or durability publication reachable from the slice. A failure before any possible
shared mutation is retryable; after a mutation may have begun its outcome is unknown and recovery
uses the durable build state. The completed result contains only the durable state and revision,
plus build ID and closed phase while state is `building`; it grants no scheduling or local-capacity
authority. Disabled, replaced, upgrade-blocked, and capacity-ineligible bindings start no request.
The isolated production route never performs synchronous ready-index construction before candidate
observation; `building` results are continued by later fair controller turns. Within one binding's
ordinary background rotation, activation prerequisites precede ready-index build slices, and those
finite slices precede resumable periodic services so scheduler discovery becomes available without
letting the build bypass the existing family cursor.

Durable Project maintenance uses the closed `maintenance_descriptor_advance` operation. A request
names only the exact enabled, validated binding, carries no source revision or provisional offer,
and advances at most one descriptor selected by the existing Project outbox with `max_scan=1`.
The Project outbox identity, cursor, retry time, transaction evidence, and retirement proof remain
the sole authoritative recovery state; the MachineRuntime request is disposable coordination and
does not copy descriptor payloads. The worker rebases machine-local maintenance paths to that
Project's MachineRuntime directory and supplies the MachineRuntime root only to existing exact
reservation reconciliation. Executor epoch and binding identity are rechecked immediately before
every reachable shared mutation. A failure before any possible mutation is retryable; after a
mutation may have begun it is outcome-unknown and the same request is replayed only after positive
worker absence. The result is non-authorizing and contains only the closed maintenance state, an
optional due timestamp for `waiting`, a bounded-more flag, and an idle-blocking bit. The controller rotates at most 64
eligible bindings per pass and admits at most one new descriptor slice; disabled, replaced, and
upgrade-blocked bindings start no new maintenance request. The isolated production route never
calls `advance_maintenance_work` in the controller process. A terminal descriptor without an
explicit outbox-wide `more=false` proof receives one bounded confirmation slice before the Project
is settled, so one activation containing multiple descriptors cannot strand its tail. A `waiting`
result persists its due time in the existing MachineRuntime maintenance-retry schedule. Only a
worker-confirmed machine-owned timer obligation inhibits on-demand idle exit; a producer-handoff
wait may be resumed by a future Project activation and does not retain the agent. A local timer
wakes the working set when due and is cleared immediately when its binding is disabled, replaced,
or superseded, or by a newer activation, so stale generations cannot retain the agent and newly
due work is not delayed behind an older descriptor's retry time.
Scheduling notifications prompt a check of the facts relevant to each decision. Repeated
observations of unchanged facts cannot by themselves revoke a decision. For maintenance,
a newer activation means a change of the accepted Project checkpoint (epoch and sequence).
Replaying an unacknowledged suffix or advancing a replay page under the same checkpoint
preserves the descriptor deadline and service failure backoff. A changed checkpoint reopens
maintenance even if the new epoch has a lower sequence. A local wake preserves machine-owned
deadlines. When a nonblocking wait loses its lane acknowledgement, a current activation
permits bounded confirmation so the wait does not keep the Agent resident.
Maintenance quiescence is acknowledged only against the local activation turn captured before
that worker starts. A later activation or local wake invalidates the old turn, including its
cached idle settlement. Replayed requests without a retained turn do not certify quiescence;
the controller obtains a fresh bounded confirmation. A terminal slice with more work remains
non-quiescent, as does a machine-owned waiting timer; a producer-handoff wait may acknowledge
its captured turn without retaining the agent.
An idle result captured before activation observation completes may be parked against that
unchanged unknown turn to avoid duplicate background workers. It never acknowledges quiescence.
Completing activation observation or changing the turn invalidates the parked proof and requires
a new activation-bound worker result before acknowledgement.
Service retry state is pruned against the full local registry revision and executor epoch at
the common admission boundary, retaining exact unresolved requests. A scheduler's current
binding subset is not a registry snapshot and cannot clear another service's waiting or failure
backoff.

Scheduler retirement uses a separate read-only `scheduler_quiescence_probe`,
not an empty dispatch-cursor tail. Its closed request contains the machine name
and a bounded two-route continuation. It participates in ordinary primary
admission, alongside other scheduler
discovery/proof families; it is not a background maintenance family. The class
cycle and per-binding family rotation remain unchanged. Home and shared scans start at their route
origins and cover both resource lanes and scheduling roles. Every slice checks
the complete ready-route watermark before resuming; reaching both route ends
also requires unchanged final watermarks. Changed revisions restart only the
affected route. A runnable candidate is active; unresolved evidence, dependency
waits, inactive indexes, and exhausted slices cannot certify quiescence.
The result contains only `state` (`quiescent`, `active`, or `pending`) and the
validated continuation. It mutates neither dispatch cursors nor Project truth
and grants no claim, reservation, or process-control authority. The controller
acknowledges only the activation turn captured before the independent scan;
new activation/checkpoint or registration/epoch changes invalidate the proof.
Known ready-index repair and retained candidate evidence defer this independent
census until the normal scheduling prerequisite or candidate transaction has
converged. Neither prerequisite knowledge nor a cached candidate acknowledges
quiescence; the separate complete scan is still required afterwards.
The independent census does not wait for simultaneous transient CPU/GPU
dispatch receipts. A complete current census can resolve the absence of those
receipts for idle detection, but never an unresolved or partial census. While
its activation-bound proof remains current, speculative dispatch scans need not
reopen the settled scheduler lane; a new wake invalidates that proof before
service admission resumes.

Authority retirement reuses the bounded MachineRuntime evidence census after
the monotonic startup reconciliation barrier. Startup readiness is not an idle
proof: running or identity-unknown processes remain non-quiescent. A fresh
authority turn must cover registrations, launch intents, process manifests,
exit observations, and nested termination decisions. Historical terminal
records require exact settled reservations and positive local process absence;
unfinished authority requests cannot certify retirement. Directory replacement
or mutation during a census invalidates that census. Completed lanes retain
their completion while other lanes resume, rather than repeatedly scanning
their prefixes. Only the captured current activation turn may be acknowledged;
an unchanged unknown turn may park a proof but never acknowledge it.

The permanent version-1 layout is atomic JSON under the MachineRuntime:

```text
<MachineRuntime>/project-io-executor-v1/
  epoch.json
  requests/<request-id>.json
  results/<request-id>.json
  processes/<request-id>.json
  resolved/<completion-sequence>-<request-id>.json
  locks/executor.lock
```

The executor follows the MachineRuntime same-directory atomic-replace, directory-durability,
bounded-read, owner, type, and symlink rules. It uses neither SQLite nor the shared Project root.
One request ID owns its request, process, result, and resolved records: request publication precedes
process publication; process identity is PID plus process start ticks; result publication precedes
resolution; and a consumed result is archived before transient reclamation. Interrupted start and
consumption are replayable in that order.

Every request contains `protocol_version`, `runtime_id`, `executor_epoch`, `request_id`,
`operation_kind`, `project_id`, `canonical_shared_root`, `registration_generation`,
`registry_revision`, `source_revisions`, nullable `provisional_offer_id`, and `prepared_at`.
Process evidence adds PID and start ticks. A result repeats the complete request identity and has
status `completed`, `retryable_error`, `outcome_unknown`, or `fenced`, stable reason codes, and
bounded typed evidence. Diagnostic error text is bounded and never replaces a stable reason.

`machine_snapshot_publish` carries nullable `stop_reason`. A null value publishes the ordinary
active/idle snapshot. A non-null lifecycle reason publishes `observed_state=stopped`, clears the
active-Attempt projection, and still rechecks the exact registration, runtime, executor epoch and
shared snapshot instance before every write. Stop cleanup first fences and shuts down the ordinary
epoch, then opens one bounded stop-publication epoch. Old ambiguous requests keep their owner and
capacity slots; responsive bindings may use the remaining slots. The stop epoch has a two-second
publication budget and is shut down with the ordinary bounded signal/reap procedure. Any binding
that cannot settle makes `project_stop_publications` fail, without a controller-side shared write,
an unbounded thread join, or suppression of later local stopped-status and diagnostic steps.

`authority_running_publish` projects one existing local process registration into shared
Attempt/Task running state. Its parameters are the machine, Task, Attempt number and ID,
fencing token, nullable wrapper/process-group identity, and process-created timestamp. The
worker derives the manifest locator from the exact MachineRuntime/Project/Attempt identity;
the request cannot supply an arbitrary path. The existing shared transaction rejects conflicting
identity, timestamps or lifecycle state, and fences every Attempt and Task/index mutation.
Its `processed` result and `transitioned_to_running` flag describe this invocation only; neither
grants authority, proves current readiness, nor authorizes local process/capacity effects.
Callers retain local registration evidence and obtain current authority through its separate
observation operation. Exact replay repairs an Attempt-first partial publication without
rewriting an already matching Attempt. After worker absence, a current request may retry;
after epoch or binding replacement, local registration evidence remains discoverable for the
new owner. Archiving the obsolete request never means that its shared mutation did not commit.

If lease expiry precedes running publication, the same operation may fill missing process
identity and creation evidence on an orphaned Attempt only when the exact expired launch is
present in the claim archive or pending archive, its launch ID matches Attempt authorization,
and no replacement claim or Attempt exists. Conflicting identity or timestamps remain stale.
This evidence-only repair leaves the Attempt orphaned and the Task blocked; it neither renews
the expired claim nor restores execution authority. Terminal completion or explicit orphan
recovery subsequently uses the ordinary exact-identity authority operations.

Local registration materialization holds the evidence-write guard only while creating its
manifest. Shared running publication starts after that guard is released and holds no local
Attempt control lock. Its captured registration and manifest locator do not authorize lifecycle
changes: the shared transaction rechecks current identity and phase, rejecting a registration
whose Attempt became terminal in the intervening window. A failed publication retains the
registration and existing manifest for replay without recreating local process evidence.
The immutable registration also records the exact reservation ID copied from the admitted
Attempt. That local identity is carried into the agent-owned manifest so natural-exit terminal
observation can reject a replaced reservation without querying shared truth in the controller.
The coordinator advances terminal completion before running publication in each turn. Thus a
restart with an existing manifest and exit observation cannot have its binding's single Project-I/O
request slot monopolized by stale running publications, while a fast exit whose registration has
not yet been materialized still receives one replay-safe running-publication pass before terminal
completion takes priority on the next turn.
At most 64 discovered running-publication intents remain eligible across unselected arbiter
turns instead of disappearing when their directory page advances. Each subsequent offer rechecks
the exact local registration and manifest identity. Successful processing, source replacement,
exit or binding replacement retires the cached intent; the shared transaction still decides
whether any lifecycle publication is current.

`authority_orphan_recovery` keeps shared recovery commitment separate from exact local
reservation retagging and process-manifest application. A process exit between these steps
does not discard committed recovery evidence. The controller may finish that exact local
identity change, including after restart, with its immutable exit observation still intact.
For a manifest no longer locally live, the operation sets `replay_only` (default false):
the shared handler may return or finish an existing exact recovery marker, but cannot create
a new lease or recovery commitment for an exited process. Ordinary terminal supervision then
uses the recovered token. Local liveness never substitutes for the shared commitment proof.
Registration renewal is an authority-class service for every enabled binding, whether resident
or dormant. Bounded fair selection and its renewal horizon do not depend on background snapshot
publication or on a Project reaching idle; short registration leases must remain serviceable
while the Project is active. Disabled bindings are excluded from new registration renewal.

When preparation fails before request creation, each visit during that exact service
identity's backoff retires its current batch member and preserves its retry deadline.
An offer awaiting admission remains pending. With available executor capacity and
accessible peer storage, repeated preparation failures for one enabled binding must
allow healthy peers to be selected again and renew across successive lease intervals.
Only the isolated worker can establish registration eligibility on this renewal path.

Status reports renewal outcome, blocker and scheduled retry for the observed generation
separately from snapshot publication. A failure collecting a snapshot batch is reported
at batch scope. Read-only recovery inspection reports expired eligibility and missing
recovery protocol independently.

The shared registration's `client_version` is the package version of the current process that most
recently established or renewed write eligibility for that exact owner, rather than immutable
registration-creation history. A same-runtime agent replacement retains the registration generation
but treats a package-version mismatch as immediately due: under the existing registry, binding,
executor-epoch, and shared mutation fences, one atomic registration replacement publishes the
running package version with the renewed eligibility expiry and update time. This applies to
downgrades as well as upgrades so a historical higher value cannot authorize an older live writer.
Same-version registrations retain the ordinary lease cadence and write avoidance.
After a successful renewal, the isolated result returns a local-only next-renewal delay derived
from the authoritative policy: no longer than its normal renewal interval or a quarter of the
observed remaining eligibility lease. The exact local service identity waits for that delay before
its next renewal request, avoiding an otherwise redundant pre-interval worker invocation.
The local `not_due` scheduling acknowledgement retires redundant renewal intent only; it is
not a wire result or current shared eligibility proof and grants no authority. An epoch or
binding identity change does not inherit this cadence.
The captured eligibility expiry also supplies a local authority-family deadline,
with up to two seconds reserved for the qualified healthy request and intervening
queueing. For a shorter remaining lease, the deadline is no later than the local
quarter-lease cooldown. A due family may take one
urgent opportunity without advancing the ordinary family cursor; the next
authority opportunity for that binding visits other waiting families before
repeating the override. The fixed class cycle, binding rotation, and executor
capacity remain unchanged. This reduces short-lease queueing risk but neither
grants authority from a deadline nor promises renewal under overload.
Across bindings, deadline override is limited to three consecutive grants. A
continuously due multi-owner backlog then re-enters the common class cycle so
eligible primary or background work cannot be excluded across passes. Deadline
preference is replenished only after every primary or background class that is
eligible during that yield has received a grant; one primary grant cannot hide
a continuously eligible background class by restarting the deadline burst. If
no other class has eligible work, the normal work-conserving cycle continues to
grant due authority rather than leaving a worker slot idle.

An already prepared primary claim or exact active-reservation launch gate is a
bounded critical chain, not speculative candidate discovery. Admission may
defer that binding's background preparation and prefer its claim/launch family
for at most three attempted critical grants between preference replenishments.
Authority opportunities, other bindings' rotation, four-worker capacity and
per-binding serialization remain unchanged. After three attempts, background
and ordinary primary families regain their normal opportunities even if the
chain repeatedly fails. Renewing the preference after exhausting it requires
both a background grant and an ordinary primary grant; continuously replenished
critical work cannot repeatedly reset its credit and hide another lane's
discovery. Without ordinary discovery, critical work retains the normal class
cycle rather than an unlimited preference. A blocked binding or unselected intent spends no
critical grant. This advisory credit is local, roster-pruned, and scoped to one
exact Attempt chain within the executor epoch. A later Attempt owned by the same
binding starts with independent bounded credit rather than inheriting the prior
Attempt's exhausted chain, but it does not reset an already exhausted global
burst: ordinary primary and background grants must still consume that pending
yield before any Attempt receives renewed preference. With no such work
eligible, critical work remains available through the normal work-conserving
class cycle. The credit grants no shared authority and is not durable workflow
state.

The first ordinary background family rotation visits retained-capture admission
and upgrade service before unrelated metadata. These establish the prerequisites
that otherwise keep scheduling and service settlement unavailable during cold
startup. This is a finite family ordering, not urgent or repeated preference:
the ordinary cursor visits every other waiting family before returning to a
continuously eligible prerequisite. Class weights, binding rotation and worker
capacity are unchanged.
Upgrade and maintenance-descriptor producers offer every currently eligible
binding's transient intent to this common bounded collector. They do not rotate
a separate producer cursor or stop after offering an occupied binding. The
collector, class/binding/family rotation and current executor occupancy decide
actual grants. A maintenance-descriptor worker performs one bounded domain slice;
an upgrade worker performs the bounded window described above.

Local activation and asynchronous idle shutdown share the existing machine
lifecycle guard. An activation request publishes a fresh runtime-bound UUID in
`agent/activation-wake.json` before accepting an already-running agent or starting
one; the managed-project fast path must participate in the same handshake.
The version-1 JSON envelope is `machine_activation_wake` with exactly `version`,
`runtime_id`, and `generation`; reads are limited to 1 KiB. Dispatch captures this
generation before advancing any service and invalidates old binding turns when
it changes. An absent record is the initial generation, not a service idle proof;
unreadable, malformed, or foreign-runtime evidence inhibits idle shutdown.
Final isolated shutdown performs only local checks under the lifecycle guard:
the captured generation and exact registry snapshot must still match, every
binding must have completed all service and activation-replay acknowledgements,
and no local reservation, handoff, or unresolved worker may remain. It does not
dispatch another asynchronous cycle or inspect shared directories under the
guard. Hold the guard through stopped-status publication so activation arriving
after the final check observes a stopped agent and starts its successor. Dormant
bindings still prevent an incomplete borrow census but are not themselves demand
after their full service and replay proofs have settled.
Individual service-lane acknowledgements remain parked until a captured local
wake or activation checkpoint change invalidates them. Recording one lane's
quiescence is not binding retirement: final activation observation/acknowledgement
still has to settle after all lanes. Producers must not clear a completed lane
merely because asynchronous binding retirement has not returned yet.
Registration renewal, activation consumer register/ack, and advisory snapshot
workers use shared registration locks. Restoring eligibility under a reused
generation additionally fences the registration write with a Project activation
transaction. They recheck the captured local
registry/epoch immediately before each shared mutation, never instantiate a
MachineRuntime capacity owner, and never hold a local binding or snapshot lock
across shared I/O. The direct library registration API uses the same shared
eligibility transaction rather than a second renewal implementation.
The exact registration service also preserves the previous control-plane
reactivation behavior: an expired but nonsuperseded registration may renew only
for the same currently enabled local binding, runtime identity, canonical root,
and generation, under the shared registration fence. Expiry does not make that
identity a successor generation. A replacement registration wins the fence and
is never overwritten. Reactivation grants no Attempt lease, process authority,
or permission to relaunch; orphaned Attempts still use their separate exact
recovery transaction. Ordinary scheduling and Attempt mutations still require
current registration eligibility; retirement and exact previously committed
mutation replay retain their separate proof boundaries.

Authority terminal observation, termination commitment, and terminal publication are distinct
operations. They retain the exact nullable wrapper and process-group identities recorded for the
Attempt; a missing wrapper does not discard a still-owned process group. Observation grants no
reusable execution authority. Besides `already_terminal` for a matching current Task/Attempt
terminal pair, observation may return `settled_terminal` for an exact terminal Attempt whose
Task has completed the retry transition or advanced to a later Attempt. This reuses the existing
terminal-cleanup settlement checks, including current/next Attempt-number fences and absence
of an active claim for the observed Attempt. It also covers settled terminal truth accepted by
those checks without asserting matching current Task and Attempt terminal projections.
The result retains exact Task revision and Attempt digest, machine, token, reservation and
process identity. It grants no execution, signal, cleanup or capacity-release authority by
itself; consumers still require the corresponding exact local-effect proofs. A terminal Attempt
write preceding its Task commit is not settled evidence. Its `cancel_requested` boolean reflects the observed Task's
`terminate_running` control and is bound to the returned Task revision; natural-exit publication
uses it to distinguish `already_exited` cancellation acknowledgement from ordinary completion.
Termination commitments bind the decision identity, process identity,
outcome, reason, and source revisions. Terminal publication records its request identity in Attempt
and Task truth so a partial write can be resumed by that exact request, including after executor
restart. Retry preparation may remove an ambiguous result before restarting its worker;
an epoch change in that gap must retain the exact authority mutation request for replay-only
reconciliation. Missing results do not prove that no write committed. Replay without a matching
committed marker cannot initiate a stale mutation. Matching terminal phases alone cannot authorize
a different request to replay the commit.
An unresolved exit-observation terminal publication with matching local evidence must
resume for the exact Attempt in its request, regardless of which other Attempt the
same binding has cached or discovers first. A terminal publication turn that omits a
Project, including while its local evidence is unavailable or conflicting, must retain
that Project's unresolved request while allowing other Projects to complete. Obsolete
binding identities remain subject to prevalidation reconciliation.
Epoch checks also cover nested claim archival, projection, and maintenance mutations; revocation
preserves existing recovery evidence instead of continuing later writes in the old request.

A current terminal publication returns a lifecycle event, including on exact replay. Historical
superseded ownership returns `historical_current` observation and `historical_committed` or
`historical_already_committed` publication. Its exact operation receipt, Attempt/token/process,
source revisions and publication digest authorize only the historical Attempt update. The Task
and successor remain unchanged; no Task lifecycle event or completion notification is emitted.
Exact local process/wrapper absence is still required to settle its original reservation.
The event's
Task-name display prefix is bounded to 16 KiB of encoded JSON, including escaping; the full name and
user-relevant execution facts remain in shared Task/Attempt truth. These additive replay markers do
not introduce a new shared schema version, writer capability, or temporary compatibility reader.

The following constants are part of version 1:

| Resource | Limit |
| --- | --- |
| Live or exit-unverified workers | 4 per MachineRuntime |
| Live requests per exact runtime/Project/registration generation | 1 |
| Supported non-returning workers | 2 |
| Candidate intents retained in one controller pass | 64, deduplicated by binding and service class |
| Resolved history | 256 records and 8 MiB; active or unreconciled records are not evicted |
| Encoded request or result | 64 KiB |
| Overdue threshold | 10 seconds |
| Exited-error retry | 5 seconds, doubling to 5 minutes; current success resets it |
| Qualification RSS | 256 MiB per worker and 1 GiB aggregate at four workers |

There is no durable general-purpose request queue. Deferred intent remains discoverable from
existing Project activation, indexes, reservations, retry state, and working-set cursors. At two
overdue workers the remaining two slots preserve responsive peer capacity through the common
work-conserving arbiter; eligible background work is not excluded by a foreground-only reservation.
At four live or exit-unverified workers no new Project I/O starts. The controller continues local
process observation, capacity protection, diagnostics, status, and explicit stop handling.

A deadline changes diagnostics only. A result may grant no new authority unless runtime ID and
executor epoch, Project ID and root, registration generation and registry revision, request ID and
operation kind, every named Task/Attempt/Group/index/policy/source revision, and provisional offer
identity/state still match. A stale result is recorded and ignored; any possible committed shared
effect is recovered from shared truth and the operation's existing transaction evidence.
Disablement fences results that would grant new work but preserves existing-Attempt
supervision/recovery. Re-enable starts fresh observation. Registration or runtime replacement and
agent restart fence old results. Binding removal or runtime replacement first durably fences the old
epoch and retains its process evidence until absence is proven; moving or deleting the directory is
not a process fence.

A consumed Project I/O receipt prevents redispatch of its request. If cleanup
was interrupted, an active same-epoch consumer can recover the original result
after exact identity checks. A missing consumer can leave the slot occupied
until the epoch is fenced. A different consumer cannot take the receipt.
Reconciliation verifies receipts against live evidence, establishes archive
durability and durable removal of process and result records, then removes
the request last. Eviction requires durable absence of the linked request.
A failed directory sync must be retried even if the file is already absent.

Ready-index build admission requires launch capacity and an eligible binding.
The controller still consumes exact completed builds when capacity disappears
or admission is blocked. Missing demand or an omitted binding does not prove
staleness. Without retry permission, observation of a current unfinished or
ambiguous build cannot reset or restart it.

For advisory machine snapshots, the executor binds first consumption to the
original in-memory consumer, request and archive sequence. If the registry
advances during interrupted cleanup, that consumer may finish reclaiming its
own consumed receipt in the active epoch after verifying worker settlement
and the matching archive. It does not deliver the obsolete result or report
heartbeat success. Losing the consumer leaves the same fencing requirement.
These rules are hot compatible (L0) and leave the worker protocol unchanged.

Activation-consumer retirement is the narrow exception in which a removed
binding remains an eligible operation owner: its exact version-2 machine-local
retirement intent is the initiating evidence. The request has no provisional
offer or source revisions and returns only `retired` plus whether a consumer
record existed, or `stale` when the exact binding is present. This exception
grants no scheduling or registration authority.

Executor initialization precedes startup reconciliation. Readiness still requires current policy
acknowledgement, authority validation, and initial scheduler reconciliation for every enabled
inventory entry captured by that invocation. An overdue captured entry remains pending and causes
the existing bounded start wait to return nonzero, while a successfully started detached agent may
serve healthy peers. Executor quiescence is independent of its health envelope. Prepared requests,
live workers, published but unconsumed results, exit-unverified or unreaped workers, inactive
epochs, and unknown reconciliation block on-demand idle exit. Only an active verified epoch with no
unresolved request, process, or result records is quiescent.

Final authority-idle certification binds a bounded local evidence census to the
exact activation turn and executor epoch. Directory metadata alone is not an
absence proof because a local filesystem may fold multiple mutations into one
timestamp. On Linux, the census therefore retains a nonblocking inotify witness
for every present evidence directory and the exact name of every absent one.
Create, move, delete, and completed-write events invalidate the census; unrelated
siblings of an absent directory do not. Missing or failed monitoring, truncated
events, directory replacement, activation wake, or epoch change is fail-closed
and starts a fresh census. Every witness is closed when its census is discarded
or the coordinator stops.

Stop and restart durably fence the executor epoch before stopping the controller. Workers receive a
two-second graceful interval, `SIGTERM`, another two-second interval, then `SIGKILL`; delivery is not
proof of exit. Controller stop succeeds once machine scheduling authority is fenced and the
controller exits, while status retains `unreaped_worker_count`. A new controller reconciles every
process record before starting work: it matches PID plus start ticks, consumes a published result,
positively records absence, or retains `exit_unverified`. Controller death alone never permits a
replacement.

The bounded `project_io_isolation` status projection contains `protocol_version`,
`executor_epoch`, `capacity`, `active_worker_count`, `overdue_worker_count`,
`exit_unverified_worker_count`, `unreaped_worker_count`, `free_slot_count`,
`supported_hang_limit`, `envelope`, nullable `oldest_overdue_at`, and at most four
`blocking_project_ids`. `unreaped_worker_count` counts stop-targeted workers whose PID/start-time
absence is not yet proven; it may overlap active, overdue, or exit-unverified classifications and is
not an additional capacity category. One wall-clock observation determines overdue counts,
`oldest_overdue_at`, the envelope, and blocking Project membership for each projection.

The envelope is a health classification, not an activity or quiescence signal. Its precedence is
`unknown`, `exceeded`, `degraded`, then `healthy`. Unverifiable executor records, reconciliation, or
process identity are `unknown`. More than two overdue requests are `exceeded`; one or two overdue
requests, an inactive epoch, or verified stop-targeted live workers are `degraded`. Otherwise the
active verified epoch is `healthy`, including while requests are prepared, responsive workers are
active, results await consumption, or all four slots are occupied. A result-less request becomes
overdue only after the version-1 ten-second allowance. `blocking_project_ids` is bounded and
deduplicated from requests implicated in the non-healthy condition; ordinary unresolved activity is
not blocking, and unverifiable evidence is not guessed. Human output reserves `Attention required`
for non-healthy envelopes and may show healthy occupied capacity as `Project I/O activity` with
state `in progress`.

Status payload validation preserves the exact version-1 field set and rejects contradictions:
non-`unknown` health requires an executor epoch; the oldest-overdue timestamp exists exactly when
the overdue count is nonzero; healthy health has no abnormal count or blocking Project; verifiable
health applies the supported-hang threshold; and worker counts cannot exceed occupied slots.
Capacity saturation remains a scheduling diagnostic and does not itself change health. Scheduler
diagnostics use
`project_io_overdue`, `project_io_capacity_saturated`, `project_io_envelope_exceeded`,
`project_io_result_stale`, `project_io_worker_exit_unverified`, and
`project_io_protocol_invalid`; identity includes runtime, epoch, request, Project, registration,
operation, and relevant source revisions. Resolution requires safe consumption, fencing plus shared
reconciliation, or proven process absence.

#### Bounded `v1.4.6`-controller / `v1.5.0`-worker L1 wire-envelope compatibility (`QQTOOLS-COMPAT-0037`)

During an `L1` machine-rolling upgrade (`python -m pip install --upgrade qqtools` followed by
`qexp agent restart`), an already-running `v1.4.6` agent controller process on the local host can
spawn a newly installed `v1.5.0` `project_io_worker` subprocess before `qexp agent restart` runs,
and the restarted `v1.5.0` `ProjectIOExecutor` can observe prior-epoch `v1.4.6` request/result
records on disk. To guarantee zero crash loops across this window (until purged in `1.6.0`):

1. `project_io_protocol.py` and `project_io_worker.py` accept legacy `v1.4.6` wire request keys
   (`scheduling_model == "cursor_v1"`, `probe_state`, and legacy cursor fields) strictly at the
   wire-envelope validation boundary: for already-activated `ranked-queue-v1` Projects the worker
   executes native `ranked_queue_v1` transitions; for un-activated `cursor_v1` Projects it returns a
   bounded structured non-fatal rejection/error envelope without executing purged `cursor_v1`
   dispatch code.
2. `ProjectIOExecutor` tolerates prior-epoch `v1.4.6` persisted request/result fields during restart
   reconciliation and archival, fencing stale epochs cleanly without failing startup readiness.

### 9.8 Control-plane heartbeat health and publication diagnostics

The MachineRuntime owns a bounded replace-in-place control-plane health record. It is derived
diagnostic state and grants no scheduling, Project-write, claim, fencing, reservation, process, or
recovery authority. Its identity includes the MachineRuntime ID and agent instance ID. New agent
instances reset monotonic counters and never compare their deadlines with predecessor timestamps;
predecessor findings become resolved history under their original identity.

The record contains an aggregate state plus independent `heartbeat` and `authority` lanes. The
heartbeat lane contains `state`, `thread_alive`, `last_cycle_started_at`,
`last_cycle_completed_at`, `last_success_at`, `last_failure_at`, `consecutive_failures`, bounded
`last_failure`, `cycle_sequence`, `cycle_duration_seconds`, `missed_deadlines`,
`effective_stale_after_seconds`, and diagnostic coverage-loss counts. Live deadline decisions use
the process monotonic clock; persisted timestamps use UTC for inspection only. Counts saturate and
the record has a fixed encoded-size bound.

The effective stale threshold is three times the configured heartbeat interval and is exposed in
the record. A completed `queued` cycle is successful. Typed coarse results such as
`registry_unavailable`, `capacity_unavailable`, and `gpu_policy_unavailable`, as well as an ordinary
raised exception, are failed attempts. The first current failure is `retrying`; completed failures
beyond the last-success threshold are `degraded`; an in-progress cycle older than the threshold is
`stalled`; a non-live heartbeat thread while the agent is expected to run is `stopped`. Missing or
inconsistent evidence is `unknown`. `stalled` is not used for a responsive unsuccessful cycle.

The heartbeat loop catches `Exception` around one invocation, records privacy-safe failure facts,
logs the full exception only to the private agent log, advances to the next normal deadline, and
re-enters the ordinary current-state validation route. It does not catch `BaseException`, replay a
stale authority decision, or invent idempotency for a partially applied Project-I/O operation.
Diagnostic publication failure cannot stop or delay scheduling, authority renewal, or runner
supervision; it increments bounded in-memory coverage loss that a later successful publication may
report.

The main agent lifecycle loop is the independent watchdog. Under a short health-state lock it reads
the heartbeat thread, exact in-progress cycle, cycle ages, failures, missed deadlines, and the
Project-I/O controller's latest snapshot-publication state. The watchdog publishes the local health
record and reconciles scheduler findings for `heartbeat_thread_stopped`,
`heartbeat_cycle_stalled`, `heartbeat_repeated_failure`, `project_snapshot_overdue`, and
`heartbeat_diagnostic_coverage_loss`. Finding identity includes runtime and agent instance; Project
findings additionally include Project ID, registration generation, registry revision, executor
epoch, operation, and request when present. A matching later instance/cycle resolves a live stall;
a successor instance archives predecessor findings rather than rewriting their identity.

The watchdog never joins, cancels, or replaces a live heartbeat thread. `ControlPlane.stop` uses a
bounded join. If a controlled restart cannot prove the old process absent within policy, the
operation reports `recovery_blocked` with its instance and heartbeat liveness and does not launch a
second producer. This behavior does not terminate or detach runners and does not release resources
or synthesize Task or Attempt outcomes.

`ProjectIOController` retains at most one current machine-snapshot publication view for each exact
registered binding generation. Each view includes Project ID, registration generation,
`operation_kind=machine_snapshot_publish`, nullable request ID, stage, last attempt and publication
times, consecutive failures, nullable retry time, stable reason code, and nullable worker elapsed
seconds. Stages are `intent`, `queued`, `started`, `result_ready`, `consumed`, `backoff`, and
`published`; successful admission or worker start is not publication success. Entries bind the
runtime ID, agent instance ID, registry revision, registration generation, and executor epoch and
are discarded when that identity is no longer current. No command, environment value, credential,
absolute user payload, traceback, or arbitrary exception representation enters this view.

An intent can report `executor_hang_limit_exceeded` when observed Project I/O
worker hangs exceed the supported limit, or `project_io_admission_deferred`
when the completed admission turn does not grant the observed offer. The
intent retains its original age. Unknown executor status clears the intent
reason, a replacement epoch discards the old progress, and subsequent stages
report their own reasons. `publication_budget_exhausted` belongs to the separate
scheduler diagnostic coverage view. Project intake evidence uses the separate
`scheduling_readiness_publish` operation. Neither observation grants or
revokes dispatch authority.

Agent status reads no Project roots for this feature. It reports a fixed worst-first sample and an
omitted count, preferring overdue workers or requests, backoff, and the oldest unpublished entries.
The existing scheduler-diagnostic active/history store provides
detailed bounded findings and exact active-to-history resolution. The current agent-instance
diagnostic record retains a compact terminal summary: last heartbeat success and failure, maximum
consecutive failures, observed stopped or stalled transition, last bounded failure, and watchdog
coverage. These are permanent additive tolerant-reader fields; older agents and readers may omit
them, so no temporary compatibility registry item is required.

Control-plane logs are transition-based: first failure after success, failure-reason change,
stalled or stopped transition, recovery, Project publication becoming overdue, and diagnostic
coverage loss or recovery. Repeated identical failures are summarized with a bounded suppressed
count rather than emitted once per cycle.

## 10. Submission Protocol

### 10.1 Common Submission Pipeline

Command, clone, and file inputs normalize into the same `TaskSpec`, Fork B+ `placement`, and
separate durable live-progress / `task_env` choices owned by their Submission Operation. All modes
use Submission Operation commit; command and clone inputs are operations containing one Task. This
prevents a separate single-Task crash protocol from drifting away from file-input correctness.

All modes expose an explicit idempotency-key retry contract. An omitted key is generated and
disclosed with its operation identity before staging. Presentation, quiet, and activation choices
do not change submission-content identity.

An ungrouped Task has no membership sequence and must use `placement.mode == "machines"` (defaulting
to `[<submitting_machine>]`) because no Group Worker Set exists to bound group-pool execution.

Bounded Submission abort cleanup checkpoints the dependent-first Task ID order before deleting
its first Task. Recovery resumes by offset. Existing cursors derive the order from their frozen plan.

### 10.2 Prepare

Submission executes under `schema_writer_lock(cfg, require_narrow=True)` (which requires Project
format `7` with `"ranked-queue-v1"` in `required_capabilities`) and its keyed `idempotency_lock`:

1. parse and normalize the complete raw request, including resolved
   working directories, Project path/source, effective Group source, Fork B+ `placement`, and explicit overrides
2. derive `raw_request_digest`
3. exclusively create or load the idempotency mapping
4. if existing, validate the request via `submission_request_matches_existing()` (including `1.4.6 -> 1.5.0` digest replay compatibility) and reuse its stored resolved context
5. if new, acquire the Group lock when grouped
6. resolve Task IDs, `"current"` placement tokens, Fork B+ `placement` (`placement_mode`, `placement_machines`), and explicit Worker Set additions against the planned claimable Worker Set; either mode may plan a missing Group, defaulting a declaration-absent new Group to the verified submitting machine
7. persist the Submission Operation in `preparing`
8. release the Group lock

Every authoritative Task or Group writer—including submission, scheduler claim/launch/terminal
transitions, in-place queue controls, Group control, dependency edits, and cleanup reconciliation—acquires
`schema_writer_lock(cfg, require_narrow=True)` before its identity, Group, Task, or leaf locks.
Schema/capability activation and `rank-authority.json` repair hold the exclusive `schema_lock`,
waiting for all narrow writers and preventing schema mutation from overtaking an in-flight writer.
After acquiring either side of the writer fence, writers validate the complete
`required_capabilities` set (`"ranked-queue-v1"` and `"task-events-v2"` required). Nested writer scopes reuse the outer
validation while retaining its schema lock.

The operation exists before Task or provisional Group publication, so `doctor` can recover a
terminal interruption. Dry-run uses the same typed normalization and read-only checks but does not
create an operation or idempotency mapping, allocate final Task IDs or `queue_rank` values, write
`ready_v3` dirty markers, activate an agent, or write any other state.
Doctor reads, validates, and clears a terminal operation's pending Group commit only while holding
the same schema and Group writer fences; it must not overwrite a Group snapshot read before those
fences were acquired.

Grouped dependency validation materializes the frozen candidate set, overlays every candidate by
Task ID, and follows only dependency edges reachable from that overlay. Noncandidate vertices are
loaded from authoritative Task truth by exact ID and cached for the validation call. Cycle
detection covers the complete reachable closure, including paths from existing Tasks back into a
candidate, without enumerating the Project Task directory. Candidate-declared references retain
same-Project, committed-Submission, cleanup, missing-record, and self-dependency validation. Both the
preparation check and the publication-time check use this algorithm.

This boundary intentionally assigns unrelated historical corruption to explicit integrity audit
and repair. A malformed reachable record still fails validation, while dependency-free candidates
read no existing Task truth. Work therefore grows with the candidate set and relevant dependency
closure rather than retained Project history.

### 10.3 Stage and Commit

The runtime then:

1. calls `ReadyIndex.prepare_submission(operation_id, tasks)` to pre-validate `MAX_SUBSETS_PER_OWNER` (`64`) and persist a write-ahead dirty marker at `ready_v3/dirty/sub_<operation_id>.json` before writing Task truth
2. allocates a contiguous monotonic `queue_rank` block from `scheduling/rank-authority.json` under leaf `rank_authority.lock` (`max_rank + 1 .. max_rank + k` by default, or `min_rank - k .. min_rank - 1` when `position_intent == "front"`), recording `commit_plan.allocated_ranks`
3. writes every Task idempotently with `submission_operation_id`, Fork B+ `placement`, and `scheduling.queue_rank`
4. leaves those Tasks non-claimable while the operation is `preparing` / `committing`
5. verifies that all staged Tasks exactly match the resolved context
6. reacquires the Group lock when grouped and resolves any earlier `pending_submission_commit`
7. creates an operation-owned provisional Group with `creation_operation_id` when the stored plan
   requires it, or validates the existing Group, admission state, and Worker Set preconditions
8. reserves membership sequences and Worker Set changes in Group `pending_submission_commit`
9. persists the same assignments in `commit_plan` and changes the operation to `committing`
10. writes the reserved membership sequence into every staged grouped Task and records Worker Set additions tagged with the operation ID
11. writes the Submission Operation as `committed`; this is the durable submission commit point
12. calls `ReadyIndex.commit_submission(operation_id, tasks)` to publish indexable entries into `ready_v3` under leaf locks (`ready_v3_catalog.lock -> sorted ready_v3_owner -> sorted ready_v3_bucket`), bump `index_revision`, verify membership, and clear only `sub_<operation_id>.json`
13. independently and idempotently advances Group `next_membership_sequence`, clears `pending_submission_commit`, and releases the Group lock

An existing Task ID is reusable only when it already belongs to the same Submission
Operation and exactly matches the stored resolved `TaskSpec` and Task-observation metadata. Any
other collision fails; submission never overwrites Task truth.

Readers treat operation-tagged Worker Set additions as effective only when their
Submission Operation is committed. This provides atomic scheduler visibility without
requiring a cross-file filesystem transaction.

Readers likewise treat a marked Group as effective only when its creation operation is committed.
An existing Group remains visible while a later submission is pending; only that operation's
Worker additions are filtered. An invisible provisional Group still occupies its Group name.
Competing create/control/submission writers reconcile its owning operation under the schema and
Group fences before reuse or mutation; they never overwrite it as though it were absent.

Every operation that later acquires the Group lock first reconciles
`pending_submission_commit`:

- committed operation: finalize Group counters, ensure `ready_v3` publication, and clear the pending pointer
- complete, exact staged truth: finish the commit idempotently
- incomplete uncommitted truth: abort, call `ReadyIndex.abort_submission(...)`, and remove inactive additions
- mismatched truth: mark blocked and refuse unrelated Group mutation

Crash behavior:

- before operation creation: no durable submission exists
- after `ReadyIndex.prepare_submission` / operation creation but before commit: no staged Task is claimable; if aborted before commit, `ReadyIndex.abort_submission` retires any staged bucket entries and deletes `sub_<operation_id>.json`
- **durable-commit invariant:** once Submission truth is `committed` (or unreadable / `OutcomeUnknown`), `ReadyIndex.abort_submission` refuses rollback and never deletes Task truth or clears the dirty marker prematurely; `recover_dirty_markers` or same-key replay completes `ReadyIndex.commit_submission` idempotently
- after provisional Group publication but before operation commit: ordinary readers and schedulers
  expose no effective Group or pending Worker additions; diagnostics identify the owning operation
- after complete staging but before commit: retry or `doctor` may commit idempotently
- after the Submission Operation commit point but before Group or `ready_v3` finalization: Tasks and the
  committed Operation remain durable; retry, `recover_dirty_markers`, or `doctor` reruns finalization
- during `committing`: the Group pending pointer forces completion or abort before another
  Group mutation can overtake it
- incompatible later Group changes: operation becomes `blocked` with an explicit reason
- an abort removes only uncommitted staged truth and inactive Worker Set additions; it may remove a
  provisional Group only when creation provenance matches and no committed foreign truth is lost
- a committed operation is never rolled back into `preparing`
- operation retention must preserve commit proof for as long as a Group refers to it

## 11. Group Control Protocol

### 11.1 Working-set activity and dispatch

All published Groups accept submissions. The Group writer lock orders membership
publication against the cancellation high-water mark. Pause and resume advance the
dispatch epoch. Wake refreshes the shared working-set entry under this same lock.
The ordered published-name index includes every published Group. A separate ordered
subset drives the default list. Neither index authorizes dispatch or recovery.
Activity refresh and expiry use revision-bound, replayable changes. An agent
with qualified time checks only due entries. Incomplete coverage, unsettled
Tasks and outstanding obligations defer that entry behind other due work.
A machine with unreliable time leaves the shared schedule for another agent.
The shared filesystem timestamps each durable activity intent and historical
enrollment. Its metadata clock must use synchronized UTC along with the agents.

Pause behavior:

- sets `dispatch_state = paused`
- increments `dispatch_epoch`
- prevents new claims and new launch authorizations
- does not terminate Attempts whose launch authorization already won
- does not prevent a Group from receiving queued Tasks

### 11.2 Group Cancellation

`qexp group cancel` acquires the Group lock and creates a durable Group control operation
with:

- the current membership high watermark
- whether running termination was requested
- the Group revision and dispatch epoch
- per-Task convergence counters

Creation order under the Group lock is:

1. create the Group control operation in `preparing`
2. append its cancellation barrier and operation ID to Group truth
3. change the operation to `converging`
4. release the Group lock and begin asynchronous Task convergence

For each Task at or below the captured membership sequence:

- queued Task becomes cancelled
- a pre-launch `claimed` Attempt loses its launch gate, becomes cancelled, and releases
  claim and reservation
- an Attempt whose `starting` gate already committed follows running semantics
- default cancellation lets starting/running work finish
- `--all` publishes machine-local termination intent

Tasks appended after the high watermark are not affected.

Each Task convergence transition records `cancellation_operation_id`. For terminating
cancellation, the owning agent records termination acknowledgement and result in Task and
Attempt truth. The operation periodically rebuilds its counters and pending-machine map
from those authoritative records.

Completion rules:

- default cancellation: complete after every targeted Task is already terminal, cancelled,
  or durably classified as already authorized running work
- terminating cancellation: use `waiting_ack` while any targeted starting/running Attempt
  lacks terminal acknowledgement
- terminal acknowledgement includes confirmed termination or a process that had already
  exited and was reconciled terminally
- unknown process state is not acknowledgement and may move the operation to `blocked`

After CLI or agent restart, `qexp group show`, the cancellation command, or `doctor`
reloads the operation and resumes convergence idempotently. CLI pending-machine output is
derived from `pending_machine_acknowledgements`, never from an in-memory command session.
An operation still marked `preparing` is resumable when its Group barrier is durable.
Reconciliation replays missed queued cancellation, pre-launch terminal transition,
and running termination intent before declaring convergence. It reloads operation
truth after acquiring the Group lock, and replay of an older default cancellation
must not clear a later termination request. Local reservation release and lifecycle
hooks follow committed pre-launch transitions after authority locks are released.
`qexp admin repair --project PATH` uses this same replay for active and legacy operation records and
reports rejected or unfinished cancellation as blocked rather than repaired.

An active applicable barrier also fences claim and fresh launch authorization,
before a member's asynchronous cancellation effect reaches Task truth. A completed
operation does not permanently prohibit an independent Task retry. Resuming an
already committed launch under default cancellation preserves its original launch
identity; that exception requires matching `starting` state and launch identity in
both Task and Attempt. It does not apply to a terminating cancellation.

In the isolated canonical Group namespace, cancellation traverses the certified
membership prefix through its fixed high watermark. Each maintenance call handles
one member or one ordered change record under the existing Group and Task fences.
Unconfirmed coverage waits for background discovery; it does not trigger a Task
history scan in cancellation. Other namespaces retain the existing compatibility
path until canonical Group activation. The CLI activates the local agent after
publishing pending canonical cancellation intent so background discovery and
convergence can continue after the command returns.

Each operation persists its membership cursor, change cursor, and per-member
classification receipts. A pending receipt in the operation record commits the
counter change and cursor together; restart finishes that receipt before processing
another member. A pre-effect member intent is not evidence of successful
cancellation. Missing Task truth requires matching completed cleanup evidence;
unexplained absence and partial Task/Attempt transitions cannot certify completion.
Generation invalidation restarts the census while retaining durable receipt
contributions and any pending receipt write. Retained-Task counts can decrease
after cleanup; proven historical cancellation effects remain counted. A cancelled
Attempt records its cancellation operation identity so its own interrupted
pre-launch transition can finish even if journal publication had to invalidate
the generation before that effect.

Retry, claim loss, terminal publication, recovered execution authority, cancellation
effects, and cleanup deletion publish recheck obligations before their covered
effects while holding the Group fence. Lease-only updates do not publish changes.
An interrupted obligation remains unresolved until its transition owner or a typed
settler proves completion or a safe no-effect abort. In particular, retry settlement
can finish or discard the exact ready generation without re-executing the retry
command. Cleanup preserves terminal outcome provenance before deleting Task or
Attempt evidence needed by cancellation.
Matching completed cleanup can settle older obligations for the retired Task
identity; it cannot authorize replay or replacement execution.

Completion requires the fixed membership range, all relevant change records,
receipts, and required acknowledgements to be resolved under the same Group fence.
A durable discovery-generation change invalidates earlier completion proofs.
When change publication fails, a writer must durably invalidate those proofs before
continuing its covered effect; failure of both writes prevents that shared effect.
The change journal remains enabled after its first consumer. Background maintenance
reclaims resolved prefixes only after certifying a conservative minimum consumer
cursor. The scheduling gate's retained-barrier lookup cost remains part of the
full feature's scale acceptance.

### 11.3 Worker Set Changes

Add, drain, and remove operations acquire the Group lock.

Drain:

- changes the worker state to `draining`
- blocks new home and shared claims on that machine
- allows already authorized Attempts to finish

Final removal requires:

- no active Attempt owned by the machine for the Group
- no private queued Task whose home is the machine
- no `queued_home` spillover Task whose home is the machine
- every remaining `queued_shared` Task has another eligible fallback worker

If blockers exist, the operation reports Task IDs and remains incomplete. The user must
rehome, change queued placement policy, offer, or cancel those Tasks explicitly.

Forced removal publishes termination intent but does not bypass queued-work or ambiguous
process safety checks.

After automatic Group authority isolation, new removals use `worker_remove_v2`.
They persist the original worker snapshot and intended draining epoch before any
worker mutation, then publish `draining` with `removal_operation_id`. The operation
also binds the project's canonical directory identity. Preparing replay installs
the drain only if the original worker still matches exactly. Subsequent replay
requires that exact per-worker operation binding; benign role or quota edits do
not invalidate it. Reactivating a worker clears the binding and supersedes the old
removal. Explicitly draining a removing worker also clears the prior binding so
a later remove can create a fresh operation. Draining an already-draining worker
keeps its unfinished removal binding. A latest-operation Group snapshot is
advisory, not ownership authority.

Repeated removal reuses an unfinished bound operation and may escalate
termination, never downgrade it. An explicit removal after a terminal operation
creates a fresh intent and checks current blockers, including Tasks retried onto
the worker after the earlier completion. Finalization publishes the authoritative `removing` state before
archiving the completed operation. Both interrupted drain publication and
interrupted completion remain replayable.

Canonical removal discovers candidates from certified Group membership, one Task
per advance, without enumerating the Task directory. Its initial watermark does
not freeze membership: completion must cover the current committed Group tail,
including submissions committed after draining began. Incomplete or damaged
coverage keeps removal pending; there is no historical-scan fallback. Pending
CLI removals activate the local agent after durable intent publication.

Each removal keeps its census and change cursors together with current sensitive
Task classifications in its durable operation. Terminal history needs no retained
per-Task contribution. Retry, claim, launch, terminal, cancellation, availability
and cleanup transitions publish ordered recheck obligations at their owners.
Lease renewal alone does not publish an obligation. A partial claim or launch
cannot be acknowledged from old Task truth or repaired by inventing execution
authority; the existing owner or a typed proof of completion must resolve it.

Worker policy changes recheck current sensitive classifications in bounded passes,
without restarting the terminal-history census. A shared queued Task is safe only
if another active worker satisfies its fallback constraint and its static GPU
quota can fit the Task. Temporary Group pause or occupied capacity is not a placement-stranding condition. Private and home-only
queued Tasks still require explicit user resolution; forced removal never skips
these checks. A queued Task whose home is draining may still change availability
to resolve the blocker; helper workers must remain active. A detached orphan does
not retain an active claim: its existing explicit retry or proven live recovery
is a fresh journaled transition, not evidence that the old process has stopped.
Termination escalation rechecks existing active claims and waits
for authoritative acknowledgement.

Under the same Group fence, finalization verifies current membership coverage,
the current change generation and tail, current worker policy, the original
worker binding, and absence of blockers or unresolved changes. The authoritative
`removing` publication still precedes operation archival. Once that exact bound
worker is durably `removing`, archive recovery completes the original operation
without resubscribing to later independent Task retries. Current Group status
contains a discovery summary; the operation owns the full sensitive-task state.
A discovery generation change requires a fresh census. A missing Task requires matching completed cleanup
and its terminal outcome witness; unexplained missing records cannot authorize
removal. Background journal reclamation preserves the minimum subscribed cursor;
it never treats an unresolved change as an acknowledgement.

Legacy unfinished `worker_remove` operations have no worker-incarnation proof.
After namespace cutover they become `blocked` with
`legacy_worker_incarnation_unknown`, are retained as history, and make no Task,
process, worker or resource changes. The user may reissue the existing remove
command to establish a new bound operation. This compatibility change was
explicitly approved; it is not a required step for agent restart or running-work
recovery.

### 11.3.1 Canonical Group namespace and rolling activation

Current roots require a completed Group authority journal and its matching
`groups-v2/` directory identity. Pre-isolation roots and unfinished namespace
activation are unsupported. Complete their conversion on the released 1.3.35
bridge before installing 1.4.0. Fresh initialization publishes the isolated
namespace directly. Current enrollment verifies activation rather than migrating it.

Machine agent status exposes `group_authority` separately from local
`recovery_capture`. Reading status verifies fixed activation metadata without
advancing migration. Capture and retained-source release remain independent
recovery obligations; a completed namespace does not certify either one.

Shared recovery registration publication and root admission fencing have one
domain implementation, independent of MachineRuntime construction and capture.
Local ownership first retires any registration rollback snapshot durably; the
shared registration transaction then preserves its exact generation while
publishing `recovery_prepared: true`. Root admission acquires shared registration
ownership before nonblocking schema exclusion, verifies the Project format,
and synchronizes participant fences. Replay repeats the directory durability
barrier after an uncertain commit. Capture completion requires its own proof.

The local process census compares the canonical absolute roots carried by the
supported runner launch protocol; it does not resolve Project or foreign runner
paths while holding its capture checkpoint. MachineRuntime retention and legacy
source retention remain separate ownership domains.

Capture-completion validation reads only target-local fixed metadata and its
ledger identity marker. A retained source's canonical spelling is validated
lexically, without resolving or probing that source; source retention and release
must obtain their own exact evidence. Completion publication therefore does not
reintroduce source filesystem access under local capture exclusion.

Registration CLIs capture shared rollback snapshots and durably publish their
local transaction journal under the same shared registration exclusion. A
shared-only recovery publisher checks journal absence under that exclusion and
completes the fixed local journal-directory durability barrier before converting
version 1. This barrier changes no local records and holds no MachineRuntime
guard. A pending transaction defers conversion until the isolated recovery worker
replays it under machine migration and registry exclusion; it is never ignored or
interpreted as completed recovery. Thus a CLI either snapshots the prepared
registration or publishes a journal that prevents concurrent preparation and is
automatically restored by the restarted agent.

Target checkpoint preparation may retain local metadata before source retention,
but cannot observe writers or certify coverage in that interval. The source hold
transaction owns only the source parent exclusion and source durability effects;
it neither opens the target ledger nor writes target capture. Local process
observation consumes an exact source/target/instance/capture identity and replays
writer intent using target-local I/O only. Completion and generation-transition
checks remain mandatory on every local observation. Hold replay synchronizes the
source directory again; a missing hold after observations cannot be recreated as
if it were an initial enrollment. These boundaries retain the existing capture
and source-hold formats and do not grant admission, cleanup or completion authority.

The runtime validates the shared Project format at the root boundary. The
offline migrator alone interprets historical capabilities and manifest
fingerprints. Upgrade status verifies the current root contract even when
no migration plugin is installed. Binding validation and registration renewal can certify
an empty online upgrade state in the isolated worker. The controller binds that observation
to the exact registration, registry revision and executor epoch. A later observation of a
journal invalidates cached idle state and schedules coordinator discovery. Unavailable
plugins with unfinished work preserve the journal and block admission to that Project.

The selected transition boundaries are:

| Transition / entry | Guards before effects | Durable result and recovery owner |
| --- | --- | --- |
| Recovery admission / `fence_recovery_admission` | Scheduler authority, registration ownership and schema exclusion; participant validation | Shared capability fence; enrollment retries until all participants qualify |
| Capture start/completion / `RecoveryCapture.advance` | Scheduler, registry, binding and schema guards around retention/publication; intermediate slices use retained-storage guards | Capture proof bound to source and generation; capture replay resumes it without releasing the source |
| Group authority / `activate_group_authority` | Current binding ownership, schema exclusion and completed namespace identity | Verification of the existing completed activation; unfinished conversion requires the bridge |
| Source release / `release_source` | Local scheduler and registry ownership, exact capture proof, source-parent guards and responsibility retirement | Existing release intent/receipt precedes hold deletion; source maintenance retries without changing Group truth |
| Group removal / `begin_worker_removal_locked` and replay | Schema/Group locks, canonical namespace identity and worker operation binding | Preparing intent precedes draining; removing precedes operation archive; the shared reconciler resumes or supersedes the operation |
| Attempt terminal transition / `commit_terminal_transition_locked` | Caller-held authority locks and exact Task/Attempt/token applicability | Attempt result precedes claim archive and Task terminal projection; lifecycle reconciliation/doctor repairs partial persistence |

These interfaces are not a universal transaction layer. In particular, Task-save
validation is later than some terminal effects and cannot replace admission
checks at the enclosing transition. Released cached writers do not acquire new
Python guards; their enforced boundary remains the qualified namespace and
writer-floor protocol.

Current isolated roots require the `ready-v2` writer floor; Task persistence
rejects ready state below that floor. Ready repair and empty-index reconstruction derive the minimum writer floor from
durable schema/Group activation metadata, including after loss of ready state. Missing ready state after the ready-v2 schema
publication rejects current Task writes. This is a Task-record persistence fence, not a
general fence for every historical Attempt, claim or cleanup writer.

The 1.3.35 bridge records its directory move in `schema/group-authority.json`.
The exclusive offline migrator verifies its completed phase, Project identity and
directory UUID. Format 7 pins that UUID in `project/group-directory.json` and compares it
with `groups-v2/.authority-identity` and the Project identity. Fresh initialization creates
the same directory and pin directly. A missing or mismatched pin blocks access.
Released writers may have left a shadow `groups/` directory. Group operations use
the pinned directory under existing schema and Group locks.

Initialization, validation, doctor, scheduling and observation use the canonical
namespace. Shared operation records grant no authority by themselves: cancellation
requires the exact canonical barrier, grouped submission finalization requires
the exact pending submission, and versioned removal requires its per-worker and
directory binding. Released cached Group writers cannot mutate the moved truth.

### 11.3.2 Background membership discovery and recovery

Group membership discovery derives locators from committed Submission truth in
the isolated canonical Group namespace. Its identity includes project identity,
canonical Group directory identity, and Group name. It does not authorize Task
mutation, launch, cancellation, or resource release. Those operations retain
current truth checks and their existing authority fences.

The background service projects and qualifies one source incrementally. Recovery
uses three durable boundaries:

- The parser checkpoint retains the source revision, parsing progress and event
  spool. An interrupted, unconfirmed uniqueness audit may restart from the
  completed spool; previously confirmed sources need not be parsed again.
- A source receipt becomes reusable only after validation and referenced output
  durability. Reopening checks the exact source and output revisions. A replaced
  source or invalid receipt cannot count as confirmed membership.
- Each member locator is durable before its publication cursor advances. Replaying
  a member after interruption is idempotent. A conflicting mapping makes coverage
  unavailable instead of replacing the earlier mapping.

Coverage advances only through consecutive verified sequence numbers. Directory
EOF alone proves nothing. Current Group membership tail and pending Submission
finalization determine whether the known prefix covers the required range;
missing members and conflicts remain explicit incomplete states. A locator can
refer to a cleaned Task and does not establish current Task existence or state.

Before committed Submission finalization clears its Group pending locator, it
publishes discoverable membership debt. Submission does not wait for historical
backfill. Before `group-service-v1` activation, background discovery retains its
historical Group and Submission sweeps. The fenced activation in
[the Group service quiescence protocol](qexp_group_service_quiescence.md) performs
the final resumable history capture. After the activation record becomes
`active`, ordinary discovery consumes only the fixed-shard Group service locators
and per-Group debt; it never recreates the historical Submission sweep. Interrupted
debt consumption retains either the debt or an already durable publication.
Source confirmation uses byte/operation slices, while membership publication
uses bounded per-row record operations.

The service runs outside scheduling and renewal paths and does not independently
keep an otherwise idle on-demand agent alive. Stopping the agent requests source
cleanup without affecting running Tasks. Group cancellation and Worker removal
consume this coverage in the canonical namespace. The single Group service
thread visits activated lanes in the repeating ratio two control turns, one
membership turn, and one maintenance turn. It retains at most 64 Group sessions,
16 parser or recovery owners, 16 closing owners, 64 candidates per source, and
256 service descriptors. Excess work stays in the durable locators and is
revisited fairly. Repeated failures back off through 1, 2, 4, 8, 16 and 32 seconds,
capped at 60 seconds. Removed or disabled bindings release owned resources
cooperatively.

One machine turn admits at most one locator, advances one bounded Group operation,
and advances one cooperative close. Source steps retain their 256 KiB,
32-operation and 20 ms soft-deadline limits; Group publication retains its existing
per-record bounds. No Group receives a dedicated thread. These are cooperative
work limits, not a bound on blocking filesystem calls or fsync latency.

Ready classification, scheduler eligibility, availability transitions and dependency
checks use bounded Submission visibility. The authoritative operation JSON remains
the submission commit point. Sources up to 64 KiB are read directly within that
limit, independently of derived-control health. Larger sources use an at-most
8 KiB receipt under `indexes/submission-control/records/`, bound to the operation
ID, resolved shared root and source revision `[0, inode, size, mtime_ns, ctime_ns]`.
The reserved zero avoids treating client-local device numbers as shared identity.
Readers validate the regular source file before and after reading its receipt;
missing truth or replacement cannot be authorized by an old receipt.

Group-service activation applies the same 64 KiB direct-source boundary while
bootstrapping retained Submission Operations, including authoritative sources
reached through the submission-control pending namespace. A larger valid source
is projected in chunks no larger than 64 KiB. Its lexical and structural progress
is checkpointed against the regular-file revision, namespace and operation ID.
the complete checkpoint has a canonical integrity checksum and is rejected if
any persisted field changes. Checkpoint and source descriptors are opened
no-follow and nonblocking, then verified as regular files before reading. Thus a
nonregular obstruction cannot hold activation locks while waiting for a peer.
The activation directory cursor does not advance until projection and any
required locator publication are durable. Source replacement discards stale
projection progress and restarts at byte zero. The 256 KiB migration-slice I/O
budget remains independent of total source size, so a source may require several
slices. No slice retains the complete source, Task-spec array or unrelated scalar
values.

The 64 KiB value is therefore a whole-record/chunk boundary, not a maximum legal
Submission size. The 16 KiB locator and ordinary metadata limit does not apply to
Submission sources. Locator, activation, Group-control, cleanup, schema, and
registration records retain their narrower family-specific bounds.

A released coordinator that misclassified either a 16--64 KiB regular
Submission as exceeding the 16 KiB metadata limit or a larger regular Submission
as exceeding the 64 KiB direct-read limit may retry only that exact activation
failure. Under the upgrade and schema locks, the patched coordinator verifies
the canonical Submission path, regular-file type, matching historical size
boundary, and the existing post-fence `building` activation state before
restoring the same phase to runnable. It preserves audit, cursor, generation,
fence, and work evidence; the next ordinary slice re-reads or streams the source
and must still validate its JSON and selected Submission fields. Other
deterministic failures remain repair-required.

#### Upgrade progress publication

The optional upgrade-journal progress envelope is a permanent tolerant-reader
contract, independent of activation truth and admission. It introduces no new
required capability, fleet barrier, or temporary compatibility lifecycle. The
normal deployment remains package installation and one-machine-at-a-time agent
restart, with running Attempts preserved.

The Group-service plugin owns namespace eligibility, inventory, ordinal recovery
and byte evidence. The coordinator and CLI interpret only the generic version-1
envelope. `completed_units` counts fully processed eligible sources in one scan
epoch; `inventoried_units` counts matching entries in a separate bounded pass.
Cookies, activation revisions, `work_items` and retry counts remain diagnostic
values and are never interpreted as ordinals. No manifest of source names is
retained. Inventory reads metadata only, shares the existing one-record,
128-metadata-operation and 256-KiB slice limits, and may take at most one
inventory-only turn between eligible activation turns.

An epoch binds activation generation, namespace and canonical directory revision.
A new binding discards previous counts and totals. Recovery at a nonzero cursor
captures a fixed revision-bound target cookie and replays inventory from the
beginning using equality, never numeric cookie ordering. A validated chain of
later activation steps can reconcile that captured ordinal while activation
continues. Unreachable targets, changed revisions or unprovable advancement keep
the count unavailable. Activation completion never waits for inventory or starts
extra inventory after completion. Byte evidence comes only from a validated,
durable source checkpoint bound to source identity and regular-file revision.

Publication follows three boundaries: save the existing in-flight journal first;
commit authoritative activation/checkpoints under existing exclusions; publish
the progress envelope and witnesses in the resulting journal save. Witnesses bind
the containing journal revision, scan identity, authoritative activation revision
and opaque cursor, and any source-checkpoint identity. Every save changes the
containing revision; a save without revalidated progress cannot renew its binding.
Status rejects malformed, stale-bound or in-flight observations without changing
migration safety state. It does not inspect source checkpoints or directories to
validate progress. A crash between commits leaves observation unavailable until
bounded recovery reconciles authoritative truth; it never replays a missing count
increment as migration work.

`progress.last_progress_at` changes only for durable semantic advancement. Inventory,
ordinal reconstruction, journal bookkeeping and lock probes cannot refresh it.
When the original semantic time is unknown, recovery publishes null. Status still
exposes the existing top-level journal-update timestamp for diagnostics.

Supported released coordinator saves increment the journal revision even when
they preserve unknown fields, invalidating earlier publications. Production
Group-service advancement uses that coordinator boundary. Current direct activation
helpers also acquire upgrade exclusion and invalidate an existing journal before
mutation. These helpers are not an operator migration interface; any alternate
writer that bypasses journal invalidation cannot share a published snapshot contract.
Mixed-version observation must remain unavailable on such a path without blocking
activation or admission.

An advance invocation acquires Project upgrade exclusion before schema exclusion.
Writable discovery uses the same nonblocking upgrade exclusion, including first
journal creation, and rechecks durable state after acquisition. Busy discovery
remains pending until a later bounded probe can establish applicable work.
The upgrade-lock loser rereads the journal once and performs no journal save.
Its separate invocation result contains `slice_committed`, `contended_lock`,
`next_probe_at`, `observed_progress` and `delta`, plus invocation-local
`meaningful_progress` and the committed slice's `migration` and `phase`.
These fields are published only after the journal commit and do not alter the
closed worker transport or persisted journal format. A schema miss retains existing
durable waiting behavior. Only matching semantic epochs and source identities can
establish observed advancement; timestamps and journal revisions alone cannot.
Invocation waiting never replaces durable intervention or admission-safety state.

Large-source publication durably records pending responsibility before preparing
the source. After the source temporary file is synchronized, its intended state
and inode/size/mtime witness are synchronized in the pending record before rename.
The source rename and parent-directory barrier precede receipt publication and
pending retirement. A crash after rename can reconstruct the receipt from the
matching witness without parsing retained specifications. Failed derived writes
leave discoverable repair responsibility and do not undo committed truth. Small
source publication retains its single authoritative atomic write.

Fresh roots initialize active control state. Existing roots automatically capture
Submission sources on an independent registered-project background worker. Source
capture reads and processes at most 64 KiB per step, retaining revision-bound
parser checkpoints of at most 512 KiB. Compatible full-source reads remain allowed
during initial building and explicit exceptional rebuild. On active roots, a large
source without matching proof queues repair and temporarily withholds that
candidate; routine admission never falls back to full parsing. The worker rotates
projects, obeys binding write eligibility and backs off when no pending work exists.
It does not run on the renewal or supervision loop.

`qexp admin check --project PATH` reports `submission_control.state`; damaged activation metadata is
reported as unavailable. `qexp admin repair --project PATH` requests a background recertification
under the maintenance lock without changing Submission, Task or Attempt truth.
This receipt protocol removes the known bulk-source payload-read dependency;
whole-machine latency and I/O qualification remain separate acceptance evidence.

### 11.3.3 Discovery metadata maintenance

Maintenance runs on the background discovery worker, outside scheduling and
renewal. A `maintenance` Group service locator admits its four bounded lanes:
resolved change prefixes, completed cancellation receipts, confirmed-source
audit scratch, and obsolete change journal generations. Each step processes one
directory entry, event, or deletion; recursive bulk removal is forbidden. Its
identity-bound quiescence checkpoint survives eviction, and the shared locator is
acknowledged only after a complete pass proves no eligible debt remains. Failure
preserves retryable responsibility and a bounded diagnostic. Unchanged idle
visits do not rewrite diagnostic records.

Journal reclamation scans the existing active Group-operation directory across
steps. A complete pass requires unchanged directory identity and revision,
unique operation identities, valid records, and final verification under the
schema and Group writer fences. The active directory is synchronized before
certifying absence; an unavailable active namespace is not an empty subscriber
set. An uncertain subscriber prevents reclamation.
Concurrent active-operation replacement may delay certification; consumers and
new writers continue independently. The certified bound is the minimum observed
cursor, capped at the journal tail captured before the pass. Existing same-generation
consumer cursors only advance, and new consumers start at the current tail, so
later subscriptions cannot invalidate that bound. Producers do not enumerate
subscribers.

`rechecks/retention.json` is an additive, identity- and generation-bound record.
Its absence means no prefix has been retired. Before deleting one resolved event,
maintenance durably advances its retirement floor; it fsyncs the containing
directory after unlink and then advances its deletion cursor. Restart retries
an authorized pending deletion. An unexplained missing event above the floor
is corruption, and an in-flight event stops reclamation. Reads below the floor
fail explicitly; a late resolution of an already retired ticket is idempotent.
Generation invalidation revokes old tickets and resets the current retention
position. Generation authority uses equality with `state.json`, not numeric UUID
ordering: missing-state recovery can select a numerically smaller fresh UUID.
Any noncurrent retention sidecar is logically reset to zero. All positive
noncurrent generation directories may be reclaimed under the writer fence,
including an unpublished directory prepared by an interrupted invalidation.
Invalidation recreates and synchronizes that directory before publishing state;
no ticket or obligation is reachable from an unpublished generation.

Cancellation receipts are reclaimed only after a regular archived operation
record proves exact Group/operation identity and completion and its active path
has durably retired. The archive and its outcome counters remain intact. Active
or damaged operation evidence retains its receipts.

Source completion publishes a durable cleanup debt before retiring its active
source locator. A one-time, bounded index-only capture also finds receipts created
before cleanup debt publication was available. Its identity-bound completion
marker prevents repeated retained-source scans; interruption restarts that
exceptional capture, and concurrent namespace changes prevent premature completion.
New source completion continues publishing its own debt throughout capture.
Maintenance validates the immutable source receipt and takes the
source lock before deleting temporary digest files and audit runs. It preserves
member slots, publication cursors, source receipts, event spools, and positional
reference files needed by direct member lookup. Thus retained membership storage
still scales with retained committed membership; this maintenance does not
compact away cleaned Task membership. Task history pagination has a separate
observation index and maintenance worker, specified below.
Bad individual cleanup jobs retain their proof and diagnostic while enumeration
continues to later jobs. Directory symlinks are rejected before deletion.
Interrupted deletion resumes from the remaining debt without parsing historical
Task payloads or discarding the last recovery locator.

### 11.4 Single Task Cancellation

`qexp cancel <task-id>` acquires Group then Task lock for a grouped Task, or only the
Task lock for an ungrouped Task.

Behavior:

- queued and unclaimed: change Task projection to cancelled
- claimed before launch authorization: install cancellation intent, cancel the Attempt,
  and release claim and reservation
- starting or running: persist `terminate_running = true`; only the owning machine agent
  may signal and reconcile its local process
- terminal Task: return the existing terminal result idempotently
- blocked orphan: do not claim termination succeeded; require recovery or explicit local
  confirmation

The CLI reports pending owning-machine acknowledgement. It never sends a signal directly
to a remote PID.

### 11.5 Queued Placement Changes

A user-authorized placement change is accepted only while the Task is queued and has no
active claim. It acquires Group then Task lock and validates:

- the new home is a claimable non-draining Group worker
- fallback scope does not exceed the Group Worker Set
- changing private to spillover is explicit user intent
- an agent-initiated transition changes queue scope only and never broadens policy

All queued availability changes use the same durable operation path:

1. acquire Group then Task lock, or only Task lock for a standalone idempotent change to private placement
2. resolve an existing active or archived operation, or write
   `operations/availability/<operation-id>.json` in `prepared` state only when neither exists
3. re-read Task truth and validate submission, projection, claim, cleanup, cancellation, Group,
   home worker, and helper worker state
4. commit at most one Task revision when policy or queue scope changes
5. write deterministic `task_availability_changed` audit event
6. update or remove `indexes/offer-deadlines/<task-id>.json`
7. mark the operation `completed`

Unfinished operation truth is stored in the type-specific `active/` directory. Completion first
publishes terminal history at the stable operation path and then removes active truth. Regular
agent maintenance streams at most 64 active availability, Group cancel, and cleanup records of each
type. Maintenance resumes from the active-directory cursor and does not enumerate completed
operation history.

If Task truth is committed but audit or index writing is interrupted, the operation remains
replayable. Agent startup and `qexp admin repair --project PATH` reconcile incomplete availability operations
and rebuild advisory deadline indexes from Task truth.

Supported actions:

- `share_now`: private or spillover policy becomes spillover, helper scope is committed, and
  queue scope becomes shared.
- `share_after`: policy becomes spillover but queue scope remains home until a bounded deadline
  is proven elapsed.
- `keep_local`: policy becomes private, queue scope becomes home, and delayed offer state is
  cleared.
- `manual_offer`: queue scope becomes shared only when policy is already spillover.
- `elapsed_offer`: queue scope becomes shared only when creator/evaluator clock evidence proves
  the persisted deadline elapsed.

An active Attempt rejects placement mutation; any future-Attempt override requires a separate
product contract.

## 12. Offer Protocol

The first release supports exactly:

- `qexp task availability set <task-id> --sharing spillover`
- `qexp task availability set <task-id> --sharing spillover --offer-after <duration>`
- `qexp task availability set <task-id> --sharing spillover --fallback-machines <machine>`
- `qexp task availability set <task-id> --sharing private`
- `qexp task availability set <task-id> --offer-now`
- persisted `after_seconds` eligibility

The manifest does not accept `on_overload`, `min_local_wait_seconds`,
`max_offer_per_cycle`, or `cooldown_seconds` in the first release.

`after_seconds` is either `null` or a non-negative integer. On new submissions, bare `spillover`
(`offer.after_seconds` omitted or `null`, or CLI `--sharing spillover` without `--offer-after`)
enters `queue_scope = "shared"` immediately at submit time without requiring clock proof;
zero (`after_seconds: 0`) queues on home and permits elapsed-offer evaluation after commit,
subject to conservative clock proof and authoritative checks. Existing persisted tasks that
previously queued in `home` with `after_seconds = null` retain manual `--offer-now` behavior
and are never re-interpreted retroactively.

Task commit persists:

```text
queued_home_at
offer_eligible_at = queued_home_at + after_seconds
```

The advisory deadline record lives at
`indexes/offer-deadlines/active/<home-machine>/<utc-hour>/<task-id>.json`; the flat path remains an
exact compatibility locator. Each evaluator scans across home directories and due UTC-hour
buckets. The scanner yields at most its caller's record limit (default 64); normal maintenance
processes one advisory candidate per cycle. A call permits at most `max(64, limit * 8)` directory
read attempts across home, bucket, and record levels, counting future or irrelevant entries and
end-of-directory reads. Each visited home receives at most eight reads within that budget and
yields its turn on quota exhaustion or a returned candidate. No Task enumeration or full home
or bucket materialization is required. Each bounded directory read skips at most two dot entries,
so raw directory-entry work is also bounded by three times the read budget. Removing the final
record removes its empty bucket. Synchronization
compares the complete payload first and does not rewrite or fsync unchanged content.

The local version-3 root cursor saves the next home position. Separate per-home checkpoints
are loaded and saved lazily, retaining bucket and record positions. Both checkpoints are
persisted before yielding a candidate, so even a caller stopping immediately resumes at the
next home. A home selected on the last available read is deferred to the next call rather
than losing its turn. End of the root sweep resets the root cursor. A call with no candidates
may wrap at most twice within the same shared budget, allowing retained candidates to be
rechecked after an unproven offer without an extra idle cycle. Once it has yielded a candidate,
root EOF ends that call to avoid duplicate candidates in one traversal. End of a home's
bucket list resets that home's checkpoint and ends its turn. Missing directories or vanished
entries are skipped. Replaced home or bucket identities reset their checkpoints. Directory
cookies are advisory: entries inserted behind them are revisited after wraparound. Symlinks at
every scanned level are rejected. Obsolete local cursors restart from a bounded checkpoint
without rebuilding shared indexes.

For a fixed finite set of homes, each sweep gives every home a finite turn regardless of
continued appends within another home. For a fixture containing only `H` home directories
at the root and budget `B`, a sweep costs at most
`9 * H + 1` directory reads (one home entry plus eight reads per home, and root EOF).
A deterministic fixture with a due candidate reachable in two reads (one due bucket and one
record) therefore discovers it within `2 * ceil((9 * H + 1) / (B - 1)) + 2` calls from a fresh
cursor. This conservatively allows a full second sweep if the first turn is cut short by the
total budget, as well as last-read deferral and root EOF. Larger home-local prefixes resume
over later turns.

Any active Group worker may scan due-time indexes, but the index is advisory. Offering
acquires Group then Task lock and validates authoritative Task truth:

- Task is committed
- Task projection is queued
- queue scope is home
- no active claim exists
- sharing mode is spillover
- manual request is authorized or conservative creator/evaluator clock proof establishes
  that `offer_eligible_at` has elapsed
- grouped Task home membership is active or draining; the home evaluator may be draining,
  but a different evaluator must be an active worker in the Task's Group
- ungrouped work may only be evaluated by its home, preserving local-only claim behavior

New elapsed probes validate evaluator membership under those locks before creating a
durable availability operation. Rejected advisory records from another Group or a draining
helper create no blocked journal or maintenance obligation. Verified completed-operation
replay remains idempotent even if the original evaluator subsequently drains.

The winning transition sets queue scope to shared and records reason, actor, and time.
It does not assign execution placement or broaden the fallback claim constraint.
Repeated offers succeed idempotently without increasing Task revision. A concurrent claim,
cancel, cleanup, worker drain, share, unshare, manual offer, or elapsed offer linearizes
through the same Task lock and only one state change can win.

Heartbeat staleness does not bypass `after_seconds` in the first release. Automatic
overload and heartbeat-based early offering require separate future contracts.

## 13. Claim and Launch Protocol

### 13.1 Machine-Agent Cross-Project Selection

A machine agent scans only enabled registry bindings. For each binding it builds a project-local
`RootConfig` and applies the existing project eligibility, lock, claim, lease, and fencing
protocol without changing their semantics. Candidate selection is advisory; only the winning
project-root claim authorizes execution.

Before normal cross-project selection, the agent performs a no-side-effect primary-demand probe
over every enabled binding. The probe uses an independent advisory cursor; it never advances an
ordinary dispatch cursor, creates a reservation, or changes Task truth. It reports one of
`runnable_now`, `waiting_for_aggregation`, `no_primary_demand`, or `unresolved` for the machine.
The first two results, and `unresolved`, prohibit new borrow admission. `unresolved` covers an
incomplete budgeted traversal, unreadable required truth, and ready-index mutation while probing.
Only a complete traversal whose start and end ready-index revisions agree may report
`no_primary_demand`. Structurally impossible candidates are diagnosed and skipped rather than
permanently blocking borrow.

When primary demand is absent, eligible primary and borrow candidates use separate deterministic
fair rounds: the primary layer is always exhausted or blocked before borrow is considered, and
either layer skips a candidate whose Group usage has reached its finite GPU limit. Role
selection occurs only after existing Group, Task, and placement authorization. This is not a
project priority, quota, preemption, or capacity reservation feature.

Within each layer, bindings are sorted lexically by stable project ID. The persisted dispatch
cursor identifies the next starting binding. Missing or unknown cursor state starts at the first
sorted binding. One round visits each binding at most once and permits at most one successful
claim per project. The agent continues after a project has no candidate, lacks capacity in the
machine-wide reservation set, has an inaccessible working directory, or loses its project claim.
If capacity and the work budget remain after a round, the successor of the last successful binding
starts another round. After dispatch, the cursor persists that successor; after a full round with
no successful claim, it persists the successor of the starting binding.

After ready-index activation on legacy `cursor_v1` Projects, project selection uses a persistent
project cursor and candidate selection uses one persistent cursor for each project and queue scope.
On `ranked-queue-v1` Projects (gated by `required_capabilities: ["task-events-v2", "ranked-queue-v1"]` and fenced
during opt-in activation by `"ranked-queue-activating-v1"`), candidate selection uses the sidecar
`<project>/.qexp/ready_v3/` `(owner_key, eligibility_key, lane, width)` bucket index ordered by
numeric signed `(queue_rank, task_id)` with byte-bounded (<64 KiB) pages, `<project>/.qexp/scheduling/rank-authority.json`
guarded by leaf lock `rank_authority.lock` (repaired under exclusive `schema_lock`), lock-owned
write-ahead dirty markers (`ready_v3/dirty/<op_id>.json`), bounded emptiness witnesses (carrying
`index_revision`, `rebuild_generation`, `owners_revision`, `owners_digest`, `groups_digest`, and
activation watermark), and versioned Project-I/O protocol payloads (`ready_v3_bucket_entry` /
`active_gather_target`) that reject cross-model replay. On `cursor_v1` Projects, a marker name is
`<task-id>.<ready-generation>.json`. Writers allocate markers into monotonically numbered partition
records with 64 durable slots. Allocation reserves a slot under the ready allocator lock, releases
that lock, and performs shared Task/Submission I/O afterward; the allocator lock is never held while
waiting for a shared object lock. A partition is sealed when all slots have been allocated and is
removed after every marker and reservation has drained. Active partition IDs are stored in linked
catalog pages of at most 64 IDs. The candidate path reads one catalog page and one partition record,
then opens marker paths named by that record; it never discovers candidates with an unbounded
directory glob. The cursor record contains exactly:

```yaml
cursor:
  schema_version: 1
  project_id: str
  machine_name: str
  queue_scope: home | shared
  catalog_page: str | null
  partition: str | null
  after_name: str | null
  revision: int
```

Catalog pages and partitions rotate from the durable successor links. Within a partition, markers
are traversed in their durable append-only slot order (yielding a submission-order preference among
admissible tasks) and resume strictly after `after_name` (falling back to slot `0` if `after_name`
is absent, such as from a legacy cursor); reaching the end clears
`after_name` and advances the partition. The cursor advances for every inspected marker,
including stale, corrupt, temporarily ineligible, and claim-race records. This prevents one bad
candidate from pinning progress. Cursor writes are advisory and may repeat work after a crash;
authoritative claim fencing prevents duplicate execution.

Each direct dispatch invocation may buffer the current catalog page and partition for each route.
An absent initial catalog is also cached for that invocation; the next invocation probes again
so newly published routes remain discoverable.
It charges each examined slot to its record budget, including retired or previously inspected
candidates. On exit it conditionally persists the last examined position for each route, provided
the projection and observed cursor still match. A crash can replay an examined prefix. Failure to
persist advisory progress preserves the dispatch result for tasks already launched.

The project index state gates discovery before any candidate scan:

- `absent` and `building` retain bounded legacy Task discovery so pre-cutover queued work remains
  live;
- `active` uses only ready catalog, partition, and marker records for ordinary new claims;
- `degraded` permits control, recovery, maintenance, terminal convergence, and repair, but rejects
  new claims for the affected project.

A permanently stale marker is classified against authoritative Task and Submission truth twice:
once during candidate handling and again immediately before exact-generation deletion. A corrupt
active marker or catalog/partition record degrades the project instead of falling back to Task
discovery. A temporarily unavailable or machine-ineligible marker remains in the index and still
advances candidate progress.

The durable index state has one revisioned record:

```yaml
ready_index:
  schema_version: 1
  state: absent | building | active | degraded
  writer_capability: ready-v2  # null only while absent
  revision: int
  build:
    build_id: str
    phase: inventory | backfill | audit | completed
    is_repair: bool
    watermark:
      page_count: int
      task_count: int
      captured_at: str | null
      is_complete: bool
    cursor: {page: int, offset: int}
    audit_cursor: {page: int, offset: int}
    processed: int
    repaired: int
    stale_removed: int
    started_at: str
    completed_at: str | null
  degraded_reasons: [str]
  updated_at: str
```

`degraded_reasons` keeps its list shape. Writers introduced in 1.3.16 persist only the bounded
v1 diagnostic form:
`<prefix>;v=1;reason=<reason-code>(;<key>=<value>)*`. `v` and `reason` are fixed first; all
other keys are unique and sorted, and values use RFC 3986 percent-encoding. Every new reason has
`reader_machine` and `reader_version`, is at most 1024 UTF-8 bytes, and state records retain at
most 32 distinct reasons. Dynamic values are allowlisted, length bounded, and may carry a
`truncated_fields` marker; arbitrary exception messages, paths, commands, environment values, and
payloads are never persisted.

Status and admin diagnostics display canonical v1 reasons and a bounded allowlist of the pre-v1 reason forms.
Unknown v1 or historical values are represented only by a SHA-256 digest placeholder. A malformed
or unreadable state record is fail-closed as `degraded` and is reported with a synthetic
`ready_state_invalid` diagnostic using only the allowlisted exception type, errno, or JSON line and
column. Strict mutation and repair reads reject a non-list or non-string `degraded_reasons` field
and do not overwrite that state.

`qexp admin repair --project PATH` captures `prior_degraded_reasons` after its active projection audit has persisted
new findings and before starting ready-index rebuild. The active state may clear its durable
reasons after a successful repair, while the returned evidence snapshot remains available to the
caller. During the 1.3.16 to 1.3.18 compatibility transition, older free-text values remain
read-only display input; they are never rewritten or appended to.

The first current-generation dispatch cycle with free GPU capacity installs the schema writer gate,
commits `building`, and streams the legacy Task-name watermark into immutable pages of at most 64 IDs.
The inventory stream has bounded memory but may perform one complete legacy directory pass; this is
the final history-sized operation and is never used after activation. Each later maintenance slice
opens at most 64 exact watermark Tasks and commits the resulting page/offset cursor at the slice
boundary. A crash may repeat at most one bounded slice safely. Writers operating after `building`
begins publish the new marker before Task truth, so Tasks created during watermark capture need not
be members of the legacy watermark.

Ready reservations created by current writers carry a random `publication_token` and a
`publication_state` of `pending` until the marker, derived candidate projections, and authoritative
Task generation have been written. The writer then atomically changes the reservation to
`committed`; readers treat reservations without these fields as legacy committed records. A slot
whose marker is absent or unreadable is unresolved and is retried a bounded number of times with
the exception type and storage error retained in the in-memory diagnostic. If the retries are
exhausted, the cursor advances past that slot for the current slice so another candidate can run;
the project is not degraded solely for a transient marker read. Once Task truth is durable, a
reader may complete a still-pending reservation commit idempotently. A committed reservation with
a persistently missing or malformed marker remains a confirmed projection defect and follows the
normal `degraded` repair path.

Backfill creates a new generation for every queued Task whose current marker is missing, corrupt,
or unreachable from its reservation, partition, and catalog. Non-queued Tasks have any current
marker retired. A second bounded pass audits the same watermark. Activation requires the audit to
finish, the schema gate to remain installed, and every recently active machine agent to advertise
`ready-v1`; otherwise the project enters `degraded`. The single `state: active` replacement is the
cutover point. Ordinary active scheduling never reads build pages or falls back to Task history.

`qexp admin repair --project PATH` first audits an active projection. On damage it commits `degraded`, moves the
advisory home/shared marker trees, catalogs, reservations, allocators, and cursors beneath the new
build's `replaced-projection/` directory, and rebuilds from Task truth. The move preserves forensic
evidence and never moves or rewrites Task, Attempt, Submission, claim, or GPU-reservation authority.
Repair uses the same 64-record cursor slices and restores `active` only after the final audit.

### 13.1.1 Portable Work Slice Contract

One scheduling work slice has environment-independent hard bounds:

- at most 64 candidate, deadline, Attempt, and durable-operation records combined are inspected;
- at most 64 authoritative Task JSON records and 64 Attempt JSON records are read;
- at most 256 counted filesystem operations are initiated;
- at most 256 reservation records are enumerated before the slice yields;
- at most 256 in-memory candidate descriptors and one scheduler diagnostic snapshot are retained.

The limits apply per slice, not per project, and are never increased by local benchmarks. Capacity
reconciliation may consume the reservation-record allowance before candidate selection. A full
machine performs no ordinary ready-candidate Task reads; it may still read exact Task/Attempt truth
referenced by active reservations and due control operations.

Each slice starts with `deadline = monotonic_ns() + 50_000_000`. Before starting each independent
record, the scheduler checks both count allowances and `monotonic_ns() < deadline`. It never starts
another record after either boundary is reached. The deadline cannot interrupt one synchronous I/O
already in progress. Heartbeat and authority renewal remain on their independent control threads.

Isolated ready-candidate and demand scans charge prerequisite reads to the slice. Each visit
checks at most eight dependency edges before yielding to other candidates. A disposable
machine-local cursor binds partial progress to the binding, scan purpose, Task revision,
ready generation, and ordered dependency IDs. An incomplete check cannot prove absence of
demand or authorize a claim. Claim still checks all direct prerequisites under the existing
locks. The first prerequisite record reserves its schema lookup with its edge reads. A slow
schema lookup can finish that admitted record, and subsequent records require fresh budget.
New partial progress incrementally expires machine-local cursors untouched for more than
24 hours. Loss of a cursor restarts the advisory scan.

An initial terminal observation, changed evidence, and pending publication retain authority
priority. After exact shared proof and local convergence, identical evidence is rechecked
with exponential spacing from five seconds to five minutes. A due repeat enters background
admission and yields one grant to pending dispatch on the same binding. It then
participates in ordinary background rotation even under continuous dispatch demand.

The disposable in-process adaptive batch state starts at 4 records, has minimum 1 and maximum 64,
and is not persisted. For positive record duration `sample`, it maintains:

```text
estimate[0] = sample
estimate[n] = max(ceil((3 * estimate[n-1] + sample) / 4), sample)
target = clamp(floor(50_000_000 / estimate[n]), 1, 64)
```

If `target` is below the current batch, shrink immediately to no more than both `target` and half
the current batch. Growth requires three consecutive observations with a larger target and then
adds exactly one record. Any slowdown resets the growth streak. Delay, error, or corrupt-record
outcomes still consume the inspected-record allowance and advance the cursor. When due work remains
after yielding, the agent schedules an immediate continuation after giving control threads an
execution opportunity; it does not wait a complete agent loop interval.

Diagnostics use monotonic durations and count, at minimum, `maintain_project`, `offer_due_tasks`,
`run_dispatch_cycle`, reservation enumeration entries, and authoritative Task JSON reads. They are
machine-local, replaceable observations and never scheduling truth. The latest snapshot is persisted
at most once per 30 seconds so observation does not add a durable write to every cycle. Wall time is
diagnostic only; portable regression acceptance is based on operation counts and bounds.

### 13.1.2 Machine-Wide Resource Gate

Before ordinary Task discovery, the machine agent forms a trustworthy capacity snapshot:

1. under the machine reservation lock, expire ordinary unattached provisional records and snapshot
   active reservation identities; an executor-owned offer with an unresolved request remains
   occupied regardless of its ordinary TTL;
2. release the machine lock and verify each active record through its stable project binding and
   exact Task and Attempt identity;
3. reacquire the machine lock for any retag or release and apply it only when `reservation_id`,
   `acquisition_id`, `project_id`, `task_id`, `attempt_id`, `fencing_token`, and GPU IDs still match
   the original snapshot;
4. form a second lock-consistent snapshot containing active occupancy, ordinary unexpired
   provisional occupancy, and every unresolved executor-owned offer regardless of ordinary TTL;
5. enter ordinary Task discovery only when that final snapshot contains visible free qexp GPUs.

Shared Task or Attempt I/O is never performed while holding the machine reservation lock. A missing
or unreadable project binding, malformed identity, blocked Task, or otherwise unverifiable ownership
retains the reservation and is counted as isolated; uncertainty is never converted into free
capacity.

When a capacity observation spans both lanes, it reads GPU and CPU reservations under
separate, unnested locks. The CPU lane returns policy and occupancy from the same lock
acquisition. Isolated dispatch collects reservations before observing GPU policy, then
reads the CPU lane again so concurrent releases and acquisitions affect candidate probing.
Borrow verification collects fresh evidence at each verification boundary.

A borrow admission linearizes against this trusted capacity snapshot. Primary work submitted or
offered after the completed probe is observed in the next scheduling decision and does not revoke
an already-created borrow reservation.

The no-primary-demand result remains valid only through the existing borrow
authorization boundary. Every enabled binding contributes either established
demand absence or an unresolved block in its resource lane. Explicit registry
disablement ordered before claim commit removes that binding from later claim
and demand eligibility, but not from reservation accounting or supervision.
Disable ordered after claim commit does not revoke the claim or add a launch
gate. Re-enable invalidates no-demand evidence from the disabled interval and
does not preempt an existing borrow Attempt.

Machine-agent recovery of `starting` Attempts is driven only by the final active-reservation
snapshot. It opens the exact project Task and Attempt and requires the reservation ID, Attempt ID,
fencing token, machine, claim, and launch state to agree before replaying the existing launch gate.
The machine-agent path does not scan the Task directory to find `starting` Attempts. The standalone
project scheduler retains its legacy scan while the ready index is `absent` or `building`, switches
to ready-only discovery at `active`, and fails closed for new claims at `degraded`.

At zero free capacity, heartbeat and authority threads continue independently and project
maintenance still processes its current durable responsibilities, while `run_dispatch_cycle` is not
called. Phase diagnostics separate `recovery.reservation_reconciliation`,
`recovery.starting_attempts`, `maintenance.project`, and `scheduler.work`, and include trustworthy
reservation and visible/reserved/free GPU counts.

Scheduling runs immediately at machine-agent startup. A cycle observes the current binding
revision before project selection. Capacity released by recovery, maintenance, or a completed
claim is reused by the next fair round without waiting for the loop interval; a ready marker written
by local maintenance is therefore visible to the work plane in that same cycle. If no local event
continues work, the existing loop interval is the correctness-preserving idle probe for remote
markers and later binding changes. No filesystem notification facility is required.

The candidate working directory must be locally readable and searchable before claim. Failure
is a per-project diagnostic and does not prevent other bindings from dispatching. A later launch
failure follows the normal fenced terminal-compensation path.

### 13.2 Eligibility

Before reserving capacity, an agent verifies advisory eligibility. Before claiming, it
must revalidate under authoritative locks:

- Submission Operation is committed
- Task is queued and unclaimed
- Group dispatch is active, if grouped
- machine is an `active` or `borrow` claimable Group worker
- home queue is claimed only by home machine
- an ungrouped private Task is claimable only by its resolved home machine
- shared queue claimant is allowed by Worker Set and fallback constraint
- Task requires no more locally reservable qexp GPUs than available

For a borrow Worker, eligibility additionally requires a `no_primary_demand` probe result. Every
grouped Worker role requires a successful atomic GPU-limit reservation. A Task requiring more
GPUs than the finite limit is ineligible for that Worker but remains eligible elsewhere when
placement allows it.

### 13.3 Provisional Reservation

The agent creates a local provisional reservation keyed by an acquisition ID.
It must not reserve more Tasks than it can promptly launch.

`reserve_admitted` is the only grouped admission API. While holding the machine reservation lock,
it expires ordinary unattached provisionals, aggregates active GPU IDs, ordinary unexpired
provisional GPU IDs, and every unresolved executor-owned offer for the same
`(project_id, group_name, machine_name)`, checks the finite GPU limit, and writes the provisional
record atomically. Group and Task truth are re-read under Group -> Task locks before this call; the
reservation lock performs no shared Group/Task I/O.

If shared-lock acquisition is delayed beyond the provisional TTL, the agent releases and
restarts acquisition rather than extending capacity indefinitely without ownership.

An offer prepared for a Project I/O executor claim is the sole exception to ordinary TTL expiry.
It carries the exact `executor_epoch` and `request_id` and remains occupied while worker liveness or
the shared-mutation outcome is unknown. The controller may release it only after PID/start-time
absence is proven and exact shared Task/Attempt/claim evidence proves the mutation did not commit.
If the mutation committed, the existing attach or compensation protocol consumes the offer. Old
agents must never observe this state in a supported downgrade because executor quiescence is a
precondition.

### 13.4 Global Claim

For a grouped Task, the agent acquires Group then Task lock. It validates eligibility and
updates Task truth in one revision:

1. allocate `attempt_number = next_attempt_number`
2. derive a deterministic Attempt ID from Task ID and attempt number
3. increment `next_attempt_number`
4. set the current Attempt ID and number
5. increment `fencing_epoch`
6. create `active_claim` with `launch_state = claimed`
7. record queue origin, machine, reservation ID, token, and lease
8. project Task as running for user-facing active-work counts

The agent then creates the Attempt record idempotently in `claimed` and attaches the local
reservation to the Attempt and fencing token.

If Attempt creation fails, the agent or `doctor` materializes a cancelled pre-launch
Attempt when storage permits, then releases the claim and reservation through the same
token. An allocated attempt number is never reused. No process may launch while Attempt
truth is missing.

### 13.5 Final Launch Gate

Immediately before local process creation, the agent acquires Group then Task lock and
validates:

- Task still references the same claim and token
- lease remains valid
- Attempt exists in `claimed`
- Group dispatch is active
- no applicable cancellation barrier won
- machine remains a claimable Worker Set member, subject to existing drain/remove semantics

The winning fenced transition uses one authorization timestamp and changes:

```text
active_claim.launch_state: claimed -> starting
active_claim.authority_mode: bounded_lease | holder_bound -> holder_bound
active_claim.launch_authorized_at: null -> timestamp
Attempt.phase: claimed -> starting
Attempt.authority_mode: bounded_lease | holder_bound -> holder_bound
Attempt.timestamps.launch_authorized_at: null -> same timestamp
```

The same Task replacement clears active lease and clock evidence and stores an
`ownership_transition` receipt containing a stable operation ID, source Task revision and Attempt
digest, exact execution identities, source and target mode/phase, launch ID, and historical lease
evidence. The Task write is the launch gate linearization point. Role or borrow-limit changes after a
successful claim do not revoke that claim; pause, drain/remove, cancellation, lease, and fencing
continue to gate launch. If a crash leaves the matching Attempt in
`claimed`, a later fenced authorization replay first validates the receipt's source digest and
exact identities, then repairs only that Attempt to `starting/holder_bound` using the persisted
launch ID and timestamp. A changed Attempt, successor, or newer token is a conflict and cannot
spawn, signal, or release capacity. It records the current Group dispatch epoch and Worker Set epoch.

This transition is the linearization point:

- if pause, cancellation, pre-launch expiry, or Worker Set control commits first, launch fails
- if `starting` commits first, pause allows the Attempt to proceed
- later default cancellation treats it as running work
- later terminating cancellation publishes termination intent

A plain read followed by process creation is invalid.

### 13.6 Process Creation

Runner admission directly reads the Attempt file at the authorized claim's Attempt
number under the existing authority locks. Task ID, Attempt ID, number, token and
launch identity must all match before intent publication. It never enumerates
historical Attempts to find a matching ID, including for opaque persisted IDs;
missing or mismatched direct truth cannot authorize process creation.

After launch authorization, the agent starts a passive runner. The runner writes its immutable
launch intent, creates the guardian-owned training process under the assigned GPUs, writes one
immutable local process registration, and later writes a separate exit observation. The agent
materializes the mutable local process manifest from that registration and exclusively owns all
authority transitions. The Runner records `process_created_at` in its registration immediately
after guardian creation and copies the admitted Attempt's reservation ID into the same immutable
record. The Agent validates the registration's Attempt ID, machine, fencing token, reservation ID,
and process identity, then writes the registration identity and `process_created_at` to Attempt,
sets `Attempt.phase` and claim `launch_state` to `running`, and writes `running_at` once. Replayed
materialization may only complete a matching partial transition; it must never refresh these
first-write timestamps. Only the Agent may publish shared running or terminal truth, perform
Recovery, release the reservation, or issue a qexp signal.

If local process creation fails before any launch evidence exists, the Attempt becomes failed
and claim and reservation are released idempotently. Executor failure compensation checks local
launch intent, registration, process manifest and exit-observation paths under the same authority
fence that protects runner intent publication. Existing evidence, including ambiguous records or
symlinks, retains the original Attempt and reservation for owning-agent recovery. Inaccessible
metadata cannot prove absence. A failed handoff observation is therefore not proof that process
creation failed. The executor still reports its handoff error; it does not grant a replacement
launch or reuse the capacity. Compensation cannot use another machine's empty inbox as proof.

If compensation commits before intent publication, the delayed runner's locked claim check
rejects it. If runner intent publication wins, compensation leaves that launch intact. Starting
recovery also treats an exit observation alone as evidence against relaunching the same Attempt.

## 14. Compensation and Reservation Convergence

Every acquisition step has a repeatable compensation:

| Failure window | Required convergence |
| :--- | :--- |
| Provisional reservation succeeds, claim loses | Release provisional reservation |
| Claim succeeds, Attempt write fails | Release claim with winning token; release reservation |
| Attempt exists, launch gate loses | Cancel pre-launch Attempt; release claim and reservation |
| Launch authorized, local spawn fails | Fail Attempt; release claim and reservation |
| Process exits normally or terminally | Publish result; close claim; release reservation |
| Agent crashes during compensation | Next agent start or `doctor` repeats the same steps |

Compensation rules:

- releasing an absent or already released resource is success
- only the current fencing token may close an active claim
- provisional reservation expiry does not delete a reservation attached to an
  authoritative active Attempt
- local reconciliation checks claim, Attempt, and process identity together
- an unattached expired reservation is deleted only after no matching local process exists
- ambiguous process ownership remains blocked instead of being counted as free capacity

## 15. Lease and Fencing Protocol

### 15.1 Renewal

Pre-launch bounded ownership and supported legacy post-launch records renew by presenting:

- Task ID and Attempt ID
- machine and agent instance identity
- current fencing token
- observed local process state

Renewal updates Task active claim and Attempt lease idempotently. A matching live legacy
`starting` or `running` execution is instead converted through the same Task-first ownership
receipt to `holder_bound`, after exact process, reservation, launch, control, and fencing checks.
A mismatched token, Attempt, machine, or agent authority is rejected.

Schema-6 renewal returns a tagged outcome rather than a boolean. `renewed`,
`retryable_error`, `authority_changed`, `orphaned_recovery_required`, and
`termination_requested` have distinct required handling. A retryable error enters local
`suspect`, retains the reservation, records a durable diagnostic event, and retries only
before the holder safe deadline. It is not evidence that the token changed.

The agent caches every successfully validated lease policy in local storage. If the shared
policy or Task root cannot be read, it continues local process supervision and writes an
`authority-diagnostics/<attempt-id>.json` event. It uses the cached policy and last known
lease expiry to move from `suspect` to `isolated`; without a cached deadline it remains
`suspect`. Shared I/O failures are non-fatal to the agent loop and never authorize a signal,
reservation release, Recovery, or replacement Attempt.

An explicit shared lease policy is stored at `project/lease-policy.json`; absence means the
built-in policy after `config reset lease`. A malformed record never falls back to that default.
The default is a 120
second TTL, 10 second normal renewal interval, bounded jittered retry, 1 second maximum
clock skew and 5 second renewal commit margin. Holders stop ordinary work at
`lease_expires_at - max_clock_skew_seconds`; reclaimers wait until
`lease_expires_at + max_clock_skew_seconds`. The authority gate requires healthy chrony
tracking. `lease_loss_action` is fixed to `isolate`. A retryable renewal failure enters
`suspect`; after the holder safe deadline it enters `isolated`, retains its GPU reservation, and
continues the training process without publishing new shared qexp state. Isolation has no
automatic kill deadline; explicit authority changes use durable termination.

Machine heartbeat and Attempt lease are distinct:

- heartbeat describes agent reachability
- lease describes current execution write authority
- stale heartbeat alone does not revoke a valid lease
- a launch-authorized holder-bound Attempt has no execution lease to renew or expire

### 15.2 Pre-Launch Expiry

A bounded claim becomes eligible for reconciliation at the lease deadline plus the holder and
reclaimer clock-error bounds. The reservation owner checks the Project, Task, Attempt, fencing
token, reservation, MachineRuntime and absence of launch authorization under authority locks.
A committed Task launch receipt already owns execution if the Attempt write is interrupted.
A conflicting receipt or incomplete clock evidence keeps the reservation occupied.

For an expired claim that passes these checks, reconciliation can:

- archive the claim and token
- cancel the incomplete Attempt with a pre-launch expiry reason
- clear Task active claim
- restore its previous home or shared queue scope
- release the local reservation when the owning machine is reachable, or mark it for local
  reservation cleanup

Ordinary machine cycles revisit active GPU reservations. In a healthy two-GPU Project, a
retained pre-launch claim comes due for another check within 15 seconds, followed by its turn
in the reservation round-robin and Project I/O service. Service can be delayed by unavailable
storage, a busy executor or clock uncertainty. Expiry records `lease_expired_before_launch` in
the cancelled Attempt. The owning runtime commits release against the original reservation
identity after the Project requeue. A restart can finish that release while a successor exists.
Dispatch continues to exclude the GPU until local release commits.

### 15.3 Post-Authorization Expiry

`launch_state = starting | running` is durable execution ownership and never expires. Old lease
timestamps, stale heartbeat, invalid clock evidence, storage unavailability, or agent replacement
may make supervision stale or isolate shared writes, but they cannot archive the claim, create an
`orphaned` state, signal the process, release its reservation, or permit a replacement Attempt.
`orphaned` remains readable only as historical uncertainty produced by supported older sources.
Current writers renew bounded leases only while both claim and Attempt remain `claimed`.
Historical running Attempts require exact ownership adoption; incomplete adoption evidence
isolates shared writes without extending the old lease. A retained Project-I/O renewal may
finish only the companion Attempt projection of an exact Task commit and immutable clock plan
that already exist. It cannot create a new clock plan or renew the Task again.

### 15.4 Recovery CAS

This section applies only to historical `orphaned` records created by supported older sources.
Local `healthy` and holder-bound `local_safe` process manifests are current supervision
evidence, not orphan-recovery candidates; repeated recovery probes must not block startup readiness.
A returning machine with a verified live orphaned process cannot perform ordinary renewal. A
grouped Task acquires Group then Task lock; an ungrouped Task acquires only Task lock.

For a grouped Task, recovery first reconciles any pending Group submission commit and
verifies:

- Group pause does not block recovery because the process was already launch-authorized
- the machine is still `active`, or is `draining` and the Attempt's recorded launch
  `group_worker_set_epoch` predates the worker's draining `state_epoch`
- the machine is not `removing` or removed
- no applicable Group cancellation barrier requests running termination
- no forced-removal termination intent applies to the Attempt

The Task-lock CAS then verifies:

- Task is still blocked
- current Attempt is the same orphaned Attempt
- no successor Attempt exists
- no newer fencing token exists
- the presented expired token matches that Attempt's archived token
- local process identity matches the Attempt evidence
- no Task-level termination intent remains applicable

Success:

1. increments Task `fencing_epoch`
2. creates a new active claim for the same Attempt
3. appends the new token to Attempt token history
4. issues a new lease
5. clears terminal result fields and `finished_at`
6. sets `recovered_at` and reconciles Attempt and Task to running

Failure rejects shared mutation. A lost token or successor is not itself a stop instruction; the
agent must not signal the historical process unless a separate explicit control operation applies.

Before any legacy Recovery CAS, agent and doctor acquire the local per-Attempt control lock and inspect
durable termination decisions. Runner never performs Recovery. A decision with shared commitment
`committed` or `unavailable`, or local state `signal_committed` or later, rejects Recovery.

### 15.5 Durable Termination

Every qexp-initiated signal has a local durable decision under
`termination-decisions/<attempt-id>/<decision-id>.json`. Its irreversible sequence is
`pending -> signal_committed -> sigterm_sent -> sigkill_sent -> confirmed`.

The process manifest's `observed_exit_code` is the subprocess wait result, not a termination
marker. Its permanent type is `int | null`: exact integers, including zero, positive failures, and
negative signal results, are retained; `null` means only that no trustworthy wait result is
available. Boolean, floating-point, string, and container values are invalid. The separate
termination-decision field with the same name remains nullable decision metadata and is not the
process exit result or convergence authority.

Restart readiness and authority retirement classify each durable termination decision as
`converged`, `repairable`, or `invalid`. Convergence requires one exact confirmed and committed
decision, an `identity_absent | process_absent` confirmation, an exited manifest with a valid UTC
timestamp and valid exit result, absent recorded process-group and registered wrapper identities,
an exact immutable registration, a matching immutable exit observation when one exists, and either
no assigned reservation or one exact released GPU or CPU reservation. An exact active or
provisional reservation, an incomplete manifest, or a decision still progressing through its
monotonic state machine is repairable. Malformed, contradictory, stale, identity-mismatched, or
conflicting reservation evidence is invalid and keeps readiness closed.

Repair authority follows the classification. A decision that is not confirmed may advance only
through the existing decision state machine. Only an exact confirmed decision may complete the
manifest and release its exact owned reservation, under the evidence and Attempt control locks
with fresh identity and fencing checks. Completing those effects preserves any known integer exit
result. Filesystem or process-inspection unavailability, lock contention, and ambiguous writes are
deferred execution outcomes; they do not create an invalid evidence classification and are retried.

Only agent or a doctor holding the local Attempt control lock may issue a qexp signal, and only for
an exact explicit stop instruction such as user cancellation. Lease expiry, stale observation,
storage failure, and authority replacement are never sufficient signal causes. The runner's
`wait()` result is an exit observation only; it never confirms a termination decision. `confirmed`
is written only after the recorded PGID and start-time identity is absent. For explicit
termination, the Task lock first commits `termination_decision_id` and token; Recovery CAS then
rejects that Attempt.

Current decision writers and signal entry points require a supported explicit stop
cause. The 1.4.0 cutover intentionally ignores old deadline-only decisions and
timeout-retirement envelopes without validating their proof or resuming their
retirement protocol. See [Discarded timeout evidence in 1.4.0](#discarded-timeout-evidence-in-140).

### 15.6 Other Return Cases

- finished process: for a grouped Task acquire Group then Task lock, use a
  recovery-finalize CAS with the same no-successor and token preconditions, publish the
  terminal result without returning to running, and satisfy any applicable termination
  acknowledgement
- missing process: for a grouped Task acquire Group then Task lock, confirm machine-local
  cleanup, use a recovery-resolution CAS to fail the orphaned Attempt, and satisfy any
  applicable termination acknowledgement
- newer Attempt or token: reject stale scheduler writes; observe it as historical execution and
  signal only when an independently applicable explicit stop instruction exists

Fencing protects qexp metadata. It cannot undo external side effects already produced by
an obsolete process.

## 16. Retry Protocol

`qexp retry <task-id>` is accepted only when no active claim exists and either:

- the Task projection and current Attempt are both `failed`; or
- the Task projection is `blocked` and the current Attempt is `orphaned`.

For a failed Task, under the Task lock it:

1. validates no active claim exists
2. validates the Task projection and current Attempt are both `failed`
3. changes Task projection to queued
4. preserves command, Group, home, sharing, and fallback policy
5. restores queue scope according to the preserved placement runtime contract
6. leaves historical Attempt truth immutable

The next Attempt number is materialized when a later claim wins. Task ID and Group Task
count do not change.

`qexp group retry <group>` acquires the Group lock to establish a stable selection
revision, then applies the same Task retry transition only to Tasks whose current
projection and current Attempt are failed. A historical failure behind a newer Attempt is
never selected. For sparse Groups, a complete certified membership prefix through the selection
high watermark can locate Tasks. A busy, partial or unusable prefix falls back to the Project Task
scan. Retry verifies the selected Task revision, membership and failed Attempt identity under the
Task authority locks before applying the transition.

For a blocked Task whose current Attempt is orphaned, the same manual retry command is the
explicit operator decision. Under the Task lock it atomically:

1. validates no active claim exists
2. validates the Task projection is `blocked` and the current Attempt is `orphaned`
3. increments the Task fencing epoch
4. records an `orphan_superseded_by_retry` audit event containing the old Attempt ID, old
   fencing token, operator, and timestamp
5. clears `current_attempt_id` while preserving the old Attempt number, record, and expired
   token history
6. restores queue scope according to the preserved placement runtime contract and changes
   the Task projection to `queued`

The next winning claim creates a new Attempt with a higher fencing token. The old Attempt
remains `orphaned`, and every late write carrying its obsolete authority is rejected.

Retry supersedes the old Attempt's qexp execution authority. It does not inspect the old
machine, assert physical process termination, or undo external side effects. The manual retry
command requires no additional duplicate-risk acknowledgement flag. The retired
`--acknowledge-duplicate-risk` argument is rejected and cannot change the transition. Automatic
retry and `qexp group retry` never
select blocked or orphaned work.

`qexp retry <task-id> --supersede-attempt <attempt-id>` and
`qexp cancel <task-id> --supersede-attempt <attempt-id>` share one unified active-owner supersession
transaction (`supersede_active_attempt(..., target_state="queued" | "cancelled")`). Under Group then
Task locks it requires the exact current `holder_bound` Attempt in `starting` or `running`, no
disallowed control/cleanup conflict (`retry` rejects unresolved cancellation/termination/removal/cleanup
control; `cancel` permits unacknowledged cancellation/termination intent while rejecting acknowledged
termination, active removal, or active cleanup), and unchanged Task revision, token, machine, launch,
and reservation identity. One Task replacement records an `attempt_superseded_by_retry` or
`attempt_superseded_by_cancel` receipt (with additive `target_state`), archives the exact claim,
increments fencing once, clears the current pointer, and transitions the Task to `queued` or
`cancelled`. The old Attempt keeps its phase, observations, result, and reservation and receives only
an idempotent historical annotation. Repeating the same exact ID and target state returns that
operation without re-dispatching lifecycle hooks or advancing fencing; cross-action replay (`retry`
against a `cancelled` receipt or vice versa) is rejected. A returning partitioned host that later
observes either a natural process exit or a locally committed termination decision settles only the
historical Attempt (`succeeded`, `failed`, or `cancelled`) and releases its local capacity without
mutating the Task. All read, wait, observation, worker-removal, cleanup-waiver, retirement, and
integrity consumers recognize committed superseded ownership via canonical `has_superseded_ownership`.

**Incarnation Provenance & Lock-Free Ownership Observation:**
Claim transitions (`claim_project_io_candidate`) persist additive, immutable
`owner_registration_generation` and `owner_runtime_instance_id` on `active_claim` and
`attempt.authorization` (preserved across `claimed -> starting -> running`), and `--adopt-existing`
persists optional forensic provenance (`adopted_from_generation`, `adopted_from_runtime_instance_id`,
`adopted_at`) on `machines/<m>/registration.json`. These `adopted_from_*` fields are preserved by
`1.4.9+` writers and `1.4.8` lease renewals; a downgraded `1.4.8` same-owner re-enrollment may
strip them without affecting correctness or ownership detection (which never depends on
`adopted_from_*`).
Lock-free machine liveness (`runtime/machine_observation.py`) enforces `-skew_allowance <= elapsed <= 3.0 * interval`
with registration-generation matching across `gather`, `summary`, `queue_view`, `observer`, and
`runtime/ownership_observation.py`. Ownership classification is strictly read-only and bounded
(`PHASE_RUNNING` via the observation index, capped at `<= 256`, failing closed to `unverified` if
absent/degraded/dirty): claims with `owner_registration_generation` classify deterministically by
registration state/generation (eliminating normal exit convergence false positives), while legacy
claims lacking `owner_registration_generation` fall back to advisory live-agent `active_attempt_ids`
checks across both GPU and CPU lanes after a `max(15s, 3 * interval)` grace window.

## 17. Agent Lifecycle

### 17.0 Lifecycle independence invariant

Stopping or losing only the machine agent does not signal, detach, or relaunch an already
authorized runner, guardian, or process group. The runner writes an immutable exit
observation containing the Attempt and Task identity. On the next agent start, startup
reconciliation validates that identity, then either performs the recovery CAS for a verified live
legacy orphan, restores supervision of the same durable owner without token rotation, or publishes
the recorded exit through the original Attempt. A mismatched or incomplete
observation remains in the machine-local evidence partition with a diagnostic blocker; it is not
interpreted as success and is not reclaimed by elapsed downtime.

Terminal evidence is disposable only after Attempt and Task terminal truth, claim archival (or its
pending archive retry), and reservation release are all durable. A shared-finalization failure may
therefore retain a small evidence record while releasing verified local capacity; a retained
record alone never keeps a physically absent GPU reserved.

During shared-storage outages, machine-agent local capacity reconciliation discovers
Attempts from the active GPU and CPU reservation lanes in bounded, rotating slices.
It reads only the selected Attempts' local registration, process and exit evidence;
settled observation history is not enumerated. Project identity, fencing token and
verified process absence still gate release. Both reservation lanes make progress
even with a one-entry budget or an unreadable peer lane. Evidence remains available
for shared terminal publication after storage recovers.
Machine-runtime reservations require an exact non-null project identity; projectless
reservations remain eligible only in standalone operation with the same evidence
and reservation root.

The declared convergence budget for a healthy Linux host is 15 seconds from agent return
to terminal Task projection and reservation reconciliation for at most 4 active or unreconciled
Attempts, with the default 120-second bounded lease. Four-Attempt offline completion was measured
against an isolated baseline and candidate using the tracked probe. Candidate runs must report the
same budget and exact active/unreconciled count; a missing prerequisite or exceeded budget is not
a pass. Current evidence and remaining acceptance work are recorded in
[Lifecycle acceptance evidence](qexp_acceptance.md#lifecycle-acceptance).

### 17.1 On-Demand Mode

When the machine-global policy is `on_demand`:

- local submission starts the current machine's agent when it has eligible local work
- the agent polls or watches eligible local/shared work
- it exits only after true idleness
- provisional reservations, active processes, pending termination, and repair work prevent
  idle exit

True idleness must remain proven for a full loop interval before exit. Project enablement never
changes the global policy. Unresolved demand or a failed maintenance pass is not proof of idleness. Empty startup
waits for a successfully processed binding; merely reading an unreadable binding does not consume
that wait. After successful consumption, later registry emptiness does not re-enter startup wait.

### 17.2 Daemon Mode

Daemon mode remains active until explicit stop or unrecoverable local failure.

```bash
qexp agent start
qexp agent run
```

`agent start` ensures a detached agent, waits for current-generation readiness, and does not
restart a healthy process. Daemon startup accepts a verified empty enabled Project roster after
MachineRuntime initialization, independently of optional idle work. A successful dispatch cycle,
converged inventory/registry view, policy acknowledgement, and completed local ownership/recovery
reconciliation establish machine-only readiness. The readiness status must match the live agent's
instance ID, PID, process start identity, and runtime ID. Unknown registry or recovery evidence
blocks readiness; enabled Projects retain their existing readiness requirements. This implements
the owner-approved startup compatibility decision of 2026-11-03. On-demand startup retains its
registered-Project prerequisite. `agent run` keeps
the agent in the current terminal for debugging. It has no structured output format or finite
startup record. Restart readiness is observed separately: process replacement may return while
Project readiness remains pending, and `agent status` reports later convergence. Both modes auto-start after local submission;
they differ only in whether true idleness ends the agent process.

The machine agent captures `qqtools.__version__` once at startup and includes
it as an optional bounded string `machine_agent.agent_version` (at most 64
printable non-whitespace characters, free of control characters) in every
active `status.json` publication through `_publish_process_status`. Stopped
status publications omit `agent_version`. `get_machine_agent_status` attributes
`agent_version` only when the live process identity is verified
(`identity is not None`, even when `probe_local_pid=False`) and the sampled
status record matches `state == "active"`, `runtime_id`, `instance_id`, `pid`,
and `pid_start_time_ticks`; missing, malformed, stale, replaced, or stopped
evidence resolves to `null`. Existing status readers ignore unknown keys in
`machine_agent` (L0 additive field).

### 17.3 Agent Startup Reconciliation

Before claiming new work, an agent:

1. acquires its local lifecycle lock and scans launch intents, immutable process registrations,
   and exit observations
2. materializes missing agent-owned manifests; a dead wrapper with no registration becomes
   `launch_unverifiable`, retains its reservation, and remains isolated for manual verification
3. scans unfinished termination decisions and, under each Attempt control lock, replays signals
   or confirms recorded process-group identity absence
4. validates shared authority for every remaining local Attempt, then renews, recovers,
   finalizes, or isolates it as its durable evidence permits
5. reconciles provisional and active reservations after authority work completes
6. publishes fresh agent and GPU snapshots
7. starts normal claim scanning

Released protocol-1 registrations remain immutable even when they omit
`reservation_id`. A bounded machine-local scan visits at most eight records per
active/released GPU/CPU lane per turn. It may restore the locator in an agent-owned
manifest only when Project, shared root, machine, Task, Attempt, fence, registration,
process identity, and recorded resources agree. Explicit locators are never replaced.
Paths for immutable registrations that already contain a locator may remain in a
bounded 1,024-entry ignore cache; eviction only causes the record to be checked again.
CPU registrations may omit the CPU count; the exact reservation ledger retains it.
This is permanent retained-format support, not a Project migration or a new authority
source. Shared renewal and terminal transactions still require their existing exact
reservation, process, generation, and revision proofs before effects.

Completed healthy termination observations do not pin startup readiness, and later
cancellation remains discoverable. A matching immutable process registration suppresses
new launch-authorization offers for that incumbent without suppressing unresolved request
reconciliation. Preferred progress continuations retain the ordinary background rotation
position, so continuous reporting cannot starve upgrade discovery or other service families.
These rules preserve the protected lifecycle-independence workflow across package upgrades.

A locally converged confirmed termination with a matching immutable runner exit observation
leaves termination replay and delegates its exact terminal result to natural-exit supervision.
Repeated discovery of that retained history cannot create new termination observation requests
or block startup admission. When shared truth is already `cancelled / terminated_by_agent`
with a null exit result, natural-exit supervision acknowledges that exact settled result using
a distinct immutable termination-observation proof. The proof binds the observed Task revision,
Attempt digest, execution and reservation identities, and the confirmed committed local
signal decision ID and digest. It requires the existing positive process-absence, registration,
matching runner observation, and resource-settlement proofs. The shared null result and later
local integer exit result remain separate observations; neither rewrites the other. Settled
historical Attempts need not match a successor Task's projection and cannot modify that successor.
The local evidence guard revalidates the decision digest before applying any remaining manifest
effect. Missing or conflicting safety evidence keeps the obligation pending. This proof adds no
persisted format, retry permission, or new signal authority. Signal-only completions without a
runner exit observation still require their existing shared terminal publication proof.

Before step 7, every start, restart, and foreground run obtains raw GPU inventory and validates an
explicit persisted or inherited allowlist. Configured IDs absent from a successful inventory do
not prevent startup: only the discovered intersection is visible, and a durable
`configured_gpu_ids_not_discovered` warning reports the revision, sets, and repair commands. A
discovery failure reports validation unavailable without classifying every configured ID as
missing. Warning emission is deduplicated by policy revision and discovery fingerprint, while
status and `gpus` retain the current warning until the mismatch clears.

Initial reconciliation is a monotonic startup barrier for one exact registry revision and binding
generation. The barrier is published only after the bounded local sweep is complete and its typed
startup work is settled. Ordinary authority renewal, running publication, terminal completion, or
other supervision requests created after that point do not revoke admission readiness; a registry
revision or binding-generation change creates a new barrier and fails closed until its own sweep
completes.

The policy record is a permanent additive MachineRuntime format. The supported upgrade path is a
machine-by-machine package upgrade and global-agent restart; running Attempts retain their existing
runner and reservation ownership. Downgrading to a policy-unaware agent is unsafe because that
older agent ignores `gpu-policy.json` and may expose GPUs through its legacy environment/discovery
path. No temporary compatibility reader or downgrade guard is provided.

### 17.4 Agent Exit Evidence and Diagnostic Logs

The MachineRuntime stores additive version-1 records under `diagnostics/instances/`, independently
of Project truth. Each record binds runtime ID, host identity, startup sequence, instance ID,
PID/start ticks when known, package version, lifecycle phase, admission, log path and capture health,
effective rotation threshold, and separate `agent`, `launcher`, and `observer` writer namespaces. A bounded diagnostic
lock follows the lifecycle lock in lock order and is never held across waits, signals, service joins,
or Project writes. Each writer has a monotonic revision. A locked read-merge-atomic-replace update
validates record identity, is idempotent, and cannot recreate an evicted record.

The agent freezes `stop_reason` when it enters `stopping`: `idle`, `stopped_by_signal` with the
handled signal, or `unhandled_exception` with bounded exception type/location. Full tracebacks stay
in the private log. Cleanup outcome is independent: `pending`, `succeeded`, `failed`, or `unknown`,
with bounded per-step results. Service stops, eligible Project stop publication, local status,
identity-checked PID removal, log shutdown, and final diagnostic publication are attempted
independently. A secondary cleanup error neither replaces a primary exception nor changes the
frozen reason; failed cleanup prevents a successful finalization result. Machine and eligible
Project snapshots receive the same frozen reason but not authoritative cleanup outcome.

SIGTERM, SIGINT, and SIGHUP use the same orderly stop handler. The first handled signal is retained
as `handled_signal` and included in the final private log message. Previous handlers are restored
during cleanup. Signal handlers only request shutdown and wake the loop; diagnostic I/O and service
cleanup execute outside the handler. This preserves lifecycle independence for running Attempts.

The launcher owns startup outcome, handshake timeout trigger, ordered signal attempts and delivery
results, and child wait status. It records a process-handshake timeout before sending SIGTERM and
retains later SIGKILL escalation. This does not alter the separate non-destructive public readiness
timeout. The observer owns verified absence and coverage. It consults local process identity only
when the recorded host identity matches the current host; missing or foreign host identity stays
unknown. Proven same-host absence without terminal evidence adds `abnormal_exit_unknown` and an
observation time while leaving actual exit time, code, and signal unknown. Permission failure, PID
reuse ambiguity, and unverifiable identity remain
`liveness_unknown`. Agent reason outranks generic launcher startup failure, and either direct source
outranks inferred unknown evidence; evidence from all writers remains visible in the summary.

Before a successor record is created under lifecycle ownership, retained predecessors are
reconciled. The newest terminal admitted predecessor is copied into bounded `last-exit.json` before
pruning. Retention keeps the latest 32 terminal records and, separately, 32 non-current unresolved
records, plus the current admitted record. Monotonic startup sequence, not wall time, defines order.
Constant-size coverage metadata saturates eviction counts and sequence ranges. Record update,
last-exit refresh, and pruning are separate idempotent atomic replacements so the next startup can
repair interruption between them. A failed observer update makes reconciliation degraded, skips
summary refresh and pruning for that pass, and remains retryable at the next startup. Successful log
capture cannot clear that degraded reconciliation state. Failed startup contenders cannot replace
the last admitted exit.

Detached capture uses a directly opened regular file, unbuffered Python, and early fatal-error
diagnostics; it never uses an unread pipe. Rotation renames without copy-truncate, publishes a new
same-directory file, then `dup2` rebinds stdout/stderr and fatal diagnostics. Concurrent unmanaged
writes can cross that non-atomic descriptor boundary. Filesystem and `/tmp` cleanup failures degrade
capture and retry with bounded backoff without entering scheduling. Rotated logs are not subject to
automatic deletion. No diagnostic record is process authority or permission to modify Task,
Attempt, claim, reservation, or runner state.

## 18. Events and Derived Data

The [local recovery membership](qexp_local_responsibility.md) provides direct
Attempt discovery. Machine-owned bounded supervision replaces its flat evidence
inventory only after exact-generation retained capture qualification and an
acknowledged initial active traversal. Unqualified and synchronous APIs retain
their existing evidence scans. Membership never authorizes execution.
Current Executors and runners require durable membership before creating their
respective process; publication failure cannot be ignored at either boundary.
Already running wrappers can still publish their final observations when the
membership store is unavailable. Publication alone does not certify old-writer
completeness; the separate retained capture, shared admission fence and discovery
qualification establish coverage for the bounded authority path.

Project events include:

- Group admission, dispatch, cancellation, and Worker Set transitions
- Task submission, offer, claim, retry, cancel, and projection changes
- Attempt launch authorization, start, finish, failure, orphan, and recovery
- Submission Operation prepare, commit, abort, block, and repair
- claim expiry and stale-token rejection

Event requirements:

- events are append-only audit records
- events do not override object truth
- duplicate event emission is tolerated through stable event IDs
- training metrics, checkpoints, and scientific progress are not scheduler events

Derived indexes and summaries:

- may lag truth
- are never used as the final claim or control authorization
- are rebuilt from Group, Task, Attempt, operation, and machine truth
- must not recreate intentionally deleted Task truth

## 19. Doctor Contract

`qexp admin check --project PATH` diagnoses shared truth and coordinates machine-local repair where evidence is
available.

It must distinguish:

- unsupported or mixed schema
- orphan idempotency mapping
- uncommitted Submission Operation with partial staged Tasks
- committed operation with missing or mismatched staged Task
- inactive Worker Set addition from an interrupted operation
- missing, corrupt, or stalled Group control operation referenced by a cancellation barrier
- Group cancellation progress or pending-machine acknowledgement drift
- queued Task referencing an uncommitted operation
- claim without Attempt truth
- expired pre-launch claim
- historical post-authorization expiry imported from a supported older source
- unattached or expired local reservation
- active reservation with no authoritative claim
- local process with obsolete token
- orphaned Attempt with live, finished, missing, or unknown process
- unacknowledged Task or Group termination intent
- stale or corrupt derived index
- incomplete ready-index build, incompatible active writer, missing marker, and marker unreachable
  from its reservation, partition, or catalog

Safe automatic repairs include:

- rebuilding indexes and summaries
- resuming a ready-index cursor, rebuilding its advisory projection from Task truth, and restoring
  a degraded project only after the final consistency audit
- completing an idempotent operation whose staged truth exactly matches resolved context
- rebuilding Group cancellation progress from Task and Attempt truth
- resuming idempotent cancellation convergence after CLI or agent restart
- aborting an uncommitted operation before any Task became visible
- releasing an expired pre-launch claim
- repeating an already authorized compensation
- removing an unattached expired reservation after proving no process exists

Manual confirmation is required when:

- a post-authorization process may still be alive on an unreachable machine
- local process identity cannot be proven
- Group changes conflict with a stored Submission Operation plan
- retry could produce duplicate external side effects
- filesystem behavior invalidates the selected coordination assumptions

Every repair is revisioned and emits an audit event. `doctor` must return a specific
unresolved action rather than reporting generic inconsistency.

## 20. Group live-ready membership and joint schema activation

Schema 7 includes Group ready membership. Its `indexes/ready/group-members`
projection is derived only: Group, Task, Submission, ready-marker, and primary-candidate records
remain authoritative. Every grouped ready generation has one stable
`group_name + task_id + generation` member identity, a precise locator, and enough marker-route
metadata to recompute primary candidates without loading historical Task records.

Member publication and retirement follow `Schema -> Group -> Task` authority ordering. Catalog,
partition, count, digest, identity, and locator consistency are checked before a Group worker
mutation consumes members. An invalid member projection is durably marked `degraded` before Group
truth is changed; primary probes then return unresolved and deny new borrow admission. Exact
identity and member revision checks make delayed cleanup a no-op after slot reuse.

A pre-commit Submission publication failure creates one bounded diagnostic before attempting to
mark this projection degraded. Its stage is the last explicitly entered publication boundary:
`projection_check`, `group_load`, `locator_validate`, `page_select`, `entry_validate`,
`locator_write`, `member_page_write`, `member_catalog_write`, `member_header_write`, or
`global_state_commit`. A source-owned check ID and reason code distinguish validation and storage
sites without parsing exception text. The diagnostic contains only its version, component,
operation, stage, check, reason, sanitized exception class, validated Group/Task/generation,
nullable Submission input index, nullable non-negative errno or JSON line/column, and
reason-specific allowlisted facts. It is limited to 4 KiB and never contains exception messages,
tracebacks, record contents, command arguments, paths, environment values, or digest values.

The projection's degraded-reason copy is a canonical version-1 serialization of at most 512 UTF-8
bytes. It retains reason, stage, and check before optional exception, Task, storage, and fact fields;
identifier shortening is deterministic. It omits the Submission input index because publication
does not read the operation while holding projection locks. Locator persistence still precedes
member-page, catalog, and header size checks and writes. Those size checks remain
`entry_validate`; only the corresponding persistence call enters its write stage.

Failure to encode or persist the degraded reason, abort record, or eligible cleanup remains a
failure and cannot replace the primary in-memory publication diagnostic. Cleanup begins only after
the aborted operation write succeeds. The typed publication error carries the enriched diagnostic
to the submitting process even when later storage reads fail; this evidence alone is not proof that
either the degraded or aborted state became durable.

New roots initialize an empty active projection. Existing roots use the resumable
`group-ready-members` upgrade: it writes `building`, installs the required capability as the
writer-gate commit point, captures the legacy Task directory through a durable Linux
directory-offset cursor, and writes watermark pages of at most 64 identities. Each resume consumes
at most its declared entry budget and commits the capture cursor outside the short member-state
fence; it never does an initial, held-lock full-directory inventory. It then backfills bounded
pages while new writers dual-publish, captures and audits Task and actual member pages through
durable cursors. Each Group-member audit snapshots `membership_revision`; a concurrent member
publication or retirement restarts only that Group's audit instead of degrading the projection.
Before the final Task watermark capture begins, the primary candidate rebuild atomically parks the
old route tree under its build ID and establishes an empty owner-fenced route tree using bounded
directory metadata operations. It does not enumerate or recursively delete candidates while holding
the schema lock. Ready writers then dual-write into that cleared projection for every later Task or
Group mutation, including work outside the final watermark. A missing captured Task is a legal
cleanup tombstone. The primary rebuild is made active before, and is recoverable across, the final
member `active` commit; it never performs a final full Task scan.
On the 1.3.35 bridge, the active-state commit enables shared schema writer sections.
Schema 7 includes the Group member writer protocol.

The final v1 global state contains the projection identity. Each Group header contains only
fixed-size directory pointers, counters, one current writable-page pointer, and fixed pointers for
a paged writable-page FIFO.
Linked directory and writable-index pages contain at most 64 member-page references; neither
headers nor audit cursors contain a complete page list. A writable-index page consumed by publish
is linked onto a reusable free chain, so repeated retirement churn is bounded by historical peak
capacity rather than the number of churn cycles. Projection records are limited before parsing and
before persistence: Group headers and directory/catalog/writable-index pages are at most 8 KiB,
member pages and global state (including maintenance cursors) are at most 64 KiB, locators are at
most 4 KiB, and build capture pages are at most 32 KiB. A global state retains at most 16 degraded
reasons of at most 512 UTF-8 bytes each. Copied Task IDs, queue scopes, machine names, partitions,
marker names, and submission-operation IDs are at most 256 UTF-8 bytes; Group names are at most 64
characters and lanes are the `gpu` or `cpu` Task enum. An unsupported encoding fails closed before
its authoritative grouped write commits.

`qexp admin check --project PATH` and active `qexp admin repair --project PATH` share a durable audit record keyed by projection
identity. A completed audit is historical display data only: the next verify or active repair
creates a new audit ID. Each invocation consumes at most `--max-work-items` (1--64) across capture
entries, Task checks, Group/directory/member-page reads, locator checks, and membership-revision
restarts.
One work item is a resumable semantic unit, not one filesystem call. In particular, Task and member
truth validation atomically reads the fixed set of Task, reservation, Group, locator, and member-page
records needed to produce one useful verdict. It does not persist cursors between those dependent
reads because a partial verdict is neither reusable nor safe across a concurrent Task or membership
revision. The number of dependent records is fixed and does not grow with project history.

The implementation publishes conservative storage-operation bounds in `PHASE_IO_BOUNDS`. A read is
one JSON record read, a write is one atomic durable-record replacement, and metadata covers bounded
directory-entry operations and path metadata changes. The fixed system calls inside one bounded
record read or atomic replacement are part of that primitive's constant amplification. For every
operation class, `actual <= K_phase * N + C_phase`, where `N` is `max_work_items` and `C_phase` is the
fixed setup/finalization allowance:

| phase | read K | write K | metadata K | C |
| :--- | ---: | ---: | ---: | ---: |
| `capture-tasks` | 4 | 2 | 6 | 8 |
| `audit-tasks` | 11 | 0 | 3 | 32 |
| `capture-groups` | 4 | 2 | 6 | 8 |
| `audit-members` | 16 | 0 | 2 | 8 |
| `archive-cleanup` | 3 | 0 | 4 | 24 |

Instrumentation tests intercept these storage boundaries and keep the bounds true for empty, N=1,
N=64, damaged-record, member-entry, and membership-revision-restart paths. A new dependent I/O added
to a maintenance helper must either remain inside the published bound or update the bound and its
instrumentation evidence in the same change.
The implementation treats Group-header selection, directory-page selection, and member validation
as separate work items: after a directory selection consumes the final unit, it persists the
member-page cursor without opening that page. The terminal Group-header comparison is likewise
deferred until one unit remains. Cleanup selects one archive or Group entry at a time and removes
only regular files from one flat projection subdirectory per step; it never recursively walks an
archive. A dedicated archive-cleaner lock gives each bounded unlink slice one owner while leaving
the schema lock free for active writers. Completed audit capture pages are reclaimed by the same
clean command through a separate fixed-layout, bounded cursor. The Group-member integration tests
exercise both N=1 boundaries by preventing the next page operation and by rejecting use of
recursive traversal.
An incomplete audit returns `complete=false`, `healthy=false`, and `verification.state=building`;
strict verify exits non-zero for that state. Damage first commits `degraded` in the discovering
slice. The following repair invocation prepares and resumes one rebuild; it never combines a
failed audit and rebuild slice.

The end-to-end Project repair and descriptor protocol is specified in
[qexp resumable maintenance](qexp_maintenance.md). Its invocation ledger wraps
these projection-local bounds: setup, every repair phase, nested source records,
and finalization share one semantic-item, operation, byte, and elapsed-time
budget. Projection-local limits cannot each receive the original command limit.
The persisted full-audit phase rotation prevents repeated slices from restarting
the first phase and starving later projections.

Repair parks `groups/` atomically beneath `replaced-groups/<build-id>/` after a durable prepared
record, creates an empty replacement, fsyncs the fixed parent directories, and then publishes
`building` with the already selected next projection identity. It does not enumerate or recursively
delete the old tree. `qexp admin clean --project PATH --max-work-items N` is the sole archive remover: it processes at
most N archive entries outside the schema lock and records its current archive for retry. Archive
retention does not change the active projection gate.

## 21. Crash-Window Matrix

| ID | Crash window | Required state after convergence |
| :--- | :--- | :--- |
| CW-01 | Before Submission Operation creation | No operation or Task exists |
| CW-02 | Operation exists before Task staging | Operation remains preparing or aborts; no Task is claimable |
| CW-03 | Some Tasks staged | Retry or `doctor` completes or aborts without partial visibility |
| CW-04 | Worker addition written before operation commit | Addition is inactive until commit and removable on abort |
| CW-05 | Provisional GPU reservation before claim | Reservation expires or is released; Task remains queued |
| CW-06 | Claim wins before Attempt write | No launch occurs; claim and reservation are recoverably released |
| CW-07 | Attempt written before launch gate | Pause/cancel may win; no process exists without authorization |
| CW-08 | Launch gate wins before process creation | Starting Attempt is recovered conservatively; spawn failure becomes failed |
| CW-09 | Process starts before running metadata | Local manifest and token reconcile the same Attempt |
| CW-10 | Process exits before terminal publish | Owning agent republishes terminal result idempotently |
| CW-11 | Lease expires before launch authorization | Claim returns safely to its previous queue scope |
| CW-12 | Old deadline elapses after launch authorization | Same holder-bound Attempt and reservation remain; no signal, orphaning, or replacement |
| CW-13 | Old machine returns with current durable owner | Supervision resumes for the same Attempt and token; historical orphans retain recovery CAS |
| CW-14 | Old machine returns after explicit supersession | Stale scheduler writes are rejected; old execution is observed historically and is not implicitly killed |
| CW-15 | Worker removal races with submission or claim | Group lock yields one order; removal cannot strand queued work |
| CW-16 | Pause/cancel races with launch | Exactly one Group-lock order wins and defines running semantics |
| CW-17 | Recovery races with drain/remove or terminating cancellation | Group-then-Task lock order yields one result; forbidden recovery terminates or quarantines the process |
| CW-18 | CLI restarts while Group cancellation waits for acknowledgements | Durable Group control operation resumes with the same pending-machine set |
| CW-19 | Schema/capability mutation races an authoritative Task or Group writer | Exclusive schema mutation waits for the writer; the writer observes one schema protocol for its complete authority section |
| CW-20 | Enable/disable fails before registry replace | Exact old registry authority remains; inventory is unchanged and the result is `not_committed` only with positive pre-replace proof |
| CW-21 | Enable/disable fails during or after registry replace | Registry is old or new but never torn; uncertain durability reports `outcome_unknown` and inventory never decides authority |
| CW-22 | Registry commits before inventory mirror | New registry value is effective; result is partial, and fresh reconciliation repairs inventory without reverting registry |
| CW-23 | Reconciliation races newer enablement or replacement generation | Fresh registry identity/revision wins; stale work cannot modify the successor binding or replay an old desired value |
| CW-24 | Controller stops or crashes after isolated request publication but before process publication | Replay either starts the exact request once or proves an already-started process identity; it never creates an unbounded replacement |
| CW-25 | Isolated worker blocks or exits during a shared mutation | The provisional offer remains reserved and shared transaction evidence decides whether the mutation committed |
| CW-26 | Isolated result is published before controller consumption | Restart consumes it only after all current fences match; stale authority is rejected and possible shared effects remain recoverable |
| CW-27 | Executor epoch is fenced while a worker is blocked | No later independent shared mutation passes the epoch check; process evidence remains until PID/start-time absence is proven |

## 22. Verification Requirements

The project verifies its coordination protocol on one development machine using independent
processes with isolated local runtime resources and one shared POSIX project root. This evidence
does not certify cache consistency, lock-service behavior, or failure modes of NFS, Lustre, or
other cross-host shared filesystems. Those profiles require separate deployment validation before
they can be claimed as supported coordination environments.

The runtime implementation is not releasable until tests demonstrate:

- exclusive Task claims across separate local processes; supported cross-host profiles require
  separate deployment validation
- home-versus-fallback claim races produce one active Attempt
- pause and cancellation linearize against the final launch gate
- stale fencing tokens cannot mutate Task or Attempt truth
- every GPU acquisition failure window converges without reservation leakage
- cross-machine idempotent retry reuses the first resolved submission context
- explicit `--group` overrides manifest `group.name`, while omission of both remains ungrouped
- uncommitted bulk Tasks are never claimable
- Worker Set drain and removal cannot strand private or home-only queued Tasks
- manual and `after_seconds` offering are idempotent under repeated scanners
- heartbeat staleness does not trigger an unsupported early offer
- pre-launch expiry requeues safely
- post-authorization deadlines preserve the same durable Attempt and never signal or retry
- legacy recovery CAS issues a new token only for the same historical orphaned Attempt
- grouped recovery obeys Group-then-Task lock order, Worker Set state, and termination
  barriers while allowing pause semantics
- manual retry can supersede an unclaimed blocked/orphaned Attempt without an additional risk
  flag, issues a higher fencing epoch, and remains excluded from Group retry
- exact `--supersede-attempt` records one idempotent transition for active durable work, warns of
  duplicate execution, retains the old reservation, and never signals or retargets a successor
- Group cancellation progress and pending acknowledgements survive process restart
- on-demand idle exit does not abandon processes, reservations, or repair work
- daemon background startup preserves daemon mode
- unsupported Batch-era schema fails before mutation
- indexes and summaries rebuild without changing truth
- one or two non-returning Project workers do not starve eligible responsive peers; the product's
  explicit two-blocked/one-healthy-peer workload completes primary claim/admission and applied
  renewal within its qualification bound, without releasing the blocked workers first
- finite competing healthy rosters, including more than 64 bindings and multiple Attempts per
  binding, preserve positive scheduling, supervision, and background progress under new arrivals;
  report workload-dependent latency separately from the single-peer qualification
- every covered production service replaces its old direct shared-I/O entry; skipped maintenance,
  borrow, recovery, or synchronous fallback cannot substitute for positive business outcomes
- crashes after result consumption and before each local capacity, manifest, or cleanup effect
  recover through exact durable evidence without duplicate release or local-lock/shared-I/O overlap
- startup, observation, claim, reconciliation, maintenance/recovery, authority/supervision, and
  shared-publication Project I/O all cross the subprocess boundary without a transient machine-wide
  critical-section lock spanning synchronous worker wait; lifetime agent ownership remains held
- three and four overdue workers report the exceeded envelope, a fifth never starts, and retries,
  replacement, disable/re-enable, runtime replacement, stop/start, and controller crash preserve the
  one-per-binding and four-per-runtime limits
- malformed or oversized executor JSON fails closed; late and stale results cannot grant authority;
  ambiguous offers and shared mutations remain conservative across every executor crash window
- L1 mixed-version rollout preserves running workloads because the executor introduces no shared
  Project schema or writer capability

Cross-machine correctness tests must run against every supported shared-filesystem profile.
Mock-only tests are insufficient for the coordination release gate.

## 23. Explicit Non-Goals

- backward compatibility with Batch-era `.qexp` data
- a public Batch truth object
- daily CLI resource trees for Attempt or Submission Operation
- central scheduler or coordinator service
- remote SSH or remote agent wake-up
- physical GPU utilization scheduling outside qexp reservations
- automatic overload offering in the first release
- heartbeat-based early offering in the first release
- automatic replacement after ambiguous machine loss
- source snapshotting or Git revision enforcement
- workflow DAGs, priorities, quotas, or preemption
- hostile multi-tenant isolation
- scientific metric, artifact, or checkpoint management

## Live-progress selection and Group policy

The optional Group default is separate from authoritative Group truth at
`<shared-root>/group-observation/<group-name>.json`. Its version-1 JSON object
has exactly `version`, `revision`, `group_identity`, and `live_progress`, with a
4 KiB encoded/read limit. `version` is exact integer 1; `revision` is a positive
signed-64-bit integer; `live_progress` is an exact boolean. `group_identity` has
exactly `name`, immutable `meta.created_at`, and nullable
`creation_operation_id` copied from the published Group. A stale identity is
ignored with a diagnostic; a missing record means false. A malformed record is
an error for Group configuration commands and an unavailable advisory default
for submission. There is no eager migration or policy scan.

Setters serialize on a dedicated per-Group policy lock, read the currently
published Group, validate the existing record, increment its revision (or begin
at one for a new identity), revalidate the published identity, and durably
replace the policy record. Revision overflow rejects the set. The setter reports
the identity/revision it changed. A concurrent replacement can obsolete that
write but cannot apply it to the next Group incarnation. Task cleanup retains
the default. Any later policy cleanup compares stored identity under the policy
lock and never performs policy I/O while holding an authoritative lock. Neither
sets nor reads modify `dispatch_epoch`, `worker_set_epoch`, Group `meta.revision`,
or submission admission preconditions.

A fresh submission with inheriting Tasks takes one policy snapshot before any
authoritative submission, Group, or Task lock. The read has a 100 ms submitting
thread wait budget for the whole batch. Blocking filesystem work runs in at
most one outstanding daemon read worker per submitting process; a blocked slot
is never replaced or joined at exit. A timeout, occupied slot, or read failure
freezes false for all inheriting Tasks, with bounded diagnostic. Explicit
requests skip the read. During Group resolution, a snapshot applies only when
its identity equals the resolved Group; a mismatch freezes false. A successful
read sees one complete atomic revision. Policy commit order and submission
commit order need not coincide. Dry-run previews only and reserves no revision.

The first `preparing` Submission Operation atomically stores a top-level
`live_progress_selection` object. Version 1 has exactly `version`, `selection_digest`, and `tasks`.
Each ordered Task entry has exactly `task_id`, nullable `requested`, boolean
`enabled`, `source` (`explicit`, `group`, `default`, or `unavailable`), and nullable
`group_policy`. The latter is non-null only for `group` and contains exact
`group_identity` and positive `revision`. Explicit entries equal their request;
all other sources require null request, and default/unavailable entries disable
observation. The ordered IDs exactly match resolved Task IDs without duplicates.
The lowercase SHA-256 digest covers UTF-8 JSON of only the tasks array, with
sorted keys, compact separators, `ensure_ascii=False`, and no nonfinite values.
The namespace is immutable after preparation and follows Operation retention.
Unknown fields/versions, bad types, mismatched identities, or a bad digest turn
only this advisory selection off with a bounded diagnostic. Historical missing
metadata is off and is never resampled from today's Group default. Task truth and
the strict resolved-context digest remain unchanged.

Canonical raw submission input contains each non-null explicit
`live_progress` request after CLI/manifest precedence and omits null. Group
policy, revision, and resolved booleans never enter the raw digest. Thus a
changed explicit request conflicts under the same idempotency key, while a
later Group default does not. Reuse an existing Operation before reading policy.
Recheck under the keyed lock; if another caller won, discard a speculative
snapshot and use the winner's stored selection. A crash before durable
preparation may resample; recovery after it and Task retries cannot. No progress
snapshot participates in submission recovery. Supported old writers must retain
this additive namespace when updating an Operation; mixed versions may lose
richer observation but cannot change training eligibility.

Frozen-enabled Tasks alone may receive separate optional v2 and v3 contexts and
mailboxes outside authoritative launch locks. Channel failure or delay cannot
block valid training launch. Provisioning must not wait synchronously for
observation I/O, and viewer/window creation cannot delay heartbeat, lease, or
dispatch. Off Tasks add no extended runtime context, callbacks, scan, or viewer.
The existing detached runner, log descriptors, guardian, and cancellation
authority remain unchanged. The agent samples locally and projects snapshots
through isolated shared transactions; failed, stale, or missing progress is
never execution truth.

The local progress coordinator keeps at most 64 cached Project owners, samples
at most 16 bindings per pass, and counts at most eight local directory entries
per sampled binding, rotating the v1, v2 and v3 context directories. Names that
are invalid, irrelevant, or have no mailbox still consume this budget. Evicting
an idle owner parks its directory cookies, protocol alternation, and retry time
in atomic advisory JSON at `<project-runtime>/progress-coordinator/scan.json`.
Successful observations and consumed publications checkpoint only the Attempt's
sampling/publication deadlines and initial/final allowances at
`progress-coordinator/v<protocol>/<attempt-id>.json`. Projector payloads remain
bounded in memory; existing local and freshly observed shared snapshots restore
payload/publication facts. A reloaded owner rereads the mailbox rather than
trusting an evicted candidate. Thus a roster larger than the cache cannot reset
a finite context census or continually postpone a successful sampling deadline.

These checkpoints are disposable MachineRuntime coordination, not shared truth
or a transport protocol. They are bounded reads, matched to exact context and
registration generation, and accepted only within the creating coordinator's
clock scope. Restart never trusts a previous process's monotonic deadlines and
uses existing snapshot recovery instead. Missing or malformed checkpoints are
ignored. A checkpoint write failure retains the current owner rather than
resetting its successfully advanced cadence; pending progress requests and
unconsumed projections are never eviction candidates. Failed scan-checkpoint
writes keep that owner, defer its parking retry for one second, and allow other
eligible eviction candidates to proceed. Unchanged scan positions need no
replacement write. Retiring an Attempt removes its cadence checkpoint; terminal
Task cleanup also removes it when the context has already retired, without
changing persisted cleanup cursor numbering. No upgrade command or shared
schema change is required for these optional caches.

Required evidence covers one-revision batch selection, set/read and identity
replacement races, timeout with a blocked filesystem read, one worker slot and
late result discard, same-key replay and crash recovery, old metadata fallback,
Task retry, and absence of policy I/O under authority locks. Policy revision
must not invalidate an otherwise valid submission commit.

## Task observation publication and indexed traversal

Task JSON remains authoritative. `indexes/task-observation` contains only a
rebuildable query projection; scheduling, leases and process ownership do not use
it as authorization. Lifecycle states are absent, building, active and degraded.
Only active clean state may serve pages. Missing/building state returns
`index_not_ready`; corrupt, dirty or degraded state returns `index_unavailable`.
Reads do not trigger repair or fall back to an inventory.

Each generation identifies a shared `indexes/task-events/<epoch>/` snapshot
and per-machine framed event streams. A local SQLite cache replays the snapshot
and subsequent frames. Replay and compaction work are separate from the candidate
budget. Each request normally inspects at most `max(page_size, 256)` candidates
(maximum 1000). Explicit candidate limits use the same 1–1000 range. Ordered SQL
seeks use one lookahead row. A continuation resumes strictly after the last
inspected key, including stale and deleted candidates. Task IDs use the existing
ASCII identifier syntax and fit the 250-byte filename stem limit.

A Submission publishes all members at its durable commit. Staging writes no
visible upserts. Replay includes previously staged files. Rebuild checks the
owning Submission before indexing a member and stops on unverifiable evidence.
Direct Task listings, inspection and bounded selector fallbacks also verify the
Submission. An unknown outcome cannot certify a unique match. A writer that
cannot verify membership can persist recovery truth only after invalidation and
leaves the generation unavailable for repair.

The commit and rebuild slice use the same observation fence so a member skipped
during staging is covered by the batch append or a subsequent rebuild.

The lock order is schema, optional Group, Task, then observation. Ordinary
membership changes, deletes and Submission commits serialize with rebuild.
The writer advances the revision and durably marks a clean active or building
generation degraded and dirty under a Project activation transaction before
changing visible truth. Failure to invalidate prevents that change. Only this
writer can restore its clean state, after durable event append. Unchanged
memberships need no publication. An absent or already invalid generation stays
unavailable across later writes until capture from truth. A failed append never
undoes truth. Agent observation maintenance detects interrupted publication
without needing a final action from the failed writer.

Published stream boundaries are a permanent, additive feature of task-events-v2.
On the Project format 7 development line (package metadata 1.4.7, targeting
1.5.0), normal deployment and recovery are L1. Install the package and restart
the global Agent one machine at a time. Training continues. No Project
conversion or fleet barrier is required. Mixed operation with the preceding
format 7 implementation is supported throughout rollout and rollback.

Each publishing writer and rebuild capture records a version 1 `committed.json`
inside its machine stream. Under the stream lock it durably replaces this
bounded record after the batch fsync and before clean publication or capture
progress. The Project ID, epoch and machine bind a segment sequence and a
complete byte offset. Raw appends never lower that minimum. Compaction may
retire it after a durable snapshot covers the position. Readers, repair and
append reject a missing or shortened covered segment without snapshot evidence.
An extra unfinished suffix beyond that position remains recoverable.
Agent maintenance checks the local machine stream. A resumable full audit
checks one machine stream per slice, persisting its generation and directory
offset. A shortfall must still be present in that generation under the schema
and observation locks before it triggers a rebuild. Before rollback, repair
known shortfalls and verify their counts and pages with the updated reader.

Older readers ignore the file. Older writers need not create or advance it.
Missing evidence remains supported indefinitely and confers no proof.
Detection covers witnessed suffix loss on an existing machine stream.
It cannot certify a legacy append, a lost witness, a missing stream directory,
equal-length rewrites, or bytes overwritten by an older writer before inspection.
The check adds no lock to warm reads and no scan of Task truth.

A cache sync calculates replay offsets and applies updates in one write
transaction. Before consuming rows, pin one SQLite read view, match the epoch and
watermark and recheck the shared generation, revision and clean state. A partial
trailing frame never qualifies for warm cache reuse. Before querying candidates,
a synchronization conflict permits one fresh view if the same generation is
clean and active at a strictly higher shared revision. Dashboard shares this
retry with enrichment. I/O errors, corrupted frames and unavailable generations
do not qualify. Release the view before Task hydration. ID and history pages check the clean generation and stream
watermark again before enrichment. Concurrent publication may return
`index_unavailable`. Missing truth skips a candidate. Unreadable or malformed
truth fails the page. Cursors bind Project identity, normalized filters, order,
generation and last inspected key. Cursor values never become filesystem paths.

Unfiltered traversal retains cursor version 1 unchanged. An exact Task-name filter uses cursor
version 2 and adds the case-sensitive name to the bound filters. A version-1 cursor cannot acquire
a name filter, and a version-2 cursor cannot change or remove it. Name filtering happens after one
bounded candidate-page read and before dependency evaluation; nonmatching candidates still advance
the cursor, and the query never reads more pages merely to fill the requested result size.

New roots initialize an empty active generation. The [L2 machine coordinator](qexp_upgrade_guide.md#coordinated-observation-upgrade-from-147-to-148)
invalidates the previous generation before publishing `task-events-v2` under
the exclusive schema lock. This prevents reuse of pre-upgrade stale negatives. The global agent advances repairs across
registered Projects independently of scheduling. Writers publish while
building. Durable bounded directory capture and namespace revision checks prevent
activation from overtaking uncaptured truth. Concurrent namespace replacement can
defer completion without disabling compatible scheduling.

Interrupted in-place publication invalidates its generation. Background repair
builds another generation from truth and expires old cursors. Cleanup advances in
bounded deletion steps and does not follow symlinks or delete the current
generation. A malformed authoritative source remains degraded until repaired;
doctor requests a new build without completing a history scan inside a page query.
Performance qualification, including dependency reads and shared-storage costs,
is separate from these structural protocol bounds.

### Dashboard counts and phase recency

Each Task stores `state.phase_changed_at` as a UTC timestamp at second resolution.
The Task writer publishes it atomically with the phase on creation or a phase
change, including retry. A same-phase save preserves the durable timestamp.
Recency is best-effort wall-clock order across machines. Task ID ascending
breaks ties within a second.

Phase counts and recency samples come from live rows in the same SQLite view.
History cursors encode twelve digits of seconds until 9999-12-31T23:59:59Z, a
hyphen and the Task ID. Rebuild derives counts and order from committed truth.

`observer.read_dashboard_summary` copies counts and sample identities (Task ID,
phase and phase-change timestamp) under one generation and revision. Only a
clean active generation supplies exact counts. An unavailable index returns
empty count evidence and `counts_exact=false`. Enrichment outside the lock
reads current Task and Attempt information. A revision change permits one retry
using the remaining candidate-read budget. When the budget is spent the caller
gets the snapshot phase, even if the Task has since moved. Overlapping failed
and terminal samples share enrichment within a snapshot.

## Scoped progress v3 and bounded list observations

Progress v3 is the canonical advisory writer and reader for Attempts. Frozen
live-progress selection controls detailed authorization and rendering. Basic
activity uses v3 even when detail is disabled. The v1/v2 read-only rollout
transition has been purged. The writer uses QEXP_PROGRESS_V3_PATH, local progress/<attempt>/latest-v3.json,
progress-v3-contexts/, progress-v3-observed/, shared progress-v3/<task>/<attempt>.json,
and progress-coordinator/v3/<attempt>.json. No Task/Attempt schema changes.
Context and snapshot envelopes retain exact v2 identity fields with version 3.
Payload keys are exactly protocol_version, update_id, activity, overall, metrics,
completeness. Activity has exactly stage/current/total/unit/message. Nullable
overall has exactly current/total/unit/label. Snapshot progress excludes update_id.
V2 text, metric, completeness, 8 KiB payload and 16 KiB snapshot bounds apply.
Semantic deduplication includes all values; advanced_at changes only for
activity stage/counter/unit or overall counter/unit, not label/message/metrics.
Independent channel retries retain one source update ID and cannot block
execution or another channel.
Cleanup shares the Task progress lock without renumbering durable cursor stages.

Observation policy resolution is distinct from safe-off launch resolution.
Use the already-read Task submission_operation_id, validate Operation identity,
ordered resolved task_ids and strict live_progress_selection including digest
and Group identity. Return enabled, disabled or unknown. Unknown reasons are
policy_reference_missing, policy_operation_missing, policy_selection_missing,
policy_identity_mismatch, policy_invalid, policy_oversized, policy_read_failed.
Read at most 8 MiB plus one byte before decode; cache success/failure once per
Operation per command, retaining only returned Task selections. No Group reads.
Disabled skips v2 and exposes only basic activity and snapshot metadata from a
valid v3 observation. The reader returns null overall, empty metrics, and
completeness with `complete: true`, zero omitted metrics, and no reasons.
Unknown keeps all channels eligible.

Dependency fields in a list or page share prerequisite Task reads and the dependency schema
capability within that query. Cleanup operation checks and the indexed page revision check remain live.

List enrichment shares one Attempt read and at most three snapshot reads per row. A successful
registration read opens an observation window for active rows on that machine. One registration
reread closes the window after snapshot collection. An opening failure applies to that row and a
later row may retry. A changed or unreadable closing generation invalidates participating progress
observations. Each enriched row retains its final Task reread. Across
N rows and U referenced Operations this is at most 7N+U <= 8N record reads beyond
initial query and separately requested dependency checks. Basic/location-only
views do no Operation reads. Cleanup/no-Attempt truth skips unnecessary reads.
Final Task selection signature includes revision, projection, submission
Operation, Attempt ID/number, claim identity/token/machine and cleanup. Any
change marks all enrichment changed_during_read. Required Task reread failure
remains a command error. Registration changes invalidate progress identity.
Task-wide identity/cleanup errors override candidates. Otherwise available
candidates win; absent any, unavailable precedence is identity_mismatch,
invalid_snapshot, read_failed. Pure renderers do no domain I/O.

V1/v2 remain permanently supported. L1 rollout installs the package and restarts
the global agent machine by machine without interrupting running training,
Project migration or a fleet barrier. Existing producers retain original
channels. New Attempts receive v3 with detail controlled by frozen selection. Released-source
coexistence must cover old cleanup/writers, supervision, scheduling and final
outcome recovery separately from new-Attempt activation.

## Machine Idle Job ownership and admission

Idle Job uses machine-local `idle-job/config.json`, with a versioned `idle_job`
configuration envelope and revisioned updates under the existing config guard.
Global agent-mode changes use the same guard and reject on-demand mode while
Idle Job is enabled.

`idle-job/status.json` permanently retains the strict v1 `idle_job_status`
member. An optional sibling, `idle_job_demand_detail`, is published atomically
with that member within the existing 65,536-byte limit. It contains `code`,
`agent_instance_id`, UTC `observed_at`, nullable `since`, nullable `project_count`,
and `projects` (at most three samples). Each sample has `project_id`, `migration`,
`phase`, `state`, `last_progress_at`, and `detail_command`; unavailable details are
null. This is additive, permanent optional diagnostic support, not a temporary
format adapter. Existing readers select the v1 member; new readers accept
v1-only envelopes. Invalid or unencodable optional detail cannot invalidate or
prevent publication of base status.

Current supervision uses local observations only. It does not enumerate
Project blockers or collect migration evidence. Readers retain earlier
Project samples, migration progress and guard reasons during rolling upgrades.
These diagnostics never participate in scheduling, admission or repair.

Detail accompanies only `unknown_demand` waiting/stopping decisions and clears
in the same publication as a superseding outcome. The per-start agent identity
must not be the MachineRuntime identity. `observed_at` is the time of the demand
observation published through the existing decision path; status reads and
heartbeats cannot refresh it. Continuity belongs to this process only: changed
check/scope, a non-unknown decision, or restart resets `since`; truncated scope
may use null when cheap full-scope continuity is unavailable.

Machine status exposes the optional value as `idle_job.demand_detail`, null for
old files, malformed detail, or superseding ownership/configuration outcomes.
Display adds `live` and nullable `elapsed_seconds`. Live requires a verified
running agent with exactly the recorded instance ID and observation age in
[0, 60] seconds. Otherwise valid detail is last observed, without duration,
including stopped/unverified agents, retained files from previous starts, and
future timestamps. Malformed identity/time fields invalidate optional detail.
Elapsed duration additionally requires non-null `since <= observed_at`. These
freshness rules are display-only and never cause writes or affect scheduling.

Machine intake and doctor assessments compose `capabilities.idle_job` (`L0`
additive observation-only) across all return paths using directory-descriptor-
anchored (`O_DIRECTORY | O_NOFOLLOW`), non-blocking (`O_NONBLOCK`), strictly
bounded regular-file reads without calling `get_machine_agent_status()` or
creating locks or runtime directories; host and Linux boot-ID lookups are
similarly bounded. They share the agent-liveness (`agent_unavailable`) and
`display_demand_detail()` freshness verification against the already-verified
running agent identity. Authoritative `blocked` evidence, invalid configuration,
and contradictory active records are preserved over retained ownership
reconciliation (never downgraded to `disabled` or false `healthy`), setting
`detail.training_admission_impact: "may_block"` when unresolved ownership or
cleanup uncertainty can block admission; cleanly stopped agents never report
`healthy`. Capability assessment failures are isolated and never mutate
`intake`, `issues`, `requires_action`, or command exit codes.

An optional sibling `idle_job_interval_detail` in the same v1 status envelope
records `idle_elapsed_seconds` at publication and nullable `last_reset` and
`last_stop`. A supervisor-issued stop records its check, instance ID, and UTC
request time, including when a restarted supervisor adopts a running instance.
An established interval's clear or replacement captures one bounded check name,
nonnegative monotonic `elapsed_seconds`, and UTC `reset_at` before replacing
its start time. When training has already requested a stop, observing the
stopping owner ends the interval even if dispatch last reported quiet.
Elapsed time is sampled when supervision observes the invalidation. The external
request does not create a supervisor-issued `last_stop` record.
Repeated unknown observations with no active interval preserve
that record. A supervisor restart starts a fresh history. Status exposes
`idle_job.interval_detail` as last observed, or null when absent or malformed.
The existing envelope size bound applies. If enriched publication fails, the
supervisor retries the base status and retains its reset record in memory.

`idle-job/ownership.json` is an independent versioned ownership envelope. It
binds runtime ID, boot ID, unique instance ID, phase, config revision, resolved
GPU IDs, parent PID/start ticks, and creation time. Per-instance `intent.json`
precedes spawning; `supervisor.json` and `process.json` record exact process
identities before the user command can run. `stop.json` requests termination;
`exit.json` records verified terminal cleanup. Unknown or malformed ownership
blocks admission and replacement rather than being discarded. Machine identity
replacement includes Idle Job in its local execution obligations.

Both CPU and GPU reservation admission acquire the outer machine-local
Idle Job admission guard. Once existing resource/policy checks prove training
eligible, admission publishes a demand revision and requests an owned Idle Job's
stop. It must not grant a training reservation until ownership is released.
New launches persist a v2 intent and publish v2 ownership in phase
`prepared` under machine admission exclusion. Successful durable publication
(`T_owner`) assigns cleanup responsibility to that instance. Admission treats
every retained phase as occupied. A failed directory sync after replace can
leave a visible owner. Reconcile using the exact identity and process evidence
before releasing resources. Helpers may start during preparation but must await
a private, process-bound, one-shot permit. A prepared instance appears as
`waiting/preparing` until authorized or stopped. On recovery, v1 launching,
running and stopping records retain their original interpretation and version.
GPU and CPU reservation locks are never nested. Idle Job consumes no Task
reservation IDs, and its occupancy is not subtracted from training eligibility.

Ordinary dispatch resets the volatile `last_cycle_training` to `unknown`
at entry and combines both lanes. No extra queue scan or scheduler call is
permitted. The on-demand exit flag remains independent.

* `busy` wins for provisional or active occupancy in the final combined
  snapshot, pending launch handoffs, successful claims or launches, outstanding
  claim offers, and candidates passed to primary claims or granted borrow
  claims. If local placeholder cleanup blocks a granted borrow, the same
  retained candidate stays busy during asynchronous primary-emptiness
  revalidation. A retry always requires a fresh grant. A replacement candidate
  cannot inherit this priority. A candidate that disappears can cost one fresh delay.
* `unknown` covers unusable local capacity or missing final occupancy evidence
  when no busy condition is established.
* `quiet` covers other completed cycles, including an empty registry. Pending
  asynchronous responses, maintenance retries and Gather quiescence alone do
  not constitute training work.

Lifecycle delivers once after admission closes and before readiness publication.
Skipped or failed dispatch, including observation, claim or admission-close
exceptions, yields unknown regardless of the previous value. A later publication
failure cannot repeat delivery. A failed tick invalidates credit, closes any
permit and retains stop intent for reconciliation on the next turn.

Busy or unknown clears the interval and requires exact owner cleanup. On quiet
cycles, use the dispatch GPU view and machine policy. A changed configuration,
device selection, policy, handoff membership revision or durable demand revision
requires a fresh monotonic interval. Both delay and retry deadlines must pass
before preparation. Uncertain ownership prevents replacement. Preserve the
retry receipt across recovery so a natural exit is charged once.

A periodic cold scan at an unchanged activation checkpoint reopens every
service lane. Scheduler activation and quiescence retain their own evidence.
Idle Job does not consume or acknowledge these lanes. The L1 change requires
no Project migration. Preserve schema 7 activation transactions and registration
lease rules for scheduling and for machines still running the previous daemon.
Where the bridge lacked activation-aware writers, offline migration still
advances the checkpoint before committing schema 7. The following guard
requirements apply to the previous daemon during overlap.

| Authoritative change | Writer exclusion and evidence before visibility | What the next guard requires |
| --- | --- | --- |
| Submission commit, including large receipts and resumed commits | Submission protocol locks and a pending `submission_commit` activation around the committed source and receipt publication | Updated checkpoint after commit or unknown while pending |
| Task retry, newly shared offer, ready generation or queue change | Task authority and ready-route fences, with pending activation around eligible queued Task truth | Current ready-route census at the new checkpoint. A due offer becomes locally shareable at publication of the shared Task, after its eligibility deadline |
| Dependency release | Task authority with pending activation around authoritative upstream success, including standalone Tasks | Re-evaluate the dependent from committed upstream truth |
| Group pause or resume | Group writer lock and pending activation around dispatch state replacement | Re-evaluate dispatch state even after a resume/pause pulse |
| Membership admission, worker role, quota and removal | Submission commit, Group authority and affected primary route transactions | Rescan the affected roster and ready routes when their checkpoints change |
| Cancellation or failed attempt | Retirement of the old ready generation removes demand. Retry, dependency satisfaction or the next eligible publication must invalidate the earlier proof | In-flight activation requires unknown. An advanced checkpoint on failure starts a new observation without asserting demand |
| Registration, scope or executor change | Matching machine, generation, canonical root, registry revision and executor epoch. Successive safe lease horizons must overlap | Require a fresh interval after a gap, replacement, enablement change or epoch change |
| Local capacity, config, handoffs and reservations | Local admission exclusion, versioned policy/config, handoff membership revision and durable training-demand revision | Match all revisions, including a reservation/release or policy ABA, and observe both CPU and GPU lanes |

Checkpoint publication follows the business write. A pending record survives
failure between the two. After a failed or uncertain operation, a guard can
accept only a recovered current checkpoint and a new complete census. An empty
scan alone cannot reconstruct the previous interval.

Current supervision never orders launch against remote Project commits.
A submission committed after a quiet observation may precede GO without
preventing it. Discovery depends on ordinary scheduling with no fixed remote
preemption deadline. Recheck local configuration, ownership, stop intent,
handoff revision and both reservation lanes under the applicable local fences
before preparation, continuation or permission. Provisional attachment and
legacy occupancy import still pass through local admission and advance demand.
Even a reserve/release pulse invalidates earlier permission.

The supervisor accepts the permit for the exact prepared instance and sends
guardian GO under the same local admission guard used by training (`T_go`).
The permit carries the durable machine demand
revision observed at authorization. A changed or unreadable revision rejects
GO, including when training published demand and then failed to write the stop
record. Expiry applies through GO. Earlier effective
revocation suppresses execution. After GO, admission waits for confirmed cleanup,
including when the command has yet to publish process evidence. A guardian
registration alone proves preparation. A v2 running report additionally
requires a command-start witness. Closing the permit channel or restarting the
controller cannot recreate launch authority from durable ownership.

Local decision reads share a 50 ms monotonic budget starting at tick entry.
Timeout invalidates the interval. There is no Project lock pause or grace
period. The supervisor loads its initial
configuration outside the machine admission lock. It uses one background read
slot for ownership and process evidence, final configuration and demand revision,
and CPU lane policy. The decision thread holds the applicable local locks and
releases them on timeout. A pending read cannot update supervisor state or
persisted ownership, and stop retries defer while that slot remains occupied.
Reconciliation writes remain on the supervisor thread under the ownership fence.
The supervisor attempts the admission lock without waiting when reconciling a stop.
If it is occupied, the supervisor invalidates the interval immediately. On the
next available turn it reconciles ownership before accepting fresh idle evidence.

On Linux a supervisor and a separate process-group guardian use parent-death
signals and pidfds. The guardian persists its identity before a GO handshake,
launches the command with `shell=False`, and owns cleanup of ordinary descendants.
Abrupt agent or supervisor death therefore cannot leave a running unmanaged
command group indefinitely. Direct PID signalling is not cleanup authority.
Commands that detach into another session are unsupported, and this mechanism is
not security isolation. Log write failures also require bounded process cleanup.

Machine-only daemon readiness additionally checks orphan Project partitions with
bounded local discovery, including directory replacement and symlink rejection.
This prevents an empty registry from erasing unresolved local ownership evidence.
Idle Job supervision starts before readiness publication; command delay and
command failure remain independently observable. An unknown demand observation
resets the continuous idle interval, and restart requires a fresh interval.
Readiness and Idle Job share one partition scan observation per cycle. A pending
rescan preserves an already established idle interval but cannot permit launch;
the next complete clear sweep is required. Initial incomplete discovery cannot
start the interval. Discovered evidence, scan errors, or changed registry/root
identity invalidate it. When an instance exists, a local scan can use up to
5 ms of additional inspection after its initial 64 entries, capped at 4096
entries in the turn. A pending scan cannot prepare a new helper. A prepared
helper awaiting permission may wait only until expiry. An incomplete sweep
requires stopping an instance with permission sent or a running command.
Agent stop includes the configured Idle Job grace and
bounded cleanup allowance, and reconciles retained ownership after agent exit.

## Retired generation scheduling readiness

Activation registration and acknowledgement distinguish a retired generation from a stale
process fence and transient I/O. Only current executor and binding evidence establishes a
block. Independent bounded binding checks and publication continue while retries of the terminal
operation cease. Project records identify runtime and generation and distinguish first detection,
last confirmation and publication. Either expired evidence or expired publication yields unknown.
Only successful current-generation consumption and scheduling verification clears the incident.
Project-scoped notification configuration governs one durable fault and one verified recovery event
per affected generation.

Recovery compares the preview identity and configuration under the registration mutation boundary.
Persist the operation identifier and selected successor before mutation. Reconcile interrupted
writes against exact identities, preserving retirement evidence and later administrative decisions.
The disabled successor carries a durable enable guard through offline precheck and confirmation.
The first enable and its confirmation must commit together. Runtime startup remains independently
retryable and does not participate in the enable transaction.

An available agent checks and publishes on a 15-second cadence, subject to isolated
worker admission and filesystem availability. Publication or confirmation aged 60 seconds
expires at the reader. Cached republication preserves the last confirmation. The offline
successor precheck has a five-second observation budget. On expiry the operation remains
resumable with ordinary enable guarded.

The first authorized rebind establishes MachineRuntime registry version 3 before persisting
the operation. This permanent format fences local writers that cannot preserve confirmation
receipts. Version 2 remains supported for ordinary runtimes. A live agent must advertise
recovery support in its local process identity before the transition. Local commits compare
the target row and retain concurrent peer changes. A short, nonblocking local lock acquisition
separates those commits from potentially stalled Project filesystem access.

## Historical Attempt log readiness

The bridge first pins each verified owner at registration protocol
`qexp-registration-replacement-v1+standard-logs`. Replacement preserves the
slot protocol. In Projects that already require `standard-attempt-logs-v1`,
new registrations publish the pinned protocol on acquisition. An interrupted
first acquisition can roll back its unpublished local binding while the shared
schema continues to fence old writers. On historical Projects, enrollment
starts after earlier migrations have completed. The
bridge checkpoint occupies an extension field in the canonical upgrade journal.
Released coordinators preserve that field and continue to own the same cursors
for historical migrations as upgraded coordinators. A 1.3.34 process cannot renew a pinned slot even within the
same generation. The scanner verifies one slot under the registration lock
and restarts the roster pass on insertion or removal.

The bridge records the writer fence in `schema/version.json` as required
capability `standard-attempt-logs-v1`. A completed
`schema/attempt-log-readiness.json` binds the Project identity to the
current inventory generation in
`schema/attempt-log-generation.json`. Replaying an earlier completion receipt
after invalidation cannot restore readiness. Missing, unreadable or mismatched evidence leaves the
Project unverified. Before publishing an unsafe Attempt reference, a bridge
writer atomically marks the inventory pending under the log-generation lock.
Inventory completion takes the same lock. A new claim holds the shared side after
acquiring Task authority and verifies readiness there before committing. A new Submission
rechecks readiness under the shared log-generation lock after acquiring its submission
fences, and holds it through publication of the outbox, operation and idempotency mapping. If a current
Attempt loses its canonical log, its writer rotates the generation and retains the
previously verified generation in the invalidation record. A matching Project receipt
allows inspection and reconciliation of existing work. New submissions and claims
remain blocked until the restored inventory is certified. Status reads fixed-size metadata.

A standard shared reference denotes `logs/TASK/ATTEMPT.log` in the Project.
An Attempt that reached process creation requires a regular shared file even
when its references are empty. Bridge-created claims declare the shared log
layout at creation, so the brief interval between launch authorization and
opening stdout does not invalidate a verified inventory. Historical claims
without this declaration require log evidence after authorization. A custom reference or symlink blocks completion.
For historical machine-private files, the execution machine verifies an
independent file-identity witness and authorization for this Project before
writing shared bytes. A conflict at the canonical destination preserves both
the existing file and the original reference.


## Discarded timeout evidence in 1.4.0

The owner-approved 1.4.0 cutover discards timeout-retirement evidence as runtime
input. Records with a `timeout_decision_retirement` envelope and decisions whose
`authority_outcome` is `holder_safe_deadline_elapsed` are ignored unconditionally
by recovery, startup reconciliation, diagnostic and capture scans. Their proof,
state and referenced process are not validated. Existing files may remain inert;
no conversion, signal replay or retirement repair is performed. Explicit current
stop decisions retain their normal validation and recovery fences. This changes
the previous retained-retirement interpretation contract intentionally.

Task persistence and ready markers use explicit `gpu` or `cpu` lanes. The Python
`TaskSpec` constructor defaults to GPU and serializes that explicit lane; stored
Task records require the lane field.

## Offline compact Task identity cutover

A new Project requires `compact_task_id_v1`. Existing Projects cut over under
the exclusive schema lock after the bridge and the administrator's Project-wide
drain and storage isolation. The migration writes `task_id_v140_migrating`
before moving any records. It persists its ID map and stages the source Task
and operation directories before rebuilding their replacements. Retries reuse
the same map. Only the offline process can complete a fenced cutover.

After rebuilding a Group, discovery verifies up to 64 membership slots per call.
With source debt exhausted, an advancing contiguous prefix permits another slice.
A gap, conflicting slot or pending finalization blocks verification and leaves
the Project fenced. Cutover requires complete coverage through the Group tail.

A historical `starting` Attempt may pass inventory when an explicit supersession
receipt and its matching ownership annotation establish detached ownership. Verify
the original operation ID, numbered Attempt, machine, reservation and token,
an advanced Task fencing epoch, and an empty claim. Read the later Attempt by
its current number and check the recorded successor identity and outcome. A
terminal Task can retain the number with a cleared current ID. Initial dry-run
and apply perform these checks before fencing. Local reservations and log
readiness remain independent gates.

The rename map binds the original receipt identity to the converted Task.
Exact-ID replay looks up the historical Attempt under the new Task directory,
validates the operation using the original Task ID, and addresses the original
audit event. Retry can repair a missing historical annotation after a Task-first
commit. Offline admission requires the complete evidence on disk.

Committed admission baselines preserve Submission ownership, immutable Group
membership sequences and frozen observation choices. Old replay keys expire.
The final schema publication follows reconstruction of Ready, dependency and
Task observation indexes. See the [retired offline procedure note](qexp_upgrade_guide.md#retired-140-offline-task-id-migration-qqtools-compat-0029).


## Explicit retirement of a peer generation

Retirement is an L1 operation within the current-format 1.4.0 baseline. The caller inventories
Task and Attempt ownership before taking the Project registration and target machine locks.
Under those locks it verifies Project identity, the local binding, the expired generation,
the clock skew allowance, absence of a name reservation, and the inventory under the schema fence.
An incomplete inventory or a changed preview prevents publication. The registration records
`state=retired`, `retired_generation`, `retired_at`, `retired_by_machine`, and `retired_reason`.
Recovery participant admission omits this generation. Ordinary renewal and reactivation
cannot restore it. Same-name explicit registration creates a new generation.

Because retirement establishes zero unresolved shared Task or Attempt ownership (and logical
machine rename similarly leaves the old name in `state=superseded`), terminal Task cleanup
automatically waives `retired` and `superseded` peers lock-free by populating
`acknowledgements[<machine>]` with L1-compatible acknowledgement and waiver provenance fields.
If a retired host later re-registers (`qexp project register --adopt-existing`) reusing its old
`runtime_root`, stale local reservations self-heal via missing-Task maintenance (`task_missing`)
and local responsibility-ledger memberships self-heal against the completed cleanup tombstone's
populated `acknowledgements[<machine>]` entry and final exit observation; residual
`<runtime_root>/logs/<task_id>-*.log` and `<runtime_root>/progress*` files for already-completed
cleanup tombstones are not revisited and remain benign, non-blocking local orphans.

A migration waiting at activation on `writer_floor` may declare `allows_idle_census`,
`allows_recovery_admission`, or `allows_agent_exit` independently in its phase result detail.
Each declaration requires the sole pending migration, no local slice in flight, clear blocking
flags and no error. The established standard Attempt log wait retains its existing permissions.
Only older agents consume census permission for Idle Job. Recovery still verifies its manifest
and every participating machine. The on-demand agent stays resident for other pending probes.

### Project maintenance drain and local lock diagnostics

A disabled binding with owned work is `draining`. Local evidence inspection
counts reservations in all four lanes, recovery evidence and ledger membership.
Unreadable evidence prevents a complete drain result. Project and machine views
use the same blocker rules. Stopping the agent remains possible and reports
remaining local work. Daemon machine-only readiness requires verified empty
inventory. On-demand startup retains its enabled-binding prerequisite.

A regular `authority-diagnostics/control-plane.json` written by an identified
control-plane producer is advisory. The path, envelope, identity, timestamp
and reason must validate. New local backfill and retained-source enumeration
skip that file and preserve their cursors. A previously journaled source read
finishes through the existing capture protocol.

Under the disabled binding and local capture and evidence fences, drain may
retire a historical membership for that diagnostic using the existing Ledger
generation and handoff. It must prove the diagnostic remains in the recorded
root, both locator fields are null, and no conflicting evidence, writer or
cleanup receipt owns the same identity. Imported members also require
completion and the exact retained-source hold for that binding. The diagnostic
stays present through retirement so interruption can be replayed. Empty
memberships release imported source retention through the existing protocol.
Removal can then discard the local partition. Ambiguous provenance prevents
repair and surfaces in drain. These changes support L1 machine-rolling
deployment with the existing Ledger, checkpoint and health record formats.

The isolated maintenance worker and explicit drain service retain a per-Project
reverse traversal position for each ledger bucket and directory positions
for unindexed local evidence. A retained Attempt yields its turn to later
entries across bounded calls. Isolated agent servicing and explicit
`project drain` use the same cleanup proof. Cleanup uses current binding and
registration ownership, quiescence, matching archived claims and terminal proof.
After a cleanup evidence error, explicit drain sweeps remaining local entries
within its deadline, reports bounded distinct errors, and exits 1 for a
completed sweep with unreadable evidence. Settled background cleanup probes
begin at 30 seconds and double up to 300 seconds while debt persists without
retirements. Retirement, cleared debt, a new binding identity, or a requested
upgrade probe resets the interval. The worker can report retirements in the
existing machine-local diagnostic, keyed by request ID. This optional field is
L0 compatible with existing readers.
Interrupted cleanup retains its durable evidence. An abandoned membership-blocked
removal records the matching operation, keeps the worker draining, and replays
terminal supersession and retirement of the active index under Group locking.

Isolated workers announce blocking schema, upgrade and registration lock
acquisitions in machine-local records. Agent status attributes a wait to the
current worker request, PID, start identity and executor epoch, and reports the
lock path and elapsed time. Holder identity is unknown. Release, process exit
or replacement ends the live diagnosis.


### Persistent Project I/O workers

The agent prewarms one local worker and dispatches requests over a Unix
sequenced-packet socket. The worker publishes the existing durable result and
acknowledges the exact request only after it returns to its request boundary.
The controller reuses the PID only after verifying a completed result, that
acknowledgement, and the current executor epoch. Failures close the worker
channel and retain the existing PID-absence reconciliation path. Machine-local
slot locks survive a controller exit while the process holds them. The active
and abandoned process budget is four workers.
