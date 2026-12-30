---
doc_type: spec
status: active
updated_at: 2026-12-26
archived_at:
---

# qexp Runtime Spec

## Format-7 Clean-Break Cutover (Owner-Approved L3)

The live `qqtools.plugins.qexp` runtime implements the L0–L4 layered architecture (`kernel`,
`storage`, `machine`, `isolation`, `project`, `execution`, `projections`, `agent`, `app`, `entry`)
with flat Format-7 `schema/version.json` (`name: "qexp-runtime"`, `format: 7`,
`minimum_reader_format: 7`), `ProjectStore.initialize_project` (`project/store.py`), and the
3-file pure-stdlib `qqtools.qexp` progress SDK. Legacy Format 5/6 and nested-Format-7 roots fail
closed before mutation (`FailClosedError`). See
[Format-7 Clean-Break Cutover (Owner-Approved L3)](qexp_upgrade_guide.md#format-7-clean-break-cutover-owner-approved-l3)
for the L3 operational cutover, rollback boundary, and forward-recovery procedure, and
[qexp-architecture.md](../../development/qexp-architecture.md) for the package DAG and file map.
See [ADR-QEXP-0013](../../adr/qexp/0013-format7-clean-break-layered-architecture.md) for the schema and isolation boundaries.

### Invariant ownership consolidation (Format-7)

Surviving Format-7 runtime invariants from four retired pre-Format-7 specialty specifications have
been consolidated directly into this document (while resumable maintenance and obligations remain in
[qexp_maintenance.md](qexp_maintenance.md)):

| Retired Specialty Spec | Format-7 Surviving Invariants & Owner Section Here |
| --- | --- |
| `qexp_local_responsibility.md` | Single-file 10-state `LocalResponsibilityRecord` (`responsibilities/<acquisition_id>.json`), `LOCAL_ADMISSION` (Rank 40), launch/evidence retention & writer-quiescence cleanup proofs → [§18 Events, Local Responsibility, and Derived Data](#18-events-and-derived-data) |
| `qexp_group_service_quiescence.md` | 6-module `group_control` Tier 3D DAG, `ScopeFence`/AB-01 header guards (`10->40`), Breakpoint 1B vs `PREPARED` preservation, single ownership intent durability & obligation-driven quiescence → [§11.3.1 Format-7 Group Control and Quiescence](#1131-format-7-group-control-and-quiescence) |
| `qexp_authority_control_plane.md` | Bounded per-project control-plane rotation, nonblocking SIGTERM/SIGKILL monotonic grace deadlines, and snapshot write suppression → [§18 Events, Local Responsibility, and Derived Data](#18-events-and-derived-data) |
| `qexp_working_set.md` | Resident/dormant binding keying `(runtime_id, project_id, registration_generation)`, `hints/activity.json` cold-poll budget (4/cycle, 64 renewals/heartbeat), `PrimaryEmptinessProof` borrow guard, and stopped-agent non-wakeup → [Binding working set and residency](#binding-working-set-and-residency) |

## Registration cell and reservation contract

Shared machine registration lives in a causal-chain `VersionedCasCell` at
`machines/<machine-name>/registration/` (`project/registration.py`). Each record binds
`machine_name`, `runtime_id`, `registration_generation`, `canonical_shared_root`,
`status` (`eligible`, `retired`, `superseded`), `registered_at`, `last_renewed_at`,
`lease_expires_at`, optional `retired_at` / `retirement_reason` / `superseded_by_generation`,
and `updated_at`. Validation enforces exact keys, bounded UTF-8 reason text, matching identity
and generation, and required retirement/supersession fields. Registration eligibility (`eligible`)
is distinct from Worker state `active`, Agent liveness, and lease expiry.

Enrollment validates the current registration under the `REGISTRATIONS(66) -> MACHINE(67)`
lock fence. A successor generation allocates a fresh registration generation.

Project-owned `project/registration-reservations/<machine>.json` (`RegistrationReservation`)
records `machine_name`, `reservation_id`, `reserved_for_runtime_id`, optional
`previous_generation`, `created_at`, and `expires_at` (`expires_at > created_at`). Ordinary
registration, adoption, and peer retirement honor active reservations inside the
`REGISTRATIONS(66) -> MACHINE(67)` fence. See
[qexp_upgrade_guide.md](qexp_upgrade_guide.md#format-7-clean-break-cutover-owner-approved-l3)
for retired pre-Format-7 registration conversion and rename-journal history.

## Format-7 clock-capability authority contract

Cross-host locking and claim fencing remain mandatory in both authority modes.
Time-based takeover additionally requires bounded clock evidence. See [ADR-QEXP-0001](../../adr/qexp/0001-shared-filesystem-coordination.md).

This section defines the current clock-qualified execution authority contract (`kernel/clock.py`,
`project/task_cell.py`, `project/lease.py`).
Each authority operation obtains a provider observation with a conservative UTC error interval,
monotonic observation age, drift bound, provider margin, and immutable ID. Chrony and Linux
`adjtimex(2)` are the supported providers; configured priority selects one only after all
qualifying provider intervals overlap. Missing, stale, over-limit, or conflicting evidence is
fail-closed for cross-machine time authority.

`TaskActiveClaim` (`TaskAggregate.active_claim`) explicitly records `authority_mode`; live
Attempt lifecycle state lives in the co-located `TaskCurrentAttempt` (`current_attempt`). `bounded_lease` persists holder clock evidence in the sidecar
`tasks/<task-id>/lease.<token>.json` and permits pre-launch reclaim only at
`expiry + holder_bound + reclaimer_bound`. `holder_bound` has null lease evidence, can only be
supervised or restarted by its holder machine with matching process identity, and never expires,
enters remote Recovery, or receives an automatic successor.

Pre-Format-7 roots are rejected fail-closed at the Project boundary (`project/format.py`). See
[qexp_upgrade_guide.md](qexp_upgrade_guide.md) for retired schema-5/6 cutover history.

## 1. Purpose and Authority

This document defines the runtime contract for `qexp` on Project format `7`,
covering Experiment Group, flat Task, Attempt, `rank-authority`, and CoW `indexes/{ready,dependency,observation}` truth.

It owns:

- shared and machine-local storage boundaries
- authoritative record shapes and fail-closed schema validation rules
- lock ordering and atomic transition requirements
- Submission Operation commit and idempotency mechanics
- Fork B+ placement, monotonic `queue_rank`, CoW `ReadyIndex` (`indexes/ready/`) First-Fit, claim, lease, fencing, and launch protocols
- local GPU and CPU reservation compensation
- crash recovery and `doctor` convergence
- schema validation and fail-closed admission behavior

User-facing concepts, command names, and product behavior belong in
[qexp_product_spec.md](qexp_product_spec.md). This runtime spec may reference canonical
commands to identify a transition, but it must not define a competing CLI surface.

Where documents overlap:

- the Product Spec is authoritative for user-visible behavior
- this Runtime Spec is authoritative for persistence, concurrency, and recovery mechanics

## 2. Status and Cutover

This is the installed Format-7 Project runtime contract. The Batch-era transition
was intentionally destructive:

- no Batch-era truth is read or migrated
- no Batch-era Task, retry-lineage, index, claim, or operation record is imported
- no mixed-schema runtime is supported; pre-Format-7 roots fail closed at `project/format.py`
- an unsupported `.qexp` schema fails before any ordinary reader or mutating command proceeds
- see [qexp_upgrade_guide.md](qexp_upgrade_guide.md) for retired pre-Format-7 migration and
  cutover history (no in-place migration engine ships in Format-7; `admin upgrade` returns the
  static `NoActiveUpgrade` shell, and `admin migrate` is retired)

Loss of Batch-era scheduling metadata is a known and accepted product risk.

## Compatibility-sensitive runtime invariants

This section protects only runtime semantics whose regression would break a protected workflow or
misassign process or GPU ownership. It does not promote general implementation details into public
API.

1. **Clean-break schema boundary**: unsupported pre-Format-7 Project roots fail closed before
   mutation (`project/format.py`). `init`, registration, and agent startup never implicitly
   reclassify or overwrite foreign or unrecognized project/machine metadata.
2. **Agent ownership**: one shared `MachineRuntime` root has one global agent and one unified GPU
   and CPU admission/responsibility boundary. Projects join it only through controlled bindings.
   A logical `--machine` name is not physical-host identity; projects share this arbitration
   boundary only when they use the same `MachineRuntime`.
3. **Running task ownership**: initialization, registration, and global-agent lifecycle
   operations must not take over, terminate, or reinterpret running work outside the target
   binding. The global agent continues its established supervision only for registered projects.
4. **GPU/CPU reservation ownership**: local responsibilities retain stable project ID,
   acquisition ID, and `MachineRuntime` ownership. Another project must not release, overwrite,
   or treat an active or ambiguous responsibility as available capacity.
5. **Cross-runtime replacement safety**: if explicit registration adoption replaces a registration
   owned by another machine runtime, its shared write eligibility must first expire; local PID and
   runtime-path observations cannot shorten that interval.
6. **Mount diagnostics**: machine count and diagnostic results cannot enable a mandatory
   qualification check on normal write paths. An actual lock failure still blocks the write.
   See [ADR-QEXP-0014](../../adr/qexp/0014-direct-registration-and-project-paths.md#direct-registration).
7. **Project paths**: resolve CLI directory aliases before binding lookup, outside machine locks.
   Persist only the physical root and reject linked control directories and archive components.
   See [ADR-QEXP-0014](../../adr/qexp/0014-direct-registration-and-project-paths.md#project-directory-aliases).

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

The process that commits the eventual terminal transition (`entered_terminal=True`) dispatches
using its own MachineRuntime notification policy; a controller that only records cancellation intent
on a remote pre-launch `claimed` Attempt (`entered_terminal=False`) does not trigger terminal
delivery at that point. Events retain both execution and dispatching machine names. The canonical global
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

### 3.3 Runtime Root Selection

Format-7 uses a single `MachineRuntime` root (`machine/paths.py`) for agent lifecycle, locks,
responsibilities, evidence, telemetry, and CLI context. `--runtime-root` aliases the
`MachineRuntime` root (`app/cli/parser.py`). Operational commands resolve the canonical shared
Project root and stable `project_id`, then match one local registry binding (`app/commands/context.py`)
before constructing an authoritative execution context; read-only commands may observe shared
truth without a local binding.

### 3.4 MachineRuntime Root and Project Registry

#### Binding working set and residency

The machine agent (`agent/working_set.py`) maintains a process-local working set keyed by
`(runtime_id, project_id, registration_generation)`, so a Project may be resident on one host and
dormant on another without disabling, unregistering, or revoking its binding:

- **Resident vs. dormant:** Active execution, local reservations, launch handoffs, progress
  mailboxes, unresolved recovery, or unreadable state keep a binding resident. Dormancy releases
  hot in-memory service sessions only after all local service lanes prove quiescence against the
  same durable Project state; a checkpoint or `hints/activity.json` change during handoff rejects
  dormancy.
- **Bounded cold budgets:** Steady-state loops reuse an immutable registry tuple while the
  `projects-registry.json` witness and revision are unchanged and enumerate resident bindings only.
  The scheduler selects at most **4 dormant enabled bindings per scheduler cycle** (5 s daemon /
  60 s on-demand rescan interval) and renews at most **64 dormant registrations per selection
  window**. Both limits are selection caps rather than guaranteed revisit bounds: roster traversal
  can be O(N), and exclusions, rescan intervals, and contention preclude an unconditional revisit
  latency guarantee.
- **Borrow safety (`PrimaryEmptinessProof`):** Dormancy alone never proves absence of primary
  demand. A dormant enabled binding authorizes borrow admission only with a verified
  `PrimaryEmptinessProof` confirming unchanged durable watermarks; missing or unreadable state
  denies new borrow claims while existing Attempts continue under their normal fences.
- **Stopped-agent non-wakeup:** A stopped `on_demand` agent has no remote wake promise; the next
  explicit start reports process readiness once `ACTIVE` with a live owner and runs initial
  reconciliation and eligibility convergence on the reactor loop before returning to dormancy.
- **Binding removal:** Removal checks local blockers and removes the binding from
  `projects-registry.json` (`machine/registry.py`). See [Working-set acceptance](qexp_acceptance.md#working-set-scale).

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

For CLI submission and preview, match the binding by Project ID, canonical root and configured
machine name independently of `ProjectBinding.enabled`. Preserve runtime identity, generation,
recovery and placement checks. While the existing rebind enable guard is pending, reject
preview and submission even for exclusively remote targets. Enforce the enabled-binding
requirement for missing shared self-registration at preview and commit.
Keep the sole-enabled-Project discovery fallback unchanged.

After commit, a disabled binding follows the existing `--no-activate` path. Skipping the wake
leaves any running agent and its drain obligations untouched. Claim admission checks current
enablement independently of the submitter's snapshot. A concurrent disable cannot grant a claim
through a stale activation request.

Project directory aliases are an L0 CLI input convenience. Resolve existing directory links
before deriving the Project ID or looking up a binding. A missing suffix is allowed for
initialization and saved context, but every link must resolve to an existing directory.
The physical absolute path ending in `.qexp` is the only shared root accepted by storage
and recorded in Project identity, registry, inventory and saved CLI context. Reject a linked
`.qexp` directory and retain strict validation of persisted roots, including pool replay.
Only the CLI Project path resolver and filesystem mount classifier may perform physical
path resolution (`Path.resolve` or `realpath`). Both reject calls under machine locks before
filesystem access. Validate raw shared roots before lexical normalization. Open archive
directories by file descriptor with symlink following disabled at every component.

The local CLI context is only a canonical `shared_root` locator. Unknown legacy machine/runtime
fields do not participate in resolution.

`MachineRuntime` owns a versioned Project inventory (`projects-inventory.json`) distinct from its
effective binding registry (`projects-registry.json`), one random current runtime generation,
revisioned global agent configuration, scheduler/inventory/registry/lifecycle/admission locks,
one unified `responsibilities/` ledger and `preemptible-lease.json`, global-agent lifecycle and
telemetry files, and project-ID-partitioned local `evidence/<project_id>/<attempt_id>/`. It does
not own or duplicate Task, Group, Attempt, claim, lease, log, or terminal truth.

A version-2 Project inventory entry contains `project_id`, canonical `shared_root`, and
operator enablement. A registry binding contains the same stable identity and path, its
`machine_name`, enablement, `binding_generation`, `runtime_id`, `runtime_root`, and optional
`recovery_operation_id`. Every binding's
`machine_name` equals the runtime's `agent.name`: enrollment uses that name, and a rename is
rejected under the registry guard while any binding uses another one. A binding that differs
is `name_mismatch`. The agent keeps supervising and renewing it, excludes it from
admission, and CLI Project writes fail before mutation. Inventory is reusable intent and never
proves current registration authority.
The effective runtime identity combines the runtime-local random identity with the current Linux
host identity. Copying only a machine-runtime directory to another host therefore cannot renew its
registration generation; uncertain continuity must use explicit adoption after eligibility expires.
Ordinary agent restarts on the same host retain the effective identity.
`project_id` is the stable value in the project's `project/identity.json`; paths are only location
and diagnostic data. Registry changes are serialized and revisioned. Duplicate stable IDs and
duplicate canonical roots are rejected. The project also owns a logical-machine registration
record under `machines/<name>/registration/` (`project/registration.py`), with a bounded
write-eligibility expiry. A repeated registration by the same runtime renews its generation and
retains the operator's enabled/disabled state. A different runtime cannot reclaim an owned name
without running `qexp project register PATH --adopt-existing` under that same `agent.name` after
the previous eligibility is invalid. The explicit command accepts one Project and preserves the
active-eligibility fence.
Superseded generations cannot dispatch or publish machine-authoritative state. A claim or
machine-state publication holds the registration fence from current-generation validation through
its authoritative commit, so a replacement generation cannot activate between validation and commit.
Runtime state is derived as `enabled`, `draining` (disabled with local blockers), or `disabled`
(disabled with no blockers). A binding may be removed only when disabled and all associated local
responsibilities, evidence, and pending convergence blockers are absent.
After shared terminal truth commits, the agent consumes the corresponding local evidence and
completed responsibility records.
`qexp agent init --machine NAME` publishes a new runtime generation only after a versioned replacement
transaction has recorded the reset policy, staged configuration/inventory, old/new IDs, archive,
and obligation summary. Existing-generation evidence is moved into an immutable archive and never
supervised by the new generation. The current-generation pointer is the atomic publication boundary;
an interrupted transition resumes the recorded target and rejects a different target or policy.
Replacement and transaction recovery hold the runtime scheduler lock under lifecycle
exclusion through publication. An activating Agent rechecks its original runtime identity
and absence of pending replacement under scheduler authority before opening an executor epoch.
The scheduler lock alone cannot identify a signal target. If stop cannot verify the owner
or establish its absence, it preserves the PID evidence and returns `outcome="failed"`
(`reason="process_probe_unknown"`). A restart must resolve that uncertainty before launching a successor.

`qexp project register` resolves confirmed inventory intent and may create or renew only the
current runtime's shared registration. It never uses the recovery-adoption path for image-clone
expansion. Previous bindings from a valid current-schema (v2) registry become inventory entries;
re-enrollment uses `agent.name`, and incompatible layouts require the L3 archive-and-reinitialize
cutover. `project enable` revalidates current registration authority before enabling admission.

### 3.5 Registry-authoritative enablement convergence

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
enrollment intent remain blocked. Telemetry convergence reports incomplete
inventory synchronization rather than claiming stale inventory is converged,
separately from `ACTIVE` live-owner process readiness.

Registry publication classifies failures by the atomic primitive's observed
`publication_stage` (`pre_replace` vs. `post_replace_uncertain`) in `machine/registry.py` and
returns one of four outcomes in `app/commands/setup_lifecycle.py` (`committed`,
`partially_committed`, `not_committed`, or `outcome_unknown` with reason
`registry_outcome_unknown`). Positive `pre_replace` failure (or `expected_revision_mismatch`
or `BusyLockYield`) plus an uncached validation confirming the exact old
`revision`, `project_id`, and `enabled` state (without comparing generations) is `not_committed`.
Identity or name mismatches (`project_not_found`, `name_mismatch`) and `recovery_active` (with
`admin rebind` remediation) raise `OperationalError`.
A normally returned durable replace is direct commit proof. Failure during or after replacement
(`post_replace_uncertain`), directory-fsync failure, unreadable state, or unexpected revision is
`outcome_unknown` (`registry_outcome_unknown`). An uncached reread may report a visible revision but
cannot convert a failed parent-directory fsync into durability proof.

## 4. Runtime Invariants

The implementation must preserve these invariants:

1. One project uses one schema version (Format `7`) and one shared control plane.
2. Batch does not exist in runtime truth.
3. Group, Task, Attempt, Machine, and Submission Operation have distinct records.
4. Task truth is authoritative for Fork B+ `placement`, `scheduling` (`queue_rank`, `paused`, `gather`), current claim, fencing epoch, and current Attempt reference.
5. At most one claim is authoritative for a Task at a time.
6. At most one Attempt may be active for a Task at a time.
7. No process launches before the fenced `claimed -> starting` authorization commits.
8. A stale fencing token cannot update Task or Attempt truth.
9. A queued Task is claimable only when its Submission Operation is committed and `not task.scheduling.paused`.
10. Agents never broaden a Task's `placement.machines` or unpause a paused Task on their own.
11. A running Attempt is never migrated by clearing its claim, and single-Task `pause` applies strictly to unclaimed `queued` Tasks.
12. Group pause, single-Task pause, and cancellation linearize against claim and launch authorization.
13. GPU and CPU reservation failures converge without permanently leaking qexp capacity.
14. Lease expiry after launch authorization never creates an automatic replacement.
15. `indexes/ready/`, `indexes/dependency/`, `indexes/observation/`, and summaries are rebuildable from durable truth; `scheduling/rank-authority/` self-heals monotonically from Task truth under exclusive `SCHEMA(10, EX)`.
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

Process readiness is established once the Agent process records `ACTIVE` with a live owner
identity (`machine.LifecycleOwner`). Startup telemetry convergence—including an integer inventory
revision matching the capture (or, for an initial empty machine only, an omitted revision when both
inventory and registry exist, are empty at revision zero in both observations, and the publication
lists no reconciled Projects)—and Project scheduling eligibility remain separate from process
readiness. Explicit inactive state, malformed revisions, and missing records fail closed for
telemetry attribution. All policy and recovery gates still apply.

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

Format-7 enforces two strictly disjoint lock domains (**15 shared Project ranks** and **11
machine-local ranks** including `INVENTORY(25)` owned by `machine/registry.py`). Acquire
locks strictly in ascending rank order within one domain; never acquire a shared lock while holding
a machine-local lock across unbounded I/O:

**Shared Project lock ranks (`15`):**

```text
10  SCHEMA              (locks/schema.lock) — SH for ordinary writers; EX for schema/rank-authority repair
20  IDEMPOTENCY         (locks/idempotency/<key_digest>.lock)
30  DEPENDENCY_GRAPH    (locks/dependency-graph.lock)
40  GROUP               (locks/groups/<group_name>.lock, lexicographical order)
50  TASK                (locks/tasks/<task_id>.lock, lexicographical order)
60  GATHER              (locks/gathers/<machine>.lock, lexicographical order)
65  RANK_AUTHORITY      (locks/rank-authority.lock)
66  REGISTRATIONS       (locks/registrations.lock)
67  MACHINE             (locks/machines/<machine>.lock)
69  PROJECT_CONFIG      (locks/project-config.lock)
70  OBLIGATIONS         (locks/obligations.lock)
75  PROGRESS_PROJECTION (locks/progress/<task_id>.lock)
80  SCOPE_ROOT          (locks/scopes/{dependency/graph,ready/catalog}.lock)
81  SCOPE_SHARD         (locks/scopes/{dependency/<00..0f>,observation/<00..0f>,ready/{gather.<machine>,<owner_key>}}.lock)
90  PROJECTION_LEAF     (locks/projections/{dependency/<00..0f>,observation/<00..0f>,ready/<owner_key>}.lock)
```

**Machine-local lock ranks (`11`; Local Rank `90 LOCAL_CACHE` deleted with `LocalObservationCache`):**

```text
10  SCHEDULER_AUTHORITY           (locks/scheduler.lock)
15  AGENT_LIFECYCLE               (locks/agent_lifecycle.lock)
20  CONFIG                        (locks/config.lock)
25  INVENTORY                     (projects-inventory.lock — LocalRegistryLockRank.INVENTORY)
30  REGISTRY                      (locks/registry.lock — LocalRegistryLockRank.REGISTRY)
40  LOCAL_ADMISSION               (locks/local_admission.lock — GPU/CPU capacity, responsibilities, preemptible-lease.json)
50  LAUNCH_GATE                   (locks/launch-<project_id>-<attempt_id>.lock)
60  ATTEMPT_CONTROL               (locks/attempt-control-<project_id>-<attempt_id>.lock)
70  NOTIFICATION_POLICY           (notifications/policy.lock)
80  MAINTENANCE_LOCAL_ELIGIBILITY (locks/maintenance-local-eligibility.lock)
81  MAINTENANCE_SCOPE_COMPACTION  (locks/maintenance-scope-compaction.lock)
```

Rules:

- ordinary shared writers acquire `SCHEMA(10, SH)` before any domain lock; schema initialization
  and rank-authority repair acquire `SCHEMA(10, EX)`
- multi-Group, multi-Task, and multi-Gather operations acquire sibling keys in strict lexicographical
  order; no path acquires `DEPENDENCY_GRAPH(30)` or `GROUP(40)` while holding `TASK(50)`
- `ProjectTx` acquires `PROJECT_CONFIG(69)` only when requested by the caller. Mount diagnostics
  never add a lock to a transaction. Direct acquisitions (`OBLIGATIONS(70)`, AB-01 `10->40`,
  budgeted `10->50`) do not acquire Rank `69`.
- `SCOPE_ROOT(80)`, `SCOPE_SHARD(81)`, and `PROJECTION_LEAF(90)` are leaf projection locks;
  writers mark `ScopeFence` pending under `80`/`81` *before* committing authoritative CAS truth and
  dispatch `ProjectionSink` only after releasing locks
- `PROGRESS_PROJECTION(75)` serializes advisory progress writes and Task cleanup directory removal.
  Advisory publication (`publish_v3_snapshot`) acquires
  `SCHEMA(10, SH) -> MACHINE(67, SH) -> PROGRESS_PROJECTION(75, EX)` without nesting Task or lease
  locks and revalidates Task eligibility lock-free before writing. Progress-directory cleanup
  (`project/cleanup.py`) acquires
  `SCHEMA(10, SH) -> TASK(50, EX) -> PROGRESS_PROJECTION(75, EX)` to serialize directory removal
  against concurrent Task transitions and advisory writes.
- `authorize_launch` acquires
  `SCHEMA(10, SH) -> GROUP(40, EX, opt) -> TASK(50, EX) -> MACHINE(67, SH) -> PROJECT_CONFIG(69, SH)`
  to verify live registration eligibility and commit `claimed -> starting` atomically
- `LOCAL_ADMISSION(40)` serializes local GPU/CPU capacity, `LocalResponsibilityRecord` transitions,
  and Option C `preemptible-lease.json` transitions without ever waiting on shared storage
- `MAINTENANCE_LOCAL_ELIGIBILITY(80)` (`LocalMaintenanceEligibilityLockRank`, owned by
  `projections/runner/local_eligibility.py` `LocalEligibilityStore`) serializes machine-local
  maintenance deferral state (`PEER_LOCAL` / `LOCAL_BLOCKER`)
- `MAINTENANCE_SCOPE_COMPACTION(81)` (`LocalScopeCompactionLockRank`, owned by
  `projections/runner/scope_compaction.py`) serializes machine-local scope-compaction cursor
  reads/commits nonblockingly with an empty lock stack; it never nests with shared project locks
  or Rank `80`

## 6. Shared Directory Layout

The canonical Format-7 shared layout (`project/layout.py`) is:

```text
<shared-root>/
  schema/
    version.json                      # flat {"name":"qexp-runtime","format":7,"minimum_reader_format":7,"created_at":...}
  project/
    identity.json
    lease-policy.json
    launch-handoff-policy.json
    progress-policy.json
    mount-qualification.json          # Class A 2-endpoint qualification report (optional diagnostic)
    registration-reservations/<machine>.json
  groups/<group-name>/                # VersionedCasCell + intervals/
  tasks/<task-id>/                    # VersionedCasCell + lease.<token>.json + decisions/ + detached/ + releases/
  attempts/<task-id>/                 # immutable transaction-hashed Attempt archives
  claims/archive/<task-id>/           # immutable archived claims
  tombstones/<task-id>.json           # permanent cleaned-Task ID reservation
  blobs/<digest>.json                 # content-addressed immutable blobs
  idempotency/submissions/<digest>.json
  operations/submissions/<op-id>/{manifest/,pages/}
  obligations/{outbox/,items/<op-id>/,retired/,intents/}
  scheduling/
    rank-authority/
    dependency-graph/{tx/,pages/}
    gathers/<machine-name>/
    scopes/<scope-name>/
  indexes/
    ready/
    dependency/{scopes/,shards/<00..0f>/}
    observation/{scopes/,shards/<00..0f>/}   # 6-view CoW Format-7 Observation (zero SQLite)
  machines/<machine-name>/{machine.json,registration/,state/summary.json}  # summary.json is the published section; agent/gpu sections are reserved
  clock-observations/<machine-name>/
  hints/activity.json                 # advisory wake hint
  events/
  logs/<task-id>/<attempt-id>.log
  progress-v3/<task-id>/<attempt-id>.json
  notifications/
  locks/
    schema.lock, dependency-graph.lock, rank-authority.lock, registrations.lock,
    project-config.lock, obligations.lock,
    idempotency/, groups/, tasks/, gathers/, machines/, progress/,
    scopes/{ready,observation,dependency}/
```

Local `MachineRuntime` (`machine/paths.py`, default `~/.qqtools/qexp-machine`, `schema_version: 2`):

```text
<MachineRuntime>/
  identity.json, current-generation.json, replacement-transaction.json
  config.json, gpu-policy.json, cpu-policy.json, projects-inventory.json, projects-inventory.lock, projects-registry.json
  preemptible-lease.json              # Option C single-file Idle Job lease
  responsibilities/<acquisition_id>.json  # 10-state single-file LocalResponsibilityRecord
  evidence/<project_id>/<attempt_id>/     # launch/process/exit evidence + progress.json (QEXP_PROGRESS_PATH)
  idle-job/{config.json,status.json,instances/<id>/}
  isolation/epoch.json                # QXP2 worker executor epoch
  project-recovery/{ops/,receipts/}
  agent/lifecycle.json
  diagnostics/{instance.json,telemetry.json}
  notifications/{policy-global.json,policy-project-<id>.json,credentials/}
  cli/saved-context.json
  locks/                              # local lock ranks (10..81, plus projects-inventory.lock at rank 25)
  archives/
```

Layout rules:

- all shared paths are accessed via pinned `O_NOFOLLOW` directory file descriptors (`storage/store.py`)
- object truth is organized by object type, not by experiment directory; mutable cells use
  causal-chain `VersionedCasCell` (`storage/cas_cell.py`)
- `indexes/ready/`, `indexes/dependency/`, and `indexes/observation/` are pure shared-FS CoW
  projections rebuildable from authoritative truth (zero SQLite caches, zero `ready_v3/` or
  `groups-v2/` legacy namespaces)
- captured Attempt stdout/stderr logs live under `logs/<task-id>/<attempt-id>.log`; process
  evidence, PIDs, reservations, responsibilities, progress mailboxes (`progress.json`), and local
  locks stay strictly under `<MachineRuntime>`

## 7. Common Cell & Record Envelope

Mutable shared truth objects use causal-chain `VersionedCasCell` (`storage/cas_cell.py`):

- each cell stores an integer `rev` (starting at 1), `prev_rev`, `cell_incarnation`, `tx_id`,
  nonce, content digest, and exact-key typed `payload`
- updates commit via atomic generation replacement with `fsync` of both file and parent directory
- indeterminate cell states fail closed until reconciled against the recorded transaction decision

Immutable artifacts (`blobs/<digest>.json`, Attempt archives under `attempts/<task-id>/`,
archived claims under `claims/archive/<task-id>/`, immutable plan/interval pages, tombstones)
are content-addressed or transaction-qualified plain JSON files validated strictly against their
domain schema. Advisory snapshots (`machines/<name>/state/summary.json`, `hints/activity.json`,
`progress-v3/`) use atomic replacement with explicit size and key caps.

Format-7 authority boundaries:

| Object | Authoritative storage |
| --- | --- |
| Task & live Attempt | `TaskAggregate` CAS cell (`tasks/<task-id>/`) |
| Live claim | `TaskAggregate.active_claim` |
| Pre-launch lease evidence | `tasks/<task-id>/lease.<token>.json` sidecar |
| Historical Attempt | Immutable transaction-hashed archive (`attempts/<task-id>/`) |
| Group | Group CAS cell + immutable interval pages (`groups/<group-name>/`) |
| Submission | Submission manifest CAS cell + immutable plan pages (`operations/submissions/<op-id>/`) |
| Control work | Durable obligation (`obligations/`) + Group barrier or Task intent |
| Logical Task deletion | Permanent Task tombstone (`tombstones/<task-id>.json`) |
| Ready, Dependency, Observation | Derived CoW indexes (`indexes/{ready,dependency,observation}/`) with coverage proofs |

## 8. Authoritative Object Contracts

### 8.1 Schema and Project Identity

Flat `schema/version.json` (`project/format.py`) contains:

```json
{
  "name": "qexp-runtime",
  "format": 7,
  "minimum_reader_format": 7,
  "created_at": "2026-12-23T00:00:00Z"
}
```

Any missing, malformed, legacy Format 5/6, or nested-Format-7 schema fails closed before mutation
(`FailClosedError` with `missing_project_schema`, `unsupported_project_format`, or
`corrupt_project_format`).

`project/identity.json` contains a stable `project_id` and `canonical_shared_root` identity.
Every local evidence namespace is keyed by `project_id` so two Projects using the same machine name
cannot collide on local responsibilities, reservations, or evidence.

The optional probe identifies endpoints by Linux boot UUID, independent of the image machine ID.
Both sides must use the same probe protocol. Boot UUIDs identify kernel boots, not physical hardware.
Registration, submission, and execution ignore the report. A positive Class A report in
`project/mount-qualification.json` requires `qualification_mode: "two_endpoint"`, two distinct endpoints, and
all 5 `REQUIRED_CLASS_A_CHECKS` passing: `atomic_link_excl`, `fsync_durability_path`,
`flock_cross_endpoint_mutex`, `flock_handoff_visibility`, `class_a_exclusive_isolation`.

### 8.2 Group Truth

Group truth lives in a `VersionedCasCell` plus immutable membership-interval pages (`project/group_cell.py`):

```text
groups/<group-name>/
  ...              # VersionedCasCell (GroupAggregate)
  intervals/       # immutable seq-range membership interval pages
```

Required logical shape (`project/group_cell.py`, `kernel/models.py`):

```yaml
group:
  name: str
  dispatch_state: active | paused
  dispatch_epoch: int
  worker_set_epoch: int
  group_epoch_digest: str
  priority: low | normal | high   # sparse: omitted on disk iff "normal"
  next_seq: int
  pending_submission: null | object
  member_intervals_hot: list[object]
  intervals_root: null | object
  observation_policy:
    live_progress_mode: off | on   # legacy persisted: auto | disabled (evaluate false)
    source: default | configured
  worker_set:
    <machine-name>:
      state: active | draining | removing
      scheduling_role: primary | borrow
      gpu_limit_gpus: int | null
      state_epoch: int
      removal_obligation_id: str | null
  cancellation_barriers:
    - obligation_id: str
      high_watermark: int
      terminate_running: bool
      state: str
  completed_high_watermark: int
```

Group rules:

- Group membership is recorded in immutable sequence-interval pages referenced by `member_intervals_hot`
  and `intervals_root` under `groups/<group-name>/intervals/`; each grouped Task receives one
  immutable `group_seq` allocated during submission commit under `GROUP(40)`. Intervals enforce
  `seq_start >= 1`, `seq_end >= seq_start`, canonical `(seq_start, seq_end, op_id)` ordering, and
  monotonic `next_seq = max(current.next_seq, interval.seq_end + 1)` under the same Group authority
  lock (`project/group_cell.py`)
- `pending_submission` (`PendingSubmissionRef`) reserves `op_id`, `seq_start`, `seq_end`,
  `plan_root_digest`, `worker_delta`, `created_group`, and `resolved_group_live_progress` while its
  cross-cell commit completes; `project/_group_control_tx.py` preserves `PREPARED` state under
  specified conditions until continuation or abort completes
- cancellation appends a `CancellationBarrier` (`obligation_id`, `high_watermark`,
  `terminate_running`, `state`); Tasks committed later have a higher sequence and are outside that
  cancellation snapshot
- pause increments `dispatch_epoch`
- every Worker Set role, quota, or lifecycle-state change increments `worker_set_epoch` and
  records the resulting value as that worker's `state_epoch`
- Worker Set state is authoritative eligibility input, not a display-only summary
- removed machines remain auditable through domain events and interval history

A Worker member contains `scheduling_role: primary | borrow`, `gpu_limit_gpus: positive-int | null`,
`state_epoch`, and optional `removal_obligation_id`. Its persisted `state` is
`active | draining | removing`: claimable Workers use `active`, while `scheduling_role` controls
primary/borrow admission; `draining` and `removing` are not claimable.

### 8.3 Task Truth

Task truth lives in a bounded `VersionedCasCell` aggregate (`project/task_cell.py`):

```text
tasks/<task-id>/
  ...                  # VersionedCasCell (TaskAggregate)
  lease.<token>.json   # pre-launch bounded-lease clock evidence sidecar
  decisions/           # per-tx decision records (<tx_id>.json)
  detached/            # detached live Attempt records (after supersession)
  releases/            # pending unconsumed release obligations
```

Canonical Format-7 logical shape (`project/task_cell.py`):

```yaml
task:
  task_id: str
  group_name: str | null
  group_seq: int | null
  submission_op_id: str | null
  name: str
  depends_on_task_ids: list[str]
  spec_ref: object                    # inline spec payload or content-addressed blob ref
  placement:
    mode: group | machines
    machines: list[str]               # empty [] iff mode == "group"; sorted unique names iff "machines"
  scheduling:                         # always required on Format-7 Tasks
    queue_rank: int
    paused: bool
    paused_at: str | null
    ready_generation: int             # positive, monotonic (starts at 1)
    expedited: bool                   # sparse: omitted on disk iff False
    gather: {gather_id: str, target_machine: str, generation: int} | null
  phase: queued | running | succeeded | failed | cancelled | blocked
  phase_changed_at: str
  control:                            # TaskControlState
    cancellation_requested_at: str | null
    cancellation_op_id: str | null
    terminate_running: bool
    cleanup_op_id: str | null
    cleanup_pending: bool
  next_attempt_number: int
  fencing_epoch: int
  active_claim: null | TaskActiveClaim
  current_attempt: null | TaskCurrentAttempt
  detached_live_attempts: DetachedAttemptsState  # {hot: list[object], detached_attempts_root: PageChainRoot | null}
  last_archive_ref: null | object     # reference to latest immutable attempts/<task-id>/ archive
```

`TaskActiveClaim` (16 fields, co-located claim authority) contains:

```yaml
attempt_id: str
attempt_number: int
fencing_token: int
machine_name: str
runtime_id: str
registration_generation: str          # Incarnation string
acquisition_id: str
assigned_gpus: list[int]
assigned_cpus: int
authority_mode: bounded_lease | holder_bound
clock_evidence: object | null
initial_lease_expires_at: str | null
group_dispatch_epoch: int | null
group_worker_set_epoch: int | null
admitted_as_borrow: bool
termination_decision: object | null
```

`TaskCurrentAttempt` (co-located live Attempt state) contains:

```yaml
attempt_id: str
attempt_number: int
phase: claimed | starting | running
launch_id: str | null
launch_authorized_at: str | null
launch_handoff_timeout_seconds: float | null
launch_consumed: bool
launch_claimant: object | null
process_identity: object | null
timestamps: dict[str, str]
```

Task codec, placement, and invariant rules:

- Task has no `batch_id`; Task identity (`task_id`) and command specification (`spec_ref`) survive retries and in-place queue controls
- `TaskAggregate` requires valid Format-7 `placement` (`PlacementMode.GROUP` or `PlacementMode.MACHINES`) and `scheduling` with positive monotonic `ready_generation >= 1`; unsupported pre-Format-7 roots fail closed at `project/format.py`
- Task `spec` uses explicit `gpu` or `cpu` lanes; `TaskSpec` defaults to GPU and serializes that explicit lane
- **Canonical placement domain queries (conceptual mapping to `kernel/policies.py`):**
  - *Base placement* (`task.placement`): durable placement intent (`mode`, sorted tuple `machines`), ignoring temporary `Gather` overlays.
  - *Dispatch-time eligibility* (`task_machine_matches()` and `dispatch_blocker() -> ReasonRef | None`): checks `not task.scheduling.paused`, `phase == "queued"`, no cancellation request, `active_claim is None`, Group `dispatch_state == "active"` and active Worker `gpu_limit_gpus` fit when grouped, placement match, and absence of an active `Gather` overlay targeting another machine.
  - `post_transition_eligibility(task, group_after_change, exclude_machine=...) -> bool`: structural worker-removal stranding check verifying at least one remaining `active` Worker allowed by durable placement can fit `requested_gpus`, deliberately ignoring temporary `Gather` overlays.
- `fencing_epoch` increases whenever new ownership authority is issued, and `active_claim.fencing_token` equals `fencing_epoch`
- absence of `active_claim` means no machine owns current execution authority
- `depends_on_task_ids` is a sorted, unique list of exact same-Project Task IDs; Group identity is loaded from current Task truth and is not copied into an edge

### 8.3.1 Project-wide Task dependency protocol

Format-7 scopes the dependency graph across the complete Project (`project/dependency_graph.py`).
A grouped or ungrouped downstream Task may reference a grouped or ungrouped prerequisite in the
same Project. An ID absent from the selected Project is missing; dependency validation never
searches another Project. Both committed Tasks and candidates in the same atomic Submission may
be referenced; the Submission publishes the whole graph or none of it.

Dependency graph mutations acquire `SCHEMA(10, SH)` (plus `IDEMPOTENCY(20)` for Submission),
`DEPENDENCY_GRAPH(30)`, affected `GROUP(40)` locks, and `TASK(50)` locks in strict ascending
order, then reread all truth. Validation rejects missing or uncommitted prerequisites, self edges,
cleanup in progress, and cycles. Because all edge writers share `DEPENDENCY_GRAPH(30)`, concurrent
edits that would jointly form a cycle serialize and at most one commits.

Claim (`project/execution_claim.py`) does not acquire `DEPENDENCY_GRAPH(30)`. It plans locks for
the candidate Task (and its Group and relevant Gather target when active) and validates durable
prerequisite states before committing the claim. Locks are released before process launch or any
unbounded I/O. The derived gate has this precedence:

1. missing, malformed, cleaning, or inconsistent prerequisite truth is `invalid`;
2. otherwise, a failed or cancelled prerequisite is `blocked`;
3. otherwise, any prerequisite not yet succeeded is `waiting`;
4. only all succeeded prerequisites, including the empty set, produce `ready`.

Only `ready` authorizes claim. A queued downstream retains its ready marker while waiting; bounded
cyclic candidate traversal advances past it and later rechecks the gate even when the downstream
revision did not change.

Task truth and `scheduling/dependency-graph/{tx/,pages/}` own authoritative edge state.
`indexes/dependency/{scopes/,shards/<00..0f>/}` (`projections/dependencies/index.py`) is a pure
shared-FS CoW reverse projection used for wake-up and cleanup-conflict coverage:

- edge mutations mark the affected `ScopeFence` pending under `SCOPE_ROOT(80)`/`SCOPE_SHARD(81)`
  before committing authoritative truth, and dispatch `ProjectionSink` updates strictly after
  releasing locks
- missing, stale, or degraded reverse coverage fails closed for cleanup start and final deletion
  until repaired by `ObligationRunner` / `FullAuditCoordinator`, without affecting claim or
  scheduling safety
- cleanup requires verified active coverage confirming no direct downstream dependents before
  deleting a Task. Under the dependency graph and Task locks, read the durable tombstone
  first. Only absence permits authorization and creation, with the graph lock held through
  commit. A matching tombstone authorizes reclamation without another coverage proof.
  Conflicting or unreadable tombstones block reclamation. Retire only after shared removal
  and convergence of this cleanup's pending projections.

### 8.3.2 Gather Overlay, Slot Lifecycle, Claim Evidence, and Fenced Recovery

- **Authoritative vs derived state:** `task.scheduling.gather` (`{gather_id, target_machine, generation}` or `null`) is the sole authoritative Gather binding. `scheduling/gathers/<machine-name>/` (`project/gather.py`) is a `VersionedCasCell` with fenced transitions across `IDLE`, `ARMING`, and `ACTIVE` states under `GATHER(60)`.
- **Lookup-ahead arming & authority-first release:** Arming transitions the Gather cell to `ARMING`, commits `task.scheduling.gather` on the Task cell (with `ScopeFence` marking before truth write and CoW Ready publication afterward), and flips the Gather cell to `ACTIVE`. Release always clears `task.scheduling.gather` first (combined into a single transition when paired with claim, cancel, pause, or placement update), then transitions the Gather cell back to `IDLE` only when `(gather_id, generation, task_id)` matches exactly (ABA-safe).
- **Claim evidence & competing-claim serialization:** `CommitClaimRequestPayload` (`isolation/contracts.py`) carries optional `gather_target_group_gpu_usage` and `gather_target_group_name` (no Gather reference object). `project/execution_claim.py` revalidates active Gather state under authoritative locks (`GROUP(40) -> TASK(50) -> GATHER(60)`) and rejects competing claims with `held_by_gather` (or `gather_unresolved` when evidence is unreadable/incomplete). Non-target Machines reject with `ProjectReasonCode.CAS_CONFLICT`.
- **Read-only observation vs fenced maintenance:** Read-only paths never create, release, repair, or reconcile Gather state. Bounded fenced maintenance reconciles abandoned `ARMING` records, stale cells, and permanent structural infeasibility — clearing Task authority first. Target registration checks verify existence, `eligible` status, and generation matching (when
`slot.registration_generation` is recorded, `_is_target_still_eligible()` in `project/gather.py`) alongside Task
eligibility and structural feasibility; Gather does not automatically release solely on offline
status or lease expiry.

### 8.4 Attempt Truth

In Format-7, the **live Attempt** is co-located inside `TaskAggregate.current_attempt`
(`TaskCurrentAttempt`, alongside `TaskAggregate.active_claim` — no separate mutable numbered
Attempt file is written during claim, authorization, or renewal). Historical and completed
Attempts are written as **immutable transaction-hashed archives** under:

```text
attempts/<task-id>/
```

with the latest reference recorded on `TaskAggregate.last_archive_ref` (`project/task_cell.py`).

Live Attempt phases (`project/task_cell.py:55`): `claimed | starting | running`.
Terminal Attempt phases (`succeeded | failed | cancelled`) are written to immutable archives under
`attempts/<task-id>/`; there is no active `orphaned` phase in Format-7.

Attempt rules:

- `claimed` is pre-launch and revocable (`bounded_lease` with sidecar `tasks/<task-id>/lease.<token>.json` or `holder_bound`)
- `starting` means the shared launch gate (`AuthorizeLaunch`) committed; every launch-authorized
  `starting` or `running` Attempt is `holder_bound` with null lease evidence and never expires
- `running` means the owning Agent fenced and published immutable local process-creation evidence
- `launch_authorized_at` is written when the shared launch gate commits; `process_created_at` is
  written by the passive Runner in local `evidence/<project_id>/<attempt_id>/`; `running_at` is
  written when the owning Agent commits shared `running` truth
- a terminal Attempt never returns to an active phase
- detached execution after explicit supersession writes an interim nonfinal cancelled archive and
  settles final historical results via `project/execution_lifecycle.py`
- every older fencing token loses write authority immediately when `fencing_epoch` advances

### 8.4.1 Cancelled Attempt retry diagnostics

The ordinary retry transaction (`project/execution_lifecycle.py`) acquires authoritative locks and
reloads Task truth. Only `failed` Tasks with no active claim or live ownership are eligible for
ordinary retry. Non-failed Tasks (including `cancelled`) are rejected with `task_not_retryable`
without mutating Task revision, fencing, Attempt identity, frozen specification, or queue state.
Missing evidence never authorizes retry.

### 8.5 Submission Operation Truth

Task IDs use a 12-character lowercase Crockford base32 representation
(`0123456789abcdefghjkmnpqrstvwxyz`). Representation is separate from allocation: keyed
submissions derive IDs deterministically from the idempotency key and item index
(`sub-tid:<idempotency_key>:<idx>` in `project/submission.py`; named manifest Tasks derive IDs
from the effective idempotency key and manifest key in `app/commands/manifest.py`), unkeyed
preview requests derive IDs from the raw request digest, and unkeyed store-level requests fall back
to random entropy (`secrets.token_bytes(8)`), redrawing entropy on in-batch collision. Duplicate
explicit Task IDs raise `duplicate_task_id`, while keyed derivation collisions increment a counter
(no eight-retry ceiling), and tombstoned or existing authoritative IDs fail with conflicts. Manifest
keys and local dependency references participate in the raw request digest. Publication stages draft
Tasks in plan order, registers dependency edges afterward (`SubmissionService.continue_submission` in `project/submission.py`), and
returns committed IDs and Group membership sequences in input order. Replay uses the persisted plan.

Submission Operation truth uses a manifest `VersionedCasCell` plus immutable plan pages (`project/submission_pages.py`):

```text
operations/submissions/<operation-id>/
  manifest/        # SubmissionManifest CAS cell (PREPARED | COMMITTED | ABORTED)
  pages/           # immutable plan pages (Task IDs, specs, deps, allocated_rank_range, seq ranges)
```

It is an internal diagnostic object, not a daily CLI resource.

Required logical shape:

```yaml
# Per-Task explicit live_progress (bool | null) is persisted on immutable submission plan items;
# for inheriting grouped Tasks, continuation freezes the Group's authoritative policy under
# Shared rank GROUP (40) on Group.pending_submission and persists it as
# `resolved_group_live_progress` on the COMMITTED SubmissionManifest.
resolved_group_live_progress: bool | null # optional; persisted on COMMITTED grouped manifests
# Format-7 per-Task environment persistence lives on each Task's spec payload
# (`spec.env` inline or spilled blob via `spec.env_ref` / blob-backed `spec_ref`):
task_spec_env:
  inherit_mode: auto | local | none
  explicit_env: dict[str, str] # validated explicit overrides (malformed, reserved, and sensitive credential-like keys rejected with invalid_env_key / reserved_env_key / sensitive_env_key)
  env_digest: str # SHA-256 over canonical persisted env fields (verified fail-closed on read)
  submitting_runtime_id: str | null # optional 64-hex RuntimeId when submitter capture is present
  captured_present: dict[str, str] # optional allowlisted 15-key submit-time values (absent when inherit_mode == none)
  captured_unset: list[str] # optional sorted allowlisted keys unset at submit time
# At launch, entry/runner.py constructs the canonical v2 launch DTO (`schema_version: 2`,
# `submitting_runtime_id`, `captured_present`, `captured_unset`, `tasks`, `env_digest`)
# verified and resolved by execution/env.py `resolve_task_env()`.
submission_manifest:
  operation_id: str
  idempotency_key: str
  raw_request_digest: str
  semantic_digest: str
  state: PREPARED | COMMITTED | ABORTED
  prepared_rev: int
  target_group: str | null
  create_group: bool
  position_intent: back | front
  total_tasks: int
  page_count: int
  allocated_rank_range: {start: int, end: int} | null
  group_seq_range: {seq_start: int, seq_end: int} | null
  resolved_group_live_progress: bool | null
  committed_at: str | null
  aborted_reason: str | null
```

The idempotency mapping lives at:

```text
idempotency/submissions/<canonical_json_digest(idempotency_key)>.json
```

It maps one project-scoped key digest to one `operation_id` and is created exclusively under
`IDEMPOTENCY(20)`.

Submission rules:

- the canonical raw request covers normalized Fork B+ `placement: {"mode": "group" | "machines", "machines": [...]}` (or CLI placement intent), resolved `working_directory` (resolved before replay lookup so a changed effective working directory can cause `idempotency_key_conflict`), `position_intent: "front" | "back"`, manifest content, and submission-affecting CLI arguments
- per-Task environment settings (`spec.env` inline or spilled via `spec_ref.blob_ref`, storing `inherit_mode`, `explicit_env`, `env_digest`, and optional curated 15-key submit-time capture fields) are validated fail-closed on decode and at runner launch (malformed records or digest mismatches fail closed with exit `78` / `EX_CONFIG`, never `launch_unverifiable`)
- YAML formatting, key order, and manifest path are not semantic input
- explicit `--group` overrides manifest `group.name`; omission of both selects no Group
- `--expect-machine` and `QEXP_MACHINE` assert the verified local binding. Conflicting flag or
  environment values fail before mutation. Repeatable `--worker MACHINE` (or YAML `placement`) selects Task placement
- `"current"` inside `placement.machines` resolves to the verified submitting machine; non-current
  target machine(s) on ungrouped Tasks require valid current-generation shared Project machine records
  and never trigger remote activation or write target-machine local state
- manifest Worker Set changes come only from `group.workers`; root `workers` and
  `defaults.placement.workers` are invalid
- the first operation resolves `"current"`, generated Task IDs, Fork B+ placement, original
  submitting machine, planned Worker Set, Group revision/worker-set epoch, and explicit Worker Set
  additions exactly once
- either input mode may create a missing Group; without a Worker declaration the exact initial
  Worker Set is the verified submitting machine, while an explicit declaration is exact
- retries load the existing manifest before resolving machine-relative values
- CLI submission (`app/commands/submission.py`) enforces strict raw idempotency; store-level replay
  (`project/submission.py`) accepts replay when either `semantic_digest` or `raw_request_digest`
  matches and rejects when both differ (`idempotency_key_conflict`)
- retries never reinterpret `current`, regenerate Task IDs, reallocate `allocated_rank_range` once
  reserved, or recompute Worker Set changes

### 8.6 Group Control Truth

Format-7 Group cancellation and worker removal are governed by **Group cancellation barriers** on
`GroupAggregate` (`project/group_cell.py`) and **durable obligations** under
`obligations/items/<operation-id>/` (`project/obligations.py`, `project/_group_control_cancel.py`,
`project/_group_control_worker_removal.py`). There is no standalone `operations/group-control/`
record.

Rules:

- Group truth stores the cancellation barrier (`obligation_id`, `high_watermark`,
  `terminate_running`, `state`)
- the durable obligation tracks step cursor, acknowledgement progress, and resumable state
- Task truth stores authoritative per-Task cancellation intent and termination result
- default cancellation completes after every in-snapshot Task is classified as already
  terminal, cancelled, or allowed to continue running
- terminating cancellation completes only after every targeted active Attempt has a
  terminal acknowledgement; unreachable or ambiguous active processes never count as acknowledged

### 8.7 Machine Truth

Machine declaration lives at:

```text
machines/<machine-name>/machine.json
```

`MachineDeclaration` (`project/registration.py`) records the stable `machine_name`,
`runtime_id`, `canonical_shared_root`, optional `host_id`, `created_at`, `updated_at`, and
`schema_format`. Runtime ownership,
generation, status, and lease expiry live separately in the registration CAS cell
`machines/<machine-name>/registration/`. Local configuration (`config.json`, `gpu-policy.json`,
`cpu-policy.json`) stays under `<MachineRuntime>`. `AgentConfig` (`machine/config.py`) includes
the additive L1 field `log_max_bytes` (default `10 MiB`, validated strictly in `64 KiB .. 1 GiB`)
for detached agent log rotation.

In shared mode, machine identity is explicit:

```bash
qexp agent init --machine gpu2a
qexp project register /path/to/project
```

### 8.8 Agent and Snapshot Truth

Local agent lifecycle and telemetry authority live strictly under `<MachineRuntime>`:

- `agent/lifecycle.json` (`LifecycleHandoffRecord`, `machine/lifecycle.py`) — lifecycle `state`,
  `runtime_id`, `startup_sequence`, `registry_revision`, `owner`, `owner_exited`, `handover`,
  `exiting_from_wake_turn`, `local_wake_turn`, and `updated_at` (no `mode` field)
- `diagnostics/{instance.json,telemetry.json}` — bounded telemetry

On the shared Project root, `entry/worker.py` publishes the advisory snapshot at
`machines/<machine-name>/state/summary.json` (containing instance identity, sequence, flat
external-busy GPU IDs, capacities, and optional `stop_snapshot`). It must not authorize a claim,
prove physical GPU idleness, or override `LOCAL_ADMISSION(40)` responsibility truth.

### 8.9 Cross-Record Ordering

In Format-7, live claim, fencing epoch, and live Attempt authority are **co-located** inside a
single `TaskAggregate` CAS cell (`project/execution_claim.py`). There is no two-record
Task-then-Attempt write split for live execution authority.

Required ordering:

- claim and launch authorization commit via a single Task CAS transition under
  `SCHEMA(10, SH) -> ... -> TASK(50)` (with initial `bounded_lease` clock evidence written to
  `tasks/<task-id>/lease.<token>.json`)
- pre-launch `bounded_lease` renewal is **sidecar-only** under `SCHEMA(10, SH) -> TASK(50, EX) -> PROJECT_CONFIG(69, SH)`:
  it updates `tasks/<task-id>/lease.<token>.json` with **zero** `TaskAggregate` revision increment
  (`ExecutionClaimService.renew_attempt_lease` in `project/execution_claim.py`)
- terminal convergence validates the Task fencing token, writes the immutable Attempt archive
  under `attempts/<task-id>/`, and clears `active_claim` on the Task cell
- Submission manifest state decides staged Task visibility
- Group truth decides dispatch, membership ordering, and Worker Set eligibility
- derived CoW projections mark `ScopeFence` pending under `80`/`81` *before* authoritative CAS
  writes and publish via `ProjectionSink` strictly *after* releasing locks

Pre-launch bounded-lease renewal is permitted only for `active_claim.authority_mode == "bounded_lease"`
claims with `current_attempt.phase == "claimed"`. After `AuthorizeLaunch` commits (`holder_bound`),
renewal never applies.

## 9. Machine-Local Runtime Contracts

### 9.1 Local Directory Layout

The canonical Format-7 `MachineRuntime` v2 directory layout is defined in §6 (`machine/paths.py`).
Per-Project local evidence is partitioned by stable `project_id` under
`<MachineRuntime>/evidence/<project_id>/<attempt_id>/`.

### 9.2 Local Capacity & Responsibility Accounting

GPU and CPU capacity admission, `LocalResponsibilityRecord` transitions, and Option C
`preemptible-lease.json` share a single machine-local lock: `LOCAL_ADMISSION(40)`
(`locks/local_admission.lock`; `machine/capacity.py`, `machine/responsibilities.py`).

Each acquisition is persisted as one file at
`<MachineRuntime>/responsibilities/<acquisition_id>.json` progressing through the 10-state
responsibility lifecycle (`machine/responsibilities.py`). Ambiguous or in-flight sends never
expire by TTL; release requires decision evidence or verified process absence.

#### Machine GPU policy record and admission fence

Machine GPU policy (`gpu-policy.json`, schema v2, `machine/gpu_policy.py`) is serialized under
`LOCAL_ADMISSION(40)`. Explicit, inherited, and automatic source precedence determines the
candidate GPU pool without overriding active responsibilities.

#### Terminal Task cleanup

Terminal Task cleanup (`project/cleanup.py`) is driven by durable obligations
(`obligations/items/<op-id>/`), Task control state, and per-machine acknowledgements, culminating
in a permanent tombstone at `tombstones/<task-id>.json`.

Cleanup preserves three waiver rules:

- **Automatic retirement waiver:** peers whose registration cell (`machines/<name>/registration/`)
  is `retired` or `superseded` with verified zero ownership are automatically waived inside the
  `REGISTRATIONS(66) -> MACHINE(67)` fence.
- **Guarded unregistered-machine waiver:** explicit waivers for unregistered peers require verified
  absence of active claims and detached live attempts.
- **Guarded offline-machine waiver:** explicit waivers (`operator_waived_offline_machine`) for
  registered peers require verified lease expiry beyond the policy clock-skew/reclaimer-clock
  bound, no active reservation, and verified absence of active claims and detached live attempts
  under `MACHINE(67, EX)` and `PROJECT_CONFIG(69, SH)` without mutating peer registration status.

### 9.3 Local Execution Evidence

Execution evidence for each Attempt lives at
`<MachineRuntime>/evidence/<project_id>/<attempt_id>/` (`execution/evidence.py`,
`execution/runner.py`). It binds the launch claimant, wrapper PID and start ticks, process-group
identity, exit observation, and local `progress.json` mailbox (`QEXP_PROGRESS_PATH`). `execution/runner.py` separates local intent transitions under `LAUNCH_GATE(50)`, shared launch
consumption (performed *outside* local locks), and guardian process creation; local locks are
never held across shared I/O or process spawning. There is no live-process Recovery CAS.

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
durable maintenance: event and claim-archive convergence, cleanup and obligation reconciliation,
and local responsibility reconciliation. Because responsibilities are machine-wide, reconciliation
filters by the binding's stable project ID before reading project Task or Attempt truth; it must
never release another registered project's responsibility.

Registry, cursor, and PID state may be rebuilt; unresolved execution evidence is not a disposable
cache. Whole-runtime loss may destroy the only durable exit and accounting evidence.
Loss of its registry, cursor, PID, reservation, or process
records neither changes project truth nor proves an old process stopped. A replacement runtime
requires explicit re-registration and may schedule queued work, but it does not recover or write
a terminal outcome for executions evidenced only by the lost runtime. Durable post-authorization
ownership and fencing retain the Attempt and reservation without automatic replacement; explicit
supersession is required to queue a successor while the old execution remains uncertain.

### 9.5 Pre-Format-7 Legacy Project Cutover

Direct in-place migration from pre-Format-7 releases (including the historical `1.3.35` bridge
command `qexp admin migrate agent`) is retired in Format-7 (`1.5.0`). Projects must be created as
Format-7 roots; see [qexp_upgrade_guide.md](qexp_upgrade_guide.md#format-7-clean-break-cutover-owner-approved-l3).

### Ready-scan scheduling slices

Candidate observation (`projections/ready/selector.py`) runs in bounded slices governed by
`WorkBudget` (`kernel/budget.py`; `agent/dispatch.py` applies tighter per-cycle selection limits)
and returns typed continuation results (`isolation/contracts.py`). Budget exhaustion yields
`incomplete` — never an emptiness proof. Reusing a ranked prefix requires the same
Ready vector, machine, lanes, admission role, scan purpose and effective scheduling
inputs (lane capacity, GPU visibility and availability, provisional offer and Group
usage as applicable). A mismatch restarts ranking, including any accumulated winner
and page hints. Pending prerequisite work still requires independent revalidation
against current Task and Observation evidence. Borrow admission requires a verified
`PrimaryEmptinessProof` for the binding.

### 9.6 MachineRuntime telemetry and fault store

MachineRuntime owns two bounded records under `diagnostics/` (`machine/paths.py`).
The daemon independently publishes `instance.json` for startup, identity, readiness
and final shutdown. Its sequence may advance independently of the control-plane sample.

`telemetry.json` is one atomic `agent_telemetry` record with `schema_version=1`,
`runtime_id`, `instance_id`, `sample_seq`, `persisted_at`, `health` and `faults`.
Reactor phase 4 builds the sections independently and enqueues one record.
The existing coalescing writer fences one replacement, with one pending slot and
one monotonic sequence for the target. The file limit is 193 KiB. Health uses at
most 64 KiB and faults at most 128 KiB including active records, bounded history,
overflow counts and the roster cursor. A failed section is null. Never mix samples.

- Telemetry is advisory. Loss, corruption or slow local writes cannot grant or
  revoke execution, claim or cleanup authority.
- The read-only TelemetryReader checks runtime and instance against available
  identity evidence. Verified live progress requires the matching process and
  monotonic clock domain. A missing section yields partial coverage. Fault
  overflow or stale progress can degrade the summary even with both sections.
- Filter diagnostics before pagination. Offline reset requires the nonblocking
  `SCHEDULER_AUTHORITY(10)` lock, rejects a live agent and removes the sample
  by inode without decoding it. Absence is a no-op. Preserve lifecycle identity.

#### Local snapshot rollout

L1 for the telemetry-only change from cleanup-compatible builds (including
`4ff53086`). Released 1.5.1 also crosses the
[cleanup upgrade](qexp_acceptance.md#format-7-cleanup-upgrade-from-151)
and requires its L2 barrier. Check build provenance since both can identify
as 1.5.1. For the telemetry-only change switch one machine at a time with
`python -m pip install --force-reinstall --no-deps "$WHEEL"` in the existing
environment followed by `qexp agent restart`. Repeat after interruption or use
the previous cleanup-compatible wheel for rollback. No Project migration or workload drain.
Other machines may remain on the cleanup-compatible build. During a local
version mismatch diagnostics
are untrusted. The new reader ignores the old pair. Older CLIs may list obsolete
faults. Resume diagnosis after a fresh matching sample. Reset applies only to
the installed layout. Resolved diagnostic history may expire across restart.

Measure package switch to agent return separately. Require zero workload
interruption, a matching sample within 30 seconds of return on a healthy daemon,
and the separate terminal reconciliation budget in §17. Verify upgrade, rollback
and re-upgrade with live Attempts, stale fault files, offline exit and unresolved
findings. An empty new fault ring alone cannot establish recovery.

### 9.7 Project I/O isolation executor

The machine agent isolates all blocking shared-Project I/O behind a persistent four-slot worker
pool (`isolation/pool.py`, `isolation/sandbox.py`, `isolation/worker.py`, `entry/worker.py`) over
length-prefixed `QXP2` `AF_UNIX SOCK_STREAM` frames (`isolation/codec.py`):

- **Time and read admission.** The agent's default 250 ms submission window covers
  slot acquisition and transport. Worker execution uses the operation soft limit
  (2 s for observation, 5 s for registration). A real caller, stop or shutdown
  deadline travels over the local socket as an absolute same-host monotonic cutoff.
  Delivery consumes that allowance. Expiry before invocation produces
  `request_expired` with no effect. Deadlines cannot interrupt blocked filesystem I/O.
  Candidate reads share the scope limits of 640 operations and 8 MiB, with 64 items.
  Running-task usage requires a consistent Observation proof across pages.
  Full owner vector checks and running-task enumeration precede ranked slices
  and still scale with their inputs. They cannot resume within a slice.
  An incomplete demand refresh invalidates cached emptiness.
- **Registration.** A verified direct renewal can retire obsolete versions under
  the machine lock using [bounded retention](qexp_maintenance.md#registration-retention).

- **Frame & payload limits:** `256 KiB` global frame cap (`MAX_FRAME_BYTES = 262_144`), with
  `64 KiB` / `128 KiB` per-operation payload caps.
- **Closed 12-operation catalog (`OperationKind` in `isolation/contracts.py`, dispatched in `entry/worker.py`):**

| Operation | Purpose |
| --- | --- |
| `ValidateAndRenewRegistration` | Registration cell validation and renewal |
| `PublishMachineSnapshot` | Advisory `machines/<name>/state/summary.json` publication |
| `ObserveScopeState` | Scope and coverage observation |
| `ObserveCandidates` | Bounded Ready candidate discovery |
| `CommitClaim` | Fenced co-located Task claim |
| `AuthorizeLaunch` | Fenced launch authorization (`claimed -> starting`, `holder_bound`) |
| `ReconcileTx` | Shared transaction decision reconciliation |
| `SyncRunningAttempt` | Existing execution supervision |
| `CommitTerminationSignal` | Shared termination signal commitment |
| `CommitTerminalAttempt` | Terminal lifecycle convergence and archival |
| `AdvanceObligationStep` | Cooperative maintenance and Group control advancement |
| `PublishProgress` | Advisory `progress-v3/` publication |

- **Isolation & fencing:** Slots reuse persistent worker interpreters while enforcing executor
  epoch fencing (`isolation/epoch.json`) and `StorageBindingAuthorityGuard`. Two simultaneously
  hung workers must not starve a healthy peer slot (`supported_hang_limit = 2`).
- **Fairness qualification:** With two sibling workers blocked/non-returning, a healthy peer
  binding must still complete primary claim/admission and applied pre-launch renewal within the
  qualification bound without releasing the blocked workers first.
- **Arbiter fairness:** `isolation/arbiter.py` applies weighted bounded admission across service
  classes so renewal, supervision, claims, and obligation maintenance each make forward progress.
- **Pool health:** `PoolHealthSnapshot` (`isolation/contracts.py`) reports slot states, overdue
  workers, free capacity, and envelope status without exposing sensitive payloads.

### 9.8 Reactor lane health and snapshot progression

Control-plane health is reported from reactor lanes (`agent/reactor.py`, `agent/dispatch.py`,
`agent/telemetry/health.py`) rather than a separate legacy heartbeat thread or watchdog:

- `diagnostics/telemetry.json` records lane progress, fault evidence, and bounded
  snapshot progression (`RENEWAL_ROTATION_WINDOW = 64`, `SNAPSHOT_TOP_ITEMS_LIMIT = 8`)
- a live agent PID alone does not prove control-plane health; readers distinguish process liveness
  from lane progress and freshness
- telemetry remains privacy-bounded and strictly separate from scheduling authority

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

Bounded Submission abort cleanup loads immutable plan items in page order and advances a numeric
`offset` cursor (`offset`, `manifest_state`, `progress_scope`) across recovery invocations.

### 10.2 Prepare

Submission preparation (`prepare_submission`) normalizes the request and derives digests before
locking, then acquires the Format-7 shared schema lock (`SharedSchemaLockRank.SCHEMA` [10 SH];
`schema/version.json` validation is performed by CLI/caller Project resolution rather than inside
`prepare_submission`) and, when an idempotency key is supplied, its keyed idempotency lock
(`IDEMPOTENCY` [20]), without acquiring `SharedGroupLockRank.GROUP` (`40`) or reading Group/Task
cells:

1. before acquiring locks, parse and normalize the complete raw request, including resolved
   working directories, Fork B+ `placement`, and explicit overrides (Project resolution source and
   Group resolution source are per-invocation provenance excluded from the canonical request digest)
2. before acquiring locks, derive `raw_request_digest` and `semantic_digest`
3. acquire `SCHEMA` (10 SH) and, when supplied, exclusive `IDEMPOTENCY` (20) to check or create
   the idempotency binding
4. if an idempotency binding already exists, Project-scoped store-level replay accepts when either
   `semantic_digest` or `raw_request_digest` matches the binding (rejecting with
   `idempotency_key_conflict` only when both differ), while CLI submission enforces strict raw
   idempotency (see §8.5); replay reuses the persisted `SubmissionManifest`, immutable plan pages,
   and Task identities within that Project's `.qexp` store
5. if new, verify no requested Task ID is permanently tombstoned, then persist
   the `PREPARED` `SubmissionManifest`, immutable plan pages, and idempotency binding
6. during continuation (`continue_submission`), execute strictly separated lock scopes matching the
   lock-rank DAG:
   - **Rank reservation (`SCHEMA` [10 SH] → `RANK_AUTHORITY` [65 EX]):**
     reserve the monotonic `queue_rank` block and release Rank `65` completely before acquiring any
     Group, Dependency, or Task locks
   - **Group pending mark (`GROUP` [40 EX]):** for grouped submissions, reconcile any
     prior pending submission, validate Group state, reserve Group membership sequences, freeze
     `resolved_group_live_progress` on `Group.pending_submission`, and release Rank `40`
   - **Draft Task cells & dependency edges:** publish draft Task cells (invisible until manifest
     commit) and, when dependencies exist, register edges in the dependency graph (taking
     `GROUP` [40 EX] alongside dependency registration for grouped submissions to
     revalidate `Group.pending_submission`)
   - **Single commit point (`SCHEMA` [10 SH]):** `SubmissionPagesStore.transition_manifest_state()`
     acquires the schema read lock and CAS-transitions the `SubmissionManifest` from `PREPARED` to
     `COMMITTED` (persisting `allocated_rank_range`, `group_seq_range`,
     `resolved_group_live_progress`, and `dependency_graph_rev`). For grouped or explicitly
     machine-targeted submissions, commit validation and the manifest transition hold
     `SCHEMA(10, SH) -> optional GROUP(40, EX) -> sorted optional MACHINE(67, SH)` (sorted by
     canonical lock path) to revalidate Group and target-machine registration eligibility atomically.

Every authoritative Task or Group writer—including submission, scheduler claim/launch/terminal
transitions, in-place queue controls, Group control, dependency edits, and cleanup reconciliation—acquires
`SCHEMA(10, SH)` before its identity, Group, Task, or leaf locks.
Schema/rank-authority repair holds the exclusive `SCHEMA(10, EX)` lock,
waiting for all narrow `SCHEMA(10, SH)` writers and preventing schema mutation from overtaking an in-flight writer.
After acquiring either side of the writer fence, writers validate the flat Format-7 schema identity
(`format: 7`). Nested writer scopes reuse the outer
validation while retaining its schema lock.

The manifest exists before Task or provisional Group publication, so continuation or authorized
repair can recover a terminal interruption. Dry-run uses the same typed normalization and read-only
checks but does not create a manifest or idempotency mapping, allocate final Task IDs or `queue_rank`
values, activate an agent, or write any other state. Read-only `doctor` verifies schema, locks,
identity, outbox, ownership, and binding evidence without mutating them; it does not enumerate
interrupted submission IDs, retry keys, or pending Group commits. Operators should preserve the
prepared-operation disclosure and idempotency key, inspect known operations with
`qexp admin operation`, and replay with the same key; clearing or finalizing a pending commit is
performed by continuation or explicit authorized repair under `SCHEMA(10, SH) -> GROUP(40, EX)`.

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

### 10.3 Manifest Commit and Cooperative Finalization

Format-7 submission (`project/submission.py`, `project/submission_pages.py`) uses a manifest
`VersionedCasCell` plus immutable plan pages instead of per-Task dirty markers:

1. **Prepare manifest & plan:** Allocate compact Task IDs (deterministic keyed/manifest derivation,
   digest derivation for unkeyed previews, or random fallback redrawing entropy for unkeyed store
   requests; duplicate explicit IDs raise `duplicate_task_id`, keyed in-batch collisions increment
   a counter, and tombstoned IDs are rejected before preparation while existing authoritative IDs
   are rejected during draft creation after manifest preparation,
   `project/submission.py`: `_normalize_request`, `lookup_existing_submission`, `prepare_submission`, `_create_draft_task`, `continue_submission`),
   write immutable plan pages under
   `operations/submissions/<op-id>/pages/`, and persist the `SubmissionManifest` CAS cell in
   `PREPARED` state binding `raw_request_digest` and `semantic_digest`.
2. **Continuation — reserve & stage:** In separate lock scopes (`project/submission.py`:
   `_reserve_or_load_rank_range`),
   allocate the contiguous rank block under `RANK_AUTHORITY(65)` and release Rank `65` before
   acquiring `GROUP(40)` to set `Group.pending_submission` (freezing
   `resolved_group_live_progress`), then materialize draft Tasks and register dependencies.
3. **Commit:** Transition `SubmissionManifest` from `PREPARED -> COMMITTED` as the atomic logical
   visibility point (persisting `allocated_rank_range` and `group_seq_range`), marking affected
   `ScopeFence`s pending before authoritative writes.
4. **Cooperative finalization:** Advance Group counters/intervals, clear `pending_submission`,
   and dispatch `ProjectionSink` updates strictly outside locks. Interrupted `PREPARED`
   manifests are resumed idempotently or transitioned to `ABORTED` with a durable cleanup
   obligation (`project/submission.py`).

A `COMMITTED` manifest is never rolled back to `PREPARED` or deleted; replay reuses the persisted
plan, IDs, and `allocated_rank_range`.

## 11. Group Control Protocol

### 11.1 Working-set activity and dispatch

All published Groups accept submissions and remain visible and submittable regardless of age or
inactivity: Format-7 has no 7-day Group eviction, age-based retirement, separate visibility subset
index, or due-entry schedule (`app/queries/groups.py`). Discovery reads bounded directory
candidates and applies query filters. The Group writer lock orders membership publication against
the cancellation high-water mark, and pause/resume advance the dispatch epoch. `qexp group wake` performs a read-only Group lookup, writes a best-effort monotonic activity hint
(`hints/activity.json`, using the caller-supplied UTC timestamp; `project/events.py:write_activity_hint_monotonic`,
`app/commands/group_ops.py:wake_group`), and attempts local activation. The shared filesystem timestamps each
durable activity intent and historical enrollment; its metadata clock must use synchronized UTC
along with the agents.

Pause behavior:

- sets `dispatch_state = paused`
- increments `dispatch_epoch`
- prevents new claims and new launch authorizations
- does not terminate Attempts whose launch authorization already won
- does not prevent a Group from receiving queued Tasks

### 11.2 Group Cancellation

`qexp group cancel` acquires `GROUP(40)`, appends a cancellation barrier with
`high_watermark = next_seq - 1` and `terminate_running` to `GroupAggregate`, and
enqueues a durable obligation under `obligations/items/<operation-id>/`
(`project/_group_control_cancel.py`, `project/obligations.py`). Cooperative stepping and
quiescence follow [§11.3.1 Format-7 Group Control and Quiescence](#1131-format-7-group-control-and-quiescence).

### 11.3 Worker Set Changes

Add, drain, and remove operations acquire the Group lock.

Drain:

- changes the worker state to `draining`
- blocks new claims on that machine for the Group
- allows already authorized Attempts to finish

Final removal requires:

- no active Attempt owned by the machine for the Group
- every remaining unclaimed queued Task in the Group retains at least one surviving `active`
  worker allowed by its `placement` whose static `gpu_limit_gpus` can fit `requested_gpus`

If blockers exist, the operation records blocking Task IDs on the removal obligation and remains
incomplete until the user retargets or cancels those Tasks. Forced removal (`--all`) publishes
termination intent (and repeated `remove --all` may monotonically escalate an existing drain from
`terminate_running=false` to `true`, never downgrade it), without bypassing queued-work or
ambiguous process safety checks. Pending CLI removals activate the local agent after durable
publication. See §11.3.1 for the Format-7 Group control module architecture and invariants.

### 11.3.1 Format-7 Group Control and Quiescence

Format-7 retires the pre-cutover `groups-v2/` namespace migration and `group-service-v1` locator
shards. Group truth lives directly in `groups/<group-name>/` (`VersionedCasCell` + interval pages),
and all Group control operations execute through the 6-module Tier 3D DAG under `project/`:

- `_group_control_types.py` (100% pure DTOs, HMAC-signed `_ScanCursor`, `_ScanStepState`, intent
  validator — zero filesystem I/O);
- `_group_control_tx.py` (ownership intents under `obligations/intents/<id>.json`, pending
  submission reconciliation, Group `ScopeFence` + CAS publication);
- `_group_control_scan.py` (disjoint from `_tx`; fail-closed sizing, `WorkBudget` read reservations,
  B-tree submission index traversal, locked `10->40->50->81` Task cancellation);
- `_group_control_cancel.py` & `_group_control_worker_removal.py` (disjoint state machines) behind
  the public facade `group_control.py`.

Surviving Group control and quiescence invariants:

1. **AB-01 stale Phase-2 isolation:** Phase-2 cancel and worker-removal steps evaluate their domain
   guard (`barrier.state == "active"` or `(state == "draining", removal_obligation_id, state_epoch)`)
   under `SCHEMA(10, SH) -> GROUP(40, EX)` *before* reading `ObligationRecord`, intents, or cold
   submission pages, returning `noop_stale` with zero business/cell/scope/obligation mutations.
2. **Breakpoint 1B vs. `PREPARED` preservation:** `begin_group_cancel` pins only
   `pending_submission.op_id` under lock and aborts that manifest if `PREPARED`; `begin_worker_removal`
   and simple Group mutations reconcile `COMMITTED`/`ABORTED` while preserving `PREPARED`.
3. **Single ownership intent durability & replay idempotency:** `obligations/intents/<id>.json` is
   created via `create_if_absent_json` under `fenced_mutations(fence)` with `ensure_file_and_parent_durable`.
   In-lock active-then-retired lookup prevents re-draining a re-added worker; post-CAS `conflict`
   compensates via guarded `_cleanup_orphan_barrier` / `_rollback_unlinked_worker_removal`.
4. **Obligation-driven quiescence:** Active Group cancellation and worker-removal obligations are
   stepped cooperatively via `ObligationStore` (`Shared rank OBLIGATIONS = 70`) under
   `WorkBudget` without scanning retained Group or Task history. A Group with no active obligation
   retains zero hot service sessions and does not block `on_demand` idle exit.

### 11.3.2 Background membership discovery and recovery

Group membership discovery and interval scans consume committed Submission interval pages bound to
each Group under `WorkBudget`. Coverage advances strictly across verified consecutive intervals;
`WorkBudget` exhaustion yields a signed continuation cursor (`_ScanCursor`) rather than inferring
an empty Group or dropping remaining members. All shared obligation work is governed by
[qexp_maintenance.md](qexp_maintenance.md).
No Group receives a dedicated thread. These are cooperative work limits, not a bound on blocking
filesystem calls or fsync latency.

Ready classification, scheduler eligibility, and dependency checks determine Submission visibility
directly from the `SubmissionManifest` CAS cell (`operations/submissions/<op-id>/manifest/`) and
immutable plan pages (`pages/`). There is no `indexes/submission-control/records/` receipt layer.

### 11.3.3 Discovery metadata maintenance

Format-7 retires the pre-cutover Group discovery change journal (`rechecks/retention.json`),
`group-service-v1` maintenance locators, and legacy cancellation receipt reclamation. Cooperative
maintenance for Group intervals, obligations, projections, and cleanup runs under the bounded
`ObligationStore` and `ObligationRunner` rules in [qexp_maintenance.md](qexp_maintenance.md).

### 11.4 Single Task Cancellation

`project/execution_lifecycle.py` distinguishes two cases under `TASK(50)`:

- **Unclaimed `queued` Task:** cancels immediately and transitions `phase` to `cancelled`.
- **Active ownership (`claimed`, `starting`, or `running`):** records cancellation intent and
  `terminate_running` on the Task cell; execution converges asynchronously via the owning agent
  and termination acknowledgement. Active reservations are never released immediately by the
  cancellation request itself.

### 11.5 Queued Placement Changes

Queued placement, pause/resume, and rank reorder operations are implemented as guarded direct Task
queue-control transactions (`project/queue_controls.py`), not `operations/availability/` records:

- mutate `TaskAggregate.placement` or `TaskAggregate.scheduling` (`queue_rank`, `paused`,
  `ready_generation`) under `GROUP(40)` / `TASK(50)` (acquiring and releasing `RANK_AUTHORITY(65)`
  before `TASK(50)` when allocating a new rank)
- mark affected `ScopeFence`s pending prior to truth write and publish Ready projections strictly
  after releasing locks
- reject changes when a Task is no longer `queued` or has active execution authority

### 11.6 Queue Priority and Sparse Format-7 Encoding

Queue Priority ([qexp_product_spec.md §9.2.1](qexp_product_spec.md#921-queue-priority-group-priority-and-single-task-expedite))
uses a **permanent Format-7 sparse additive-default encoding** (not a temporary compatibility shim)
across all four persisted structures:

| Structure | Field | Write rule | Read default |
| --- | --- | --- | --- |
| `GroupAggregate` (`project/group_cell.py`) | `"priority"` | Emitted iff `!= "normal"` | `GroupPriority.NORMAL` |
| `TaskSchedulingState` (`project/task_cell.py`) | `"expedited"` | Emitted iff `True` | `False` |
| `SubmissionTaskPlanItem` (`project/submission_pages.py`) | `"expedited"` | Emitted iff `True` | `False` |
| `PersistedBucketAddress` (`projections/ready/layout.py`) | `"expedited"` | Emitted iff `True` (`.expedited` bucket suffix only when `True`) | `False` |

Unknown keys remain rejected and present values are strictly validated (`GroupPriority` or strict
`bool`). Default records (`priority="normal"`, `expedited=False`) produce **byte-identical**
`group_epoch_digest`, `canonical_json_digest(task.to_payload())` (and retained `shared_proof_digest`),
and Submission raw/semantic/task-tx canonical digests.

Locking, fences, and projection mechanics (0 new lock ranks, 0 new `ScopeFence` kinds, 0
`ObservationIndex` changes):

- **Group priority update (`update_group_config`):** Runs under
  `SCHEMA(10, SH) -> GROUP(40, EX) -> SCOPE_SHARD(81, EX)`, updates `group_epoch_digest`, marks
  `ready:group.<name>` dirty pre-write, and emits `GroupUpdatedEvent`. Does **not** bump
  `dispatch_epoch` or `worker_set_epoch` and rewrites **0** member Task cells. Unspecified fields
  merge inside the `GROUP(40, EX)` lock so concurrent `--priority` and `--live-progress` updates do
  not overwrite each other.
- **Task expedite (`expedite_tasks`):** Reuses `_run_batch_queued_task_mutation` under
  `SCHEMA(10, SH) -> sorted GROUP(40, EX) -> sorted TASK(50, EX) -> sorted SCOPE_SHARD(81, EX)`
  with no `RANK_AUTHORITY(65)` lock. Checks committed `SubmissionManifest` status for any
  `submission_op_id` draft **before** the `unchanged` no-op check. Advances `ready_generation` and
  migrates the Task within its owner between regular and `.expedited` buckets.
- **`QueueEngine` selection & continuation (`projections/ready/selector.py`):** Orders candidates by
  4-tuple `SelectionKey = (role_rank, priority_band, queue_rank, task_id)` (module-internal
  `_BestCandidate` 5-tuple carries `scope_key`; `_scan_digest` ordering tag bumped to `v2`).
  Continuation cutoff applies intra-bucket `(after_key[2], after_key[3])` **only** when
  `(role_rank, priority_band) == (after_key[0], after_key[1])`; streams with a smaller
  `(role_rank, priority_band)` are skipped and larger bands are scanned from their beginning.
- **Bounded inspection (`projections/ready/inspect.py`):** `QueueInspectQuery` pushes optional
  `lane` filtering down before lazy k-way min-heap merge over `CowPageRef.min_key` bounds.
  `route_truncated` is tracked separately from `_Meter.exhausted` so one capped machine route does
  not abort sibling machines or final `V_after` verification; final snapshot assembly merges
  `exhausted = meter.exhausted or route_truncated` (preserving `budget_exhausted=True` /
  `CoverageState.PARTIAL`).

See [qexp_upgrade_guide.md](qexp_upgrade_guide.md#queue-priority-update-format-7-owner-approved-l2)
for the Owner-approved L2 cutover and rollback boundary.

## 12. Offer Protocol (Retired in Format-7)

Format-7 retires the pre-cutover `home`/`spillover` offer-deadline protocol and
`indexes/offer-deadlines/` scanner. Multi-machine eligibility is expressed directly via
`TaskPlacement` (`mode: "group"` or `mode: "machines"`) and Group Worker `scheduling_role`
(`primary` / `borrow`) plus temporary `Gather` overlays (`project/gather.py`).

## 13. Claim and Launch Protocol

### 13.1 Cross-Project Selection & CoW Ready Index

The machine agent selects work from its resident binding working set (`agent/working_set.py`,
`agent/dispatch.py`) using bounded candidate discovery (`ObserveCandidates`,
`projections/ready/selector.py`) governed by `WorkBudget` (`kernel/budget.py`):

- selection scans CoW `indexes/ready/` scopes in canonical `(role_rank, priority_band, queue_rank, task_id)` order
  with First-Fit eligibility over `(lane, width)` buckets
- budget exhaustion yields `incomplete` (never emptiness); borrow admission requires a verified
  `PrimaryEmptinessProof` for the binding
- derived Ready indexes may lag authoritative truth and are repaired via `ObligationRunner` /
  `FullAuditCoordinator` without blocking safe execution claims

### 13.1.1 Portable Work Slice Contract

Bounded execution uses `WorkBudget` (`kernel/budget.py`) with operation-specific limits (for
example, tighter per-cycle selection limits in `agent/dispatch.py`). Yielded slices record durable
continuation cursors and never imply completeness.

### 13.1.2 Machine-Wide Resource Gate

Local GPU and CPU admission share `LOCAL_ADMISSION(40)` (`machine/capacity.py`,
`machine/responsibilities.py`), enforcing mutual exclusion across ordinary responsibilities and
Option C `<MachineRuntime>/preemptible-lease.json` (`machine/paths.py:385–386`).

### 13.2 Eligibility

Eligibility is determined from authoritative Task and Group state (`project/execution_claim.py`,
`kernel/models.py`):

- grouped Tasks require Group `dispatch_state == "active"`, Worker membership `state == "active"`,
  role admission (`primary` or `borrow` with verified `PrimaryEmptinessProof`), and `gpu_limit_gpus`
  headroom
- Task `placement` must allow the machine
- an active `Gather` overlay restricts target-GPU admission to its exact target machine
  (`held_by_gather` / `ProjectReasonCode.CAS_CONFLICT`)

### 13.3 Responsibility Reservation & 13.4 Global Claim

1. Acquire a local `LocalResponsibilityRecord` under `LOCAL_ADMISSION(40)` before sending
   `CommitClaim`.
2. Commit `CommitClaim` (`project/execution_claim.py`) as a **single co-located `TaskAggregate`
   CAS transition** creating `active_claim` (`TaskActiveClaim`) and `current_attempt` (`TaskCurrentAttempt`, `phase = "claimed"`), incrementing
   `fencing_epoch`, and (when `authority_mode == "bounded_lease"`) writing clock evidence to
   `tasks/<task-id>/lease.<token>.json`.
3. Ambiguous claim sends retain their responsibility record until reconciled via `ReconcileTx`.

### 13.5 Final Launch Gate & 13.6 Process Creation

`AuthorizeLaunch` (`project/execution_claim.py`) acquires
`SCHEMA(10, SH) -> GROUP(40, EX, opt) -> TASK(50, EX) -> MACHINE(67, SH) -> PROJECT_CONFIG(69, SH)`,
validates claim/actor identity first (rejecting mismatches with `VALIDATION_FAILED`), then verifies
live shared registration eligibility (`status == "eligible"` with `runtime_id` and
`registration_generation` matching both the actor and `active_claim`, rejecting with
`registration_ineligible` otherwise), and commits the one-winner `claimed -> starting`
transition on `TaskAggregate`, switching `authority_mode` to `holder_bound` with null lease
evidence. Locks are released before process spawn. `execution/runner.py` records local launch intent under `LAUNCH_GATE(50)`, releases the local
lock before shared launch consumption and guardian process creation, writes local
`evidence/<project_id>/<attempt_id>/`, and the agent publishes `running` via `SyncRunningAttempt`.

## 14. Compensation and Reservation Convergence

Compensation is evidence-based (`execution/reconciliation.py`, `machine/responsibilities.py`):

- pre-launch claim failure or abort releases local responsibility only after durable rejection or
  reconciled non-commit proof (`ReconcileTx`)
- ambiguous `AuthorizeLaunch` or process-creation outcomes retain local responsibility and
  evidence until exact PID/start-tick absence or terminal convergence is verified

## 15. Lease and Fencing Protocol

### 15.1 Renewal

Renewal applies **exclusively** to pre-launch `bounded_lease` claims
(`current_attempt.phase == "claimed"`) via `project/execution_claim.py` and `project/lease.py`.
It performs a **sidecar-only** update to `tasks/<task-id>/lease.<token>.json` under
`SCHEMA(10, SH) -> TASK(50, EX) -> PROJECT_CONFIG(69, SH)` with **zero** `TaskAggregate` revision increment. Once
`AuthorizeLaunch` commits (`holder_bound`), renewal never applies.

### 15.2 Pre-Launch Expiry

A `bounded_lease` claim is reclaimable by a peer only when conservative UTC comparison establishes
`now >= expiry + holder_bound + reclaimer_bound` (`kernel/clock.py`,
`project/execution_lifecycle.py`). The verified same holder (`is_same_holder`: matching
`machine_name`, `runtime_id`, and `registration_generation`) recovering its own unlaunched
pre-launch claim (`attempt.launch_id is None`, `not attempt.launch_consumed`, and not in a
post-launch phase) may close an expired claim without a
cross-machine `reclaimer_clock` when `reason == "prelaunch_lease_expired"` once
`now >= expiry + holder_bound` (or immediately on
`authorize_launch_rejected`). Expiry archives the claim and returns the Task to `queued`
(or `cancelled` when cancellation intent is set).

### 15.3 Post-Authorization Expiry

Once `AuthorizeLaunch` commits (`starting` or `running`), the Attempt is `holder_bound` and
**never expires**, never enters remote Recovery, and never receives an automatic successor.

### 15.4 Recovery CAS (Retired)

The legacy orphan recovery CAS (`attempt_recovery.py`, `orphan_recovery.py`,
`authority_orphan_recovery`) is retired; Format-7 has no `orphaned` Attempt phase. Uncertain
active executions are resolved only through durable local reconciliation or explicit exact-ID
supersession (`project/execution_lifecycle.py`); see [qexp_upgrade_guide.md](qexp_upgrade_guide.md).

### 15.5 Durable Termination

Termination decisions are scoped by `(project_id, attempt_id)` (`execution/termination.py`) and
committed via `CommitTerminationSignal` / `CommitTerminalAttempt` (`entry/worker.py`,
`project/execution_lifecycle.py`). A signal is never sent on
uncertain process identity; verified wrapper PID and start-time ticks are required.

### 15.6 Other Return Cases

Returned terminal Attempt phases (`succeeded`, `failed`, `cancelled`) write an immutable
Attempt archive under `attempts/<task-id>/`, clear `TaskAggregate.active_claim`, and trigger
local evidence/responsibility cleanup once quiescence is verified (`execution/cleanup.py`).
For direct `PrincipalKind.LIVE_AGENT` and delegated `WORKER(delegator=LIVE_AGENT)` actors
(`is_live_agent_actor` / `claim_holder_matches_actor` in `project/lease.py`), `commit_terminal`
(`project/execution_lifecycle.py`) and `close_unconsumed_launch` (`project/execution_claim.py`)
verify that `actor.machine_name`, `actor.runtime_id`, and `actor.registration_generation` all match
`active_claim` — `commit_terminal` raises `ConflictError("claim_holder_mismatch")`, while
`close_unconsumed_launch` returns `status="not_active"` with `project:claim_holder_mismatch`
(`ExecutionLifecycleService.commit_terminal` in `project/execution_lifecycle.py`,
`ExecutionClaimService.close_unconsumed_launch` in `project/execution_claim.py`) — while
preserving `CLI` recovery and same-holder completion.
`superseded` is a supersession operation outcome (`SupersedeOutcome` in
`project/execution_lifecycle.py`, distinct from `SupersedeTargetPhase`), not a
terminal Attempt phase; supersession writes an interim `cancelled` archive and settles the final
historical result separately.

## 16. Retry Protocol

Ordinary retry (`project/execution_lifecycle.py`) requeues a `failed` Task while preserving its
`task_id`, `spec_ref`, `placement`, `queue_rank`, and `group_name`:

- retry is permitted **only** when, after revalidating under authority locks (`GROUP(40) -> TASK(50)`),
  the selected Task revision, Group membership, and failed Attempt identity still match the caller's
  selection (stale selections are rejected fail-closed), Task `phase == "failed"`, no `active_claim`
  or live ownership exists, and the latest archived Attempt confirms the `failed` result (the retry
  writer validates archive pair identity, latest Attempt number, `failed` terminal phase, and
  expected failed Attempt identity in `ExecutionLifecycleService.retry_task`, `project/execution_lifecycle.py`)
- non-failed Tasks (including `cancelled`) are rejected with `task_not_retryable`
- Group retry (`app/commands/group_ops.py`) selects candidates from verified observation pages
  with frozen targets (no directory-scan fallback)
- automatic retry is never performed

### Active-owner supersession

Explicit `--supersede-attempt` (`project/execution_lifecycle.py`) transitions active durable
ownership using `target_phase`:

- writes an interim nonfinal `cancelled` archive for the superseded Attempt
- distinguishes consumed launches (detached execution retained for historical settlement) from
  unconsumed release obligations (`tasks/<task-id>/releases/`)
- warns operators about duplicate external execution risk; never signals the old process
- is idempotent for the exact target identity

### Incarnation provenance

Current ownership binds `(machine_name, runtime_id, registration_generation)` on
`TaskAggregate.active_claim` (`project/task_cell.py`, `project/registration.py`). Unknown or
mismatched provenance fails closed rather than authorizing takeover or automatic recovery.

## 17. Agent Lifecycle

### 17.0 Lifecycle independence invariant

Stopping or losing only the machine agent does not signal, detach, or relaunch an already
authorized runner, guardian, or process group. The runner writes an immutable exit
observation containing the Attempt and Task identity. On the next agent start, startup
reconciliation validates that identity, then either restores supervision of the same durable
owner without token rotation or publishes the recorded exit through the original Attempt.
(Pre-1.4.12 builds also ran an orphan recovery CAS for live legacy orphans; that path is
retired in 1.4.12.) A mismatched or incomplete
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
changes the global policy. Unresolved demand or a failed maintenance pass is not proof of idleness.
On-demand startup permits an empty enabled roster and suppresses idle exit until an enabled binding
is observed in the registry (`has_consumed_binding` is set upon observing any enabled binding,
without requiring successful processing of that binding). After observation, later registry
emptiness does not re-enter startup wait.

### 17.2 Daemon Mode

Daemon mode remains active until explicit stop or unrecoverable local failure.

```bash
qexp agent start
qexp agent run
```

`agent start` ensures a detached agent, waits for `ACTIVE` live-owner process readiness
(`machine.LifecycleOwner`), and does not restart a healthy process. Process startup, telemetry
convergence, and Project scheduling eligibility are distinct phases: the daemon advances lifecycle
to `ACTIVE` before capacity initialization, runtime assembly, and the first reactor cycle, so CLI
readiness can succeed while Project telemetry or scheduling eligibility is still converging.
Unknown registry or recovery evidence blocks scheduling eligibility rather than process launch.
On-demand startup also permits an empty enabled roster and suppresses idle exit until an enabled
binding is observed in the registry. `agent run` keeps
the agent in the current terminal for debugging. It has no structured output format or finite
startup record. Restart readiness is observed separately: process replacement may return while
Project readiness remains pending, and `agent status` reports later convergence. Both modes auto-start after local submission;
they differ only in whether true idleness ends the agent process.

The machine agent captures `qqtools.__version__` once at startup and records it in
`<MachineRuntime>/diagnostics/instance.json` (`agent/telemetry/instance.py`). Version comparison
(`app/queries/agent_health.py`) normalizes whitespace and leading `v` for boolean mismatch
reporting; a version match does not prove identical running code.

### 17.3 Agent Startup Reconciliation

On startup, the agent acquires `SCHEDULER_AUTHORITY(10)`, validates `identity.json` and
`current-generation.json` (`machine/identity.py`), loads `projects-registry.json` (`machine/registry.py`),
reconciles local `evidence/<project_id>/<attempt_id>/` and `responsibilities/` against durable
Project state (`execution/evidence.py`, `execution/reconciliation.py`), and opens a fresh QXP2
executor epoch (`isolation/epoch.json`). Unverified local processes remain conservative admission
blockers until reconciled.

### 17.4 Agent Exit Evidence and Diagnostic Logs

Agent lifecycle state is stored in `<MachineRuntime>/agent/lifecycle.json` (`LifecycleHandoffRecord`,
`machine/lifecycle.py`) and instance telemetry in `<MachineRuntime>/diagnostics/instance.json`
(`agent/telemetry/instance.py`).

- **Signals:** `SIGTERM` and `SIGINT` request orderly shutdown; `SIGHUP` is counted nonfatally
  without selecting a stop reason (`agent/daemon.py`).
- **Logs:** Detached agent logs write to `<MachineRuntime>/logs/agent.log` with rotation to
  `agent.log.1` (`app/commands/activation.py`, `agent/local_lanes.py`).
- **Version comparison:** Agent version telemetry normalizes whitespace and leading `v` for
  boolean mismatch reporting (`app/queries/agent_health.py`). A version match does not prove
  identical code.

## 18. Events and Derived Data

### Single-file `LocalResponsibility` and control-plane fairness (Format-7)

Format-7 replaces the retired 16-bucket local membership store and synchronous multi-lane authority
sweeps with:

1. **Single-file 10-state `LocalResponsibilityRecord` (`machine/responsibilities.py`):** Each local
   acquisition lives at `<MachineRuntime>/responsibilities/<acquisition_id>.json`, serialized under
   `Local rank LOCAL_ADMISSION = 40` (`locks/local_admission.lock`) alongside GPU/CPU capacity
   and Option C single-file `<MachineRuntime>/preemptible-lease.json` (`machine/capacity.py`).
   Missing or corrupt records fail closed and never prove absence or authorize replacement launches.
2. **Evidence retention & writer-quiescence cleanup proof:** Local evidence under
   `<MachineRuntime>/evidence/<project_id>/<attempt_id>/` (launch intent, process registration,
   exit observation, `progress.json` mailbox) is never expired by agent downtime. Local cleanup
   (`LocalCleanupPort` / `execution/cleanup.py`) verifies terminal Task/Attempt identity, wrapper
   PID/start-tick and process-group absence, and durable `LocalCleanupAckEvidence` before deleting
   evidence or retiring responsibility.
3. **Bounded control-plane rotation & nonblocking termination:** The agent reactor
   (`agent/reactor.py`, `agent/local_lanes.py`) rotates fairly across resident bindings without
   holding `ATTEMPT_CONTROL(60)` across sleeps: SIGTERM is durably recorded before tracking the
   grace period with a process-local monotonic deadline (`SIGKILL` is never sent early, and restart
   grants a fresh grace period rather than inferring absence from elapsed time). Advisory `summary.json` snapshot publication suppresses redundant replacements when persisted
   content is unchanged (`agent.json` and `gpu.json` are reserved sections), while authority
   commits never suppress durable writes.

Typed domain events (`DomainEvent` in `project/events.py:151–275`) are emitted outside locks via
`ProjectTx.dispatch_committed_events`:

- `TaskUpsertedEvent` — Task/claim/attempt/queue-control transitions
- `TaskCleanedEvent` — terminal Task cleanup and tombstoning
- `GroupUpdatedEvent` — Group dispatch, barrier, policy, and Worker Set transitions
- `DependencyGraphUpdatedEvent` — authoritative edge-graph mutations
- `GatherSlotUpdatedEvent` — Gather cell phase transitions (`IDLE`, `ARMING`, `ACTIVE`)
- `SubmissionCommittedEvent` — Submission manifest `COMMITTED` publication
- `ScopeCatalogChangedEvent` — derived scope catalog updates

Event requirements:

- events never override authoritative object truth
- `ProjectionSink` and `hints/activity.json` failures are logged without rolling back committed truth
- training metrics, checkpoints, and scientific progress are not scheduler events

Derived indexes and summaries:

- may lag truth
- are never used as the final claim or control authorization
- are rebuilt from Group, Task, Attempt, operation, and machine truth
- must not recreate intentionally deleted Task truth

## 19. Doctor Contract

Format-7 separates read-only diagnostics from mutating repair commands:

- `qexp doctor` — machine-local / Project diagnostic checks (read-only by default; Project-scoped
  `doctor --fix` repairs only its scoped issues)
- `qexp admin check --project PATH` — read-only integrity inspection across Project cells,
  obligations, and derived CoW projections (`projections/runner/audit.py`)
- `qexp admin repair` — explicit bounded repair of derived CoW projections and resumable
  obligations under `WorkBudget` (`FullAuditCoordinator`) without parking `groups/`; with
  `repair_ranks=True` (the default), it also monotonically widens authoritative rank bounds
  (`scheduling/rank-authority/`) under exclusive `SCHEMA(10, EX) -> RANK_AUTHORITY(65, EX)` locks
  when observed ranks exceed recorded bounds (`project/rank_authority.py:307–315`, never shrinking)
- `qexp admin unstick` — explicit guarded convergence for stuck ownership/control states
- `qexp agent diagnostics repair` — requires nonblocking `SCHEDULER_AUTHORITY(10)`, rejects a
  live agent, and removes local `diagnostics/telemetry.json` (`app/commands/admin_ops.py`)

Manual confirmation is required when a post-authorization process may still be alive on an
unreachable machine, when local process identity cannot be proven, or when retry could produce
duplicate external side effects.

## 20. Derived Ready & Observation Projections and Bounded Audit

Format-7 retires the pre-cutover `indexes/ready/group-members` projection, `group-ready-members`
schema upgrade, and `replaced-groups/` archive parking procedure. Ready candidate selection uses
the CoW `projections/ready/` index backed by `ScopeFence` and two-phase `CoverageProof`, and
history/status queries use the 16-shard CoW `projections/observation/` store (zero SQLite).

Queue inspection discovers owners from queued active rows in Observation View 3
while reading paused rows. Group names identify Group owners. For ungrouped work,
probe the displayed machines’ Ready scopes and the shared standalone scope.
Read Task details only during candidate inspection. For project-wide queries,
incomplete accounting of ungrouped rows across these pools precludes verified
coverage. Capture the Ready catalog before discovery,
capture owners and existing Gather scopes before closing Observation and
recheck Ready after inspection. An unreadable Gather slot yields `UNKNOWN`
and suppresses candidate classification on that machine.
Report incomplete coverage on any gap. Ready alone supplies candidate order.
Worker selection retains independent owner discovery so an unrelated dirty
Observation shard cannot block a clean scan. Verify catalog continuity across
discovery. Exhaustive diagnostics continue to include inactive owners.

End-to-end bounded Project inspection (`qexp admin check`) uses
`ProjectAuditEngine.verify_shared_integrity` (read-only), while repair (`qexp admin repair`) runs
through `FullAuditCoordinator` (`projections/runner/audit.py`). Both share the caller's
`WorkBudget` across audit phases as specified in
[qexp resumable maintenance](qexp_maintenance.md), without ever parking or replacing authoritative
`groups/` truth.

### Maintenance Budget, CoW Resumability, and Retry Backoff

- **Shared `WorkBudget` delegation:** `WorkBudget.sub_budget()` (`kernel/budget.py`) preserves the
  parent ledger and deadline without resetting parent ceilings across `FullAuditCoordinator`,
  `repair_project()`, the 4-phase obligation runner (`projections/runner/engine.py`), ready stale-
  prefix compaction (requiring `rem_ops >= 2 * threshold + 2` and breaking on the first live entry
  to preserve prefix evidence), cleanup ack/waiver/CoW sweep, and resumable projection rebuilds
  (`DependencyIndex.rebuild_shard_step`, `ObservationIndex.rebuild_shard_step`,
  `ReadyIndex.rebuild_owner_step`).
- **Idempotent CoW directory-node resume:** On `AlreadyExistsError`,
  `CowCandidateBuilder._checkpoint_next_dir_node` (`projections/coverage/cow_pages.py`) supports
  both small-to-large and large-to-small `checkpoint_refs` resumes via budgeted read-back,
  verifying `incarnation`, `dir_rev`, `dir_index`, exact prefix/bounds, and `entry_count`
  (failing closed with `cow_candidate_artifact_mismatch` on directory-node prefix/bounds/count
  mismatches, and `corrupt_cow_candidate_page` on candidate-page identity mismatches during
  large-to-small read-back). `CowPageStore` performs budgeted collision checks on writes.
- **Unified shared retry backoff:** `projections/runner/engine.py` computes shared retry delays as
  `base = min(60.0, 1.0 * (2 ** k))` where `k = max(0, retry_count)`, with deterministic SHA-256
  jitter in `[0.8 * base, base]` keyed on `(obligation_id, progress_rev)` so independent machines
  compute equal delays for equal inputs (identical `due_at` also requires identical `now_dt`).
  Retry counters reset on `ProgressScope.SHARED` / `OBLIGATION_COMPLETE`, and unconditionally on
  terminal settlement (including `INTERVENTION` with `ProgressScope.NONE`).
  Machine-local wait scopes stay in `LocalEligibilityStore` (`PEER_LOCAL = 15.0s`,
  `LOCAL_BLOCKER = 5.0s`) under `LocalMaintenanceEligibilityLockRank.MAINTENANCE_LOCAL_ELIGIBILITY`
  (`80`).

## 21. Crash-Window Matrix

| ID | Crash window | Required state after convergence |
| :--- | :--- | :--- |
| CW-01 | Before SubmissionManifest creation | No operation or Task exists |
| CW-02 | Plan pages written before manifest `PREPARED` | Unreferenced plan pages have no visibility; no Task is claimable |
| CW-03 | Manifest `PREPARED` before `COMMITTED` | Continuation resumes idempotently or aborts with a cleanup obligation |
| CW-04 | Group `pending_submission` set before manifest commit | Pending changes are invisible until commit and reconciled on continuation/abort |
| CW-05 | Local responsibility reserved before `CommitClaim` | Ambiguous send retains responsibility until `ReconcileTx` proves commit or non-commit |
| CW-06 | `CommitClaim` commits (single co-located Task CAS) | `active_claim` and live Attempt are visible atomically; no split-record window |
| CW-07 | Claim committed before `AuthorizeLaunch` | Pause/cancel may win; no process exists without `AuthorizeLaunch` |
| CW-08 | `AuthorizeLaunch` commits before process creation | `holder_bound` Attempt stays supervised conservatively; spawn failure becomes failed |
| CW-09 | Process starts before `SyncRunningAttempt` | Local `evidence/<project_id>/<attempt_id>/` and token reconcile the same Attempt |
| CW-10 | Process exits before `CommitTerminalAttempt` | Owning agent republishes terminal result and archive idempotently |
| CW-11 | `bounded_lease` expires before `AuthorizeLaunch` | Claim is archived and Task returns to `queued` (or `cancelled`) |
| CW-12 | Old deadline elapses after `AuthorizeLaunch` | Same `holder_bound` Attempt and responsibility remain; no signal or replacement |
| CW-13 | Owning machine restarts with active `holder_bound` owner | Supervision resumes for the same Attempt and token |
| CW-14 | Old machine returns after explicit supersession | Stale fencing writes are rejected; detached execution settles historically without implicit kill |
| CW-15 | Worker removal races with submission or claim | `GROUP(40)` yields one order; removal cannot strand queued work |
| CW-16 | Pause/cancel races with launch | Exactly one `GROUP(40)` order wins and defines running semantics |
| CW-17 | Terminating cancellation races with drain/remove | `GROUP(40) -> TASK(50)` yields one result and converges via obligation acknowledgements |
| CW-18 | CLI restarts while Group cancellation waits for acknowledgements | Durable obligation resumes with the same barrier watermark and cursor |
| CW-19 | Schema/rank-authority mutation races a Task or Group writer | `SCHEMA(10, EX)` waits for `SCHEMA(10, SH)` writers |
| CW-20 | Enable/disable fails before registry replace | Exact old registry authority remains; inventory is unchanged and the result is `not_committed` only with positive pre-replace proof |
| CW-21 | Enable/disable fails during or after registry replace | Registry is old or new but never torn; uncertain durability reports `outcome_unknown` (`registry_outcome_unknown`) and inventory never decides authority |
| CW-22 | Registry commits before inventory mirror | New registry value is effective; result is partial, and fresh reconciliation repairs inventory without reverting registry |
| CW-23 | Reconciliation races newer enablement or replacement generation | Fresh registry identity/revision wins; stale work cannot modify the successor binding or replay an old desired value |
| CW-24 | Agent stops after QXP2 request submission before response | Pool fencing and `ReconcileTx` reconcile exact transaction state without unbounded duplicate execution |
| CW-25 | Worker slot blocks or exits during a shared mutation | Responsibility stays retained; shared transaction decision records determine commit outcome |
| CW-26 | Worker result arrives after epoch change | Stale epoch results are rejected fail-closed; possible shared effects remain recoverable via `ReconcileTx` |
| CW-27 | Executor epoch is fenced while a worker is blocked | No later independent mutation passes `epoch.json` or binding authority guard; process evidence is retained until PID/start-time absence is verified (epoch fencing is distinct from verified worker reclamation) |

## 22. Verification Requirements

The project verifies its coordination protocol on one development machine using independent
processes with isolated local runtime resources and one shared POSIX project root. Cross-host
shared filesystems (NFS, Lustre) can be diagnosed with the optional Class A two-endpoint probe
(`project/mount-qualification.json`).

The runtime implementation must pass tests demonstrating:

- exclusive Task claims across separate local processes via single co-located `TaskAggregate` CAS
- pause and cancellation linearize against `AuthorizeLaunch`
- stale fencing tokens cannot mutate Task or archived Attempt truth
- every GPU/CPU acquisition failure window converges without responsibility leakage
- cross-machine idempotent retry reuses the persisted submission plan and `allocated_rank_range`
- explicit `--group` overrides manifest `group.name`, while omission of both remains ungrouped
- uncommitted `PREPARED` submission Tasks are never claimable
- Worker Set drain and removal cannot strand queued Tasks (structural `post_transition_eligibility`)
- pre-launch `bounded_lease` expiry requeues safely; `holder_bound` Attempts never expire or
  receive automatic successors
- ordinary retry accepts only `failed` Tasks with no active ownership; non-failed Tasks fail with
  `task_not_retryable`
- exact `--supersede-attempt` records an idempotent detached transition, warns of duplicate
  execution, and never signals the old process
- Group cancellation obligations and acknowledgements survive process restart
- on-demand idle exit does not abandon processes, responsibilities, or pending obligations
- daemon background startup preserves daemon mode
- unsupported pre-Format-7 roots fail closed before mutation (L3 clean break)
- CoW Ready, Dependency, and Observation projections rebuild without altering authoritative truth
- one or two hung QXP2 worker slots do not starve a healthy peer slot (`supported_hang_limit = 2`),
  and a healthy peer binding completes primary claim/admission and applied pre-launch renewal
  within its qualification bound while sibling workers remain blocked
- malformed or oversized QXP2 frames (`> 256 KiB`) fail closed; stale epochs cannot grant authority

## 23. Explicit Non-Goals

- backward compatibility with Batch-era `.qexp` data
- a public Batch truth object
- daily CLI resource trees for Attempt or Submission Operation
- central scheduler or coordinator service
- remote SSH or remote agent wake-up
- physical GPU utilization scheduling outside qexp reservations
- automatic replacement after ambiguous machine loss
- source snapshotting or Git revision enforcement
- workflow DAGs, priorities, quotas, or preemption
- hostile multi-tenant isolation
- scientific metric, artifact, or checkpoint management

## Live-progress selection and Group policy

Group live-progress policy is stored on the Group's `GroupObservationPolicy` (`project/group_cell.py`,
writer values `live_progress_mode in {"off", "on"}`, defaulting to `"off"` /
`effective_live_progress = false` for new and unconfigured Groups; persisted legacy values `"auto"`
and `"disabled"` are preserved by the reader and both evaluate to effective `false`).
`qexp group set <NAME> --live-progress` sets `"on"` and `--no-live-progress` sets `"off"`.

Per-Task `live_progress` follows strict precedence
(`invocation > task > manifest defaults > Group default > false`). Explicit submission choices
(`--live-progress` / `--no-live-progress`, Task-level, or manifest defaults) become durable in the
`PREPARED` submission pages/manifest; for inheriting grouped Tasks, continuation reads the Group's
authoritative `GroupObservationPolicy.effective_live_progress` under `Shared rank GROUP` (`40`),
freezes it on `Group.pending_submission`, and persists `resolved_group_live_progress` on the
`COMMITTED` `SubmissionManifest` so materialization, finalizer recovery, and retries produce the
exact same frozen `TaskAggregate.live_progress` boolean (defaulting to `false` for ungrouped Tasks;
`TaskSpec.live_progress` records the optional `bool | null` submission intent and remains `null`
when inheriting from the Group).
At launch time, `entry/runner.py` validates `<shared-root>/project/progress-policy.json` (default
`DEFAULT_PROGRESS_INTERVAL_SECONDS = 30.0` across Project config, App policy, and SDK fallback) and
the local `<MachineRuntime>/evidence/` directory:

- On valid enabled policy, the runner injects `QEXP_PROGRESS_PATH`
  (`<MachineRuntime>/evidence/<project_id>/<attempt_id>/progress.json`),
  `QEXP_PROGRESS_INTERVAL_SECONDS`, and `QEXP_PROGRESS_DETAIL` (`"1"` if the Task's frozen
  `live_progress` is true, else `"0"`), stripping any inherited `QEXP_PROGRESS_*` vars.
- On disabled policy, policy read timeout/malformed JSON, or unsafe/symlinked local `evidence/`
  path, launch **fails closed with no progress mailbox** (omitting `QEXP_PROGRESS_PATH`) while
  allowing the Attempt itself to launch normally. See [qexp_live_progress.md](qexp_live_progress.md).

## Task observation publication and bounded Format-7 Observation (Pure Shared-FS CoW, Zero SQLite)

Task cells remain authoritative. `indexes/observation/shards/<00..0f>/` (`projections/observation/`)
stores a pure shared-FS CoW projection behind `ScopeFence` CAS with **zero SQLite**
(`LocalObservationCache` and Local Lock Rank `90` are deleted). All read-only query paths run
strictly read-only (`storage.read_only_guard(process_wide=True)` and `chmod 0555` safe) with zero
lock creation or local cache writes.

### 6-view CoW layout (`obs:00..0f`, `obs_layout_version = 1`)

Every shard `obs:<00..0f>` packs six strictly non-overlapping key-prefixed CoW views inside one
`CowPageStore` manifest (capped at `COW_MANIFEST_MAX_BYTES = 65_536`, promoting transparently to
2-level `page_dir_refs`; page cap `49_152 B`):

| Tag | View | Sort Key | Payload & Purpose |
| :---: | --- | --- | --- |
| `"0"` | `primary` | `("0", task_id)` | Full `ObservationRow`; unfiltered `list_tasks`, `TaskId` prefix scan, batched hydration |
| `"1"` | `by_group` | `("1", group_name, task_id)` | Compact `GroupMemberRow` (stable key across phase transitions); 16-stream Group wait (`M1-a`), `group_ops`, `show_group`, `_group_settled`, `list_tasks(group=G)` |
| `"2"` | `by_history` | `("2", terminal_phase, inv_utc_us, task_id)` | Compact `HistoryIndexRow` (terminal-only, `dt.toordinal()` inverted UTC microseconds); unified resumable `list_history` & dashboard recent terminal/failed samples |
| `"3"` | `by_active` | `("3", active_bucket, task_id)` | Compact `ActiveIndexRow` (active-only); `query_paused_queued`, active `list_tasks`, dashboard `active_sample` (zero terminal reads) |
| `"4"` | `by_name` | `("4", name, task_id)` | Compact `{"name", "task_id"}`; `lookup_prefix` & `list_tasks(name=...)` (zero writes on phase transitions) |
| `"5"` | `deletion_floors` | `("5", task_id)` | Compact `{"task_id", "rev", "tombstone_bit"}` (0 pages in steady state); finite 2-level resurrection guard while pending intents exist, failing closed with `PROJECTION_CAPACITY_EXCEEDED` at manifest cap |

### Coverage, `ObservationCursor`, `WorkBudget`, and `ScopeFence` compaction

- **Two-phase `CoverageProof` & `WorkBudget`:** Queries verify clean two-phase `CoverageProof` over
  the 16 `obs:00..0f` fences under unified `_BudgetedIo` admission (`phase2_hold` reserved before
  data reads; `VersionedCasCell.read_latest` admits every CAS attempt and 16-entry `scandir` batch
  with zero `storage -> kernel` imports). Budget exhaustion emits verified short/sparse pages when
  forward progress was made (`stop_reason="budget_exhausted"`, safe `scan_watermark` never skipping
  buffered matches) or fails closed `INCOMPLETE` (`BUDGET_EXHAUSTED`) with `0` progress.
- **`ObservationCursor` & live `total_matched`:** `OBSERVATION_CURSOR_SCHEMA_VERSION = 1` binds filters,
  `candidate_limit`, and `emitted_count`. Multi-page residual-filtered continuations keep
  `total_matched = None`; CLI JSON surfaces `stop_reason` (`exhausted`, `page_full`,
  `budget_exhausted`, `candidate_limit`).
- **Tombstone-aware rebuild & View `"5"` floor carryover:** `rebuild_shard` inspects pending intents and
  tombstones, carries validated View `"5"` deletion floors for remaining pending intents (including
  coalesced `entity_kind="gather"` intents), and prunes unrelated historical floors.
  `check_health_readonly` verifies exact key-and-payload equality of Views `"1".."4"` against View `"0"`.
- **Maintenance-only fence compaction:** `ScopeFenceStore._publish` never calls `cell.compact()`.
  Fence compaction runs exclusively on maintenance paths (automatic bounded nonblocking background
  compaction during `ADVANCE_OBLIGATION_STEP` turns, `qexp admin repair` full-scope audit
  compaction, and `closed_gc` `compact_cells`), triggering when `head_rev > 128` (independent of
  retained version count) with bounded batched deletion per slice (temporary excess is possible
  between maintenance turns; cross-worker background sweep convergence requires a writable
  `runtime_root` local cursor directory, falling back to per-worker in-memory rotation otherwise;
  see [qexp_maintenance.md](qexp_maintenance.md)).
- **Paginated Group wait (`#3 ObserveScopeState`):** Timed isolated `qexp wait --group G` uses
  single-page-per-RPC paginated `#3 ObserveScopeState` (up to 512 `ObservedTaskState` entries per
  reply, well inside the 128 KiB payload / 256 KiB frame cap), pinning exact
  `CoverageProof.proof_digest` across all pages of a sweep so Groups `> 200` tasks complete cleanly.

### Dashboard counts and phase recency

Each Task stores `phase_changed_at` as a UTC timestamp. `dashboard_summary(group=None)` reads
exact phase counts directly from the 16 shard manifests (zero data pages when all limits are `0`),
exact `active_sample` from View `"3"`, and recent failed/terminal samples from View `"2"`, batch-
hydrating only final selected rows from View `"0"`. `dashboard_summary(group=G)` scans only `G`'s
compact range in View `"1"`.

## Scoped progress v3 and bounded list observations

Progress uses wire `protocol_version = 3` JSON via `QEXP_PROGRESS_PATH`
(`<MachineRuntime>/evidence/<project_id>/<attempt_id>/progress.json`), shared snapshots at
`<shared-root>/progress-v3/<task>/<attempt>.json` (under `Shared rank PROGRESS_PROJECTION = 75`),
and submission-frozen `QEXP_PROGRESS_DETAIL` (`"1"` / `"0"`). `PublishProgressRequestPayload`
(`isolation/contracts.py`) includes an optional additive agent-side UTC `observed_at` timestamp (omitted when
`None`). `publish_v3_snapshot` (`app/progress/projector.py`) validates live shared registration
eligibility under the `SCHEMA(10, SH) -> MACHINE(67, SH) -> PROGRESS_PROJECTION(75, EX)` fence via
`RegistrationStore.verify_and_hold_eligible_registration_shared` (rejecting mismatches or
superseded generations with `registration_runtime_mismatch` / `registration_<status>` such as
`registration_superseded`). Snapshot records (`app/progress/reader.py:34–52`) contain
`protocol_version`, `schema_version`, `task_id`, `attempt_id`, `attempt_number`, `fencing_token`,
`registration_generation`, `machine_name`, `producer_context_id`, `progress_seq`,
`source_update_id`, `payload_digest`, `reported_at`, `advanced_at`, and `progress` (no launch or
process identity). `publish_v3_snapshot` is a per-call publisher holding registration eligibility
through the write (eliminating any registration check-to-write race). Payload keys are `protocol_version`, `update_id`, `activity`, `overall`, `metrics`, and
`completeness`, with optional `local_seq` on the general wire-v3 codec / shared snapshots
(`app/progress/reader.py`), while the producer mailbox (`agent/progress_mailbox.py`) requires a
strictly advancing integer `local_seq` (`0 <= local_seq < 1,000,000,000`). Mailbox reads/writes
enforce a strict `8 KiB` (`8_192`)
mailbox read/write ceiling (`MAX_PAYLOAD_V3_BYTES` / `PROGRESS_MAILBOX_SDK_MAX_BYTES`),
`16 KiB` (`16_384`) shared snapshot ceiling, and `32` metrics cap.
Readers enforce **Accepted Push > On-Demand Pull
(`<= 64 KiB` symlink-safe log tail) > No report yet** without mixing sources. See
[qexp_live_progress.md](qexp_live_progress.md) for the complete SDK and viewer contract.

## Machine Idle Job ownership and admission

Idle Job uses machine-local `idle-job/config.json` (flat schema v2 config,
`machine/idle_config.py`), updated under `CONFIG(20)`.
Global agent-mode changes use the same guard and reject on-demand mode while
Idle Job is enabled.

`idle-job/status.json` uses a v2 outer envelope carrying the inner v1 `idle_job_status`
member. An optional sibling, `idle_job_demand_detail`, is published atomically
with that member within the existing 65,536-byte limit. It contains `code`,
`agent_instance_id`, UTC `observed_at`, nullable `since`, nullable `project_count`,
and `projects` (at most three samples). Each sample has `project_id`, `migration`,
`phase`, `state`, `last_progress_at`, and `detail_command`; unavailable details are
null. This is additive, permanent optional diagnostic support, not a temporary
format adapter. Existing readers select the inner v1 status member; new readers accept
v2 envelopes containing the inner v1 status without optional diagnostics. Invalid or unencodable optional detail cannot invalidate or
prevent publication of base status.

Current supervision (`agent/idle_controller.py`, `execution/idle_guardian.py`,
`machine/capacity.py`) uses local observations only:

- `<MachineRuntime>/preemptible-lease.json` (`machine/paths.py:385–386`, `machine/capacity.py`)
  is the single-file Option C Idle Job lease serialized under `LOCAL_ADMISSION(40)` across
  `PREPARING`, `ARMED`, `RUNNING`, and `STOPPING` states; unknown or malformed lease state blocks
  admission and replacement fail-closed
- per-instance exit receipts live under `idle-job/instances/<id>/exit-receipt.json`
- **Idle-delay qualification & interval reset:** Starting an idle instance requires `daemon` mode,
  enabled config, no backoff or blocked/unknown retry state, `training_signal == "quiet"`, and a
  valid known GPU probe sustained for `idle_delay_seconds`, plus `admission_allowed` at launch
  (`IdleController.tick` and `_try_begin` in `agent/idle_controller.py`). If `admission_allowed` is
  temporarily false, the controller transitions to `waiting` (`preparing`) *without* resetting the
  active idle interval. Any disqualifying transition (`config_disabled`, `backoff`, `busy`,
  `unknown_demand`, `gpu_policy_unknown`) clears the active idle interval and records reset evidence
  (`check`, `elapsed_seconds`, `reset_at`) in `idle_job_interval_detail`; supervisor stops similarly
  record stop evidence
- **Preemption before training admission:** Both CPU and GPU admission acquire
  `LOCAL_ADMISSION(40)`. If an active `preemptible-lease.json` exists, admission bumps
  `demand_revision`, transitions the lease to `STOPPING`, and returns `WaitingForIdleExit` —
  training admission is **never** granted until the Idle Job lease is released
  (`machine/capacity.py:2088–2120`)
- local uncertainty, unreadable config/lease state, or pending stop/cleanup blocks new idle work
  fail-closed
- `idle_job_demand_detail` and `idle_job_interval_detail` remain optional additive diagnostics
  within the status envelope size limit
- agent stop enforces the configured Idle Job grace and bounded cleanup allowance and reconciles
  retained ownership after agent exit

## Retired generation scheduling readiness

Retired-generation detection distinguishes a retired registration generation from a stale
process fence and transient I/O using current executor and binding evidence. Independent bounded
binding checks continue while retries of the terminal operation cease; expired evidence yields
`unknown`. Only verified current-generation recovery clears the incident.

Recovery compares the preview identity and configuration under the registration mutation boundary
(`machine/recovery.py`, retaining v2 registry — no registry v3 upgrade).
Persist the operation identifier and selected successor before mutation. Reconcile interrupted
writes against exact identities, preserving retirement evidence and later administrative decisions.
The disabled successor carries a durable enable guard through offline precheck and confirmation.
Rebind confirmation publishes and verifies the shared successor registration—fenced on the exact
retired predecessor generation—before confirming local enablement.
The first enable and its confirmation must commit together. Runtime startup remains independently
retryable and does not participate in the enable transaction.

## Shared Attempt log references

Pre-Format-7 bridge rollout and pinned registration protocols are retired; see
[qexp_upgrade_guide.md](qexp_upgrade_guide.md) for historical cutover notes.

A standard shared reference denotes `logs/<task-id>/<attempt-id>.log` in the Project
(`project/layout.py`). An Attempt that reached process creation requires a regular shared file even
when its references are empty. A custom reference or symlink blocks completion.

## Retired cutover procedures

Timeout-evidence discard (`1.4.0`) and offline compact Task ID cutover (`QQTOOLS-COMPAT-0029`)
are retired pre-Format-7 history; see
[qexp_upgrade_guide.md](qexp_upgrade_guide.md#retired-140-offline-task-id-migration-qqtools-compat-0029).
Current Task `gpu`/`cpu` lane requirements live in §8.3 and current compact Task ID generation
rules live in §8.5.

## Explicit retirement of a peer generation

Peer retirement (`project/registration.py`, `project/cleanup.py`) inventories Task and Attempt
ownership before acquiring `REGISTRATIONS(66) -> MACHINE(67)`. Under those locks it verifies
Project identity, local binding, expired generation, clock skew allowance, and absence of an
active `registration-reservations/` entry. An incomplete inventory or changed preview prevents
publication.

The registration CAS cell records `status = "retired"`, `retired_at`, and `retirement_reason`.
Recovery participant admission omits this generation; ordinary renewal and reactivation cannot
restore it. Fresh enrollment allocates a new generation, whereas recovery with a surviving local
binding whose generation was retired requires explicit adoption
(`qexp project register PATH --adopt-existing`) to select a new generation.

Local machine rename rewrites local configuration after checking local registry conflicts and does
not automatically supersede shared registrations. Because retirement establishes zero unresolved
shared Task or Attempt ownership (and durable shared supersession records `status = "superseded"`),
terminal Task cleanup waives `retired` and `superseded` peers only when durable shared retirement or
supersession evidence exists inside the registration lock fence.

### Project maintenance drain and local lock diagnostics

A disabled binding with owned local responsibilities or evidence is `draining`
(`app/commands/setup_lifecycle.py`, `machine/responsibilities.py`). The `qexp project drain` CLI
requires admission to be disabled first (`require_disabled=True`), sweeps remaining local entries
within its deadline, and exits `0` (`drained`), `2` (`partial` or `timed_out`), or `1` (enabled
admission or other command failure). Automatic disabling (`require_disabled=False`) is an internal
API default only, not the CLI contract. Unreadable evidence never proves absence or authorizes
cleanup.

### Persistent Project I/O workers (`QXP2` `AF_UNIX SOCK_STREAM`)

The agent maintains up to four isolated worker slots (`isolation/pool.py`, `entry/worker.py`) over
`AF_UNIX SOCK_STREAM` using the length-prefixed `QXP2` frame protocol (`isolation/codec.py`,
`256 KiB` global frame cap, `64 KiB` / `128 KiB` per-operation payload caps). Every operation is
governed by an explicit `OperationContract` (`isolation/contracts.py`) specifying `EffectModel`,
`BindingPolicy`, and `required_capabilities`, with allowed delegator rules enforced per operation in
`_validate_operation_rules()`. Workers enforce both executor epoch fencing
(`isolation/epoch.json`) and `StorageBindingAuthorityGuard` (`projects-registry.json` decoded with
pure `storage` + `kernel` so `entry/worker.py` never imports `machine/`; its only `app/` imports are
the two allowlisted advisory publishers `app.notifications.delivery` and `app.progress.projector`
documented in `qexp-architecture.md` / `ADR 0013`), sharing `dispatch_handler_fenced()` with the
test-only `InProcessProjectPort` under `tests/helpers/qexp/`.
Failures close the worker channel and trigger deterministic process reclamation without leaking
authority to stale epochs.
