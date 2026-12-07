---
doc_type: spec
status: active
updated_at: 2026-12-07
archived_at:
---

# qexp Upgrade and Ready-Index Recovery Guide

This guide is for an existing qexp project rooted at `PROJECT_ROOT` (for example,
`/mnt/share/myproject/.qexp`). Run commands with its explicit Project path.

Before upgrading any existing installation to 1.4.0, complete the released
1.3.35 bridge on every participating machine and verify each Project. Follow
the [historical migration support matrix](#historical-migration-support-matrix).
Fresh installations can initialize a Project directly on 1.4.0.

Projects created with 1.3.35 start with a verified empty Attempt log inventory.
Existing Projects acquire the writer fence and verify their historical Attempts
through the upgrade coordinator.

## Offline Task ID migration in 1.4.0

After the 1.3.35 bridge completes, disable or unregister the target Project on
each online bound machine and drain its Tasks, claims, reservations and active operations.
Complete or cancel pending machine registration replacements on the bridge.
A reservation for any requested machine name blocks cutover.
Fence offline machines from the storage before applying the cutover. An offline
eligible registration must already carry recovery preparation. A retired peer
with complete retirement credentials can remain offline throughout.
At the storage layer give the migration process exclusive write access to that
Project. Keep that restriction in place across crashes and restarts. Other
Projects can continue serving work.

Run the following with the 1.4.0 installation. The first command inspects the
Project. The second confirms the drain and storage restriction and applies the
cutover. After interruption, repeat the second command with the same Project.

```sh
python -m qqtools.plugins.qexp.task_id_migration --project PATH --dry-run
python -m qqtools.plugins.qexp.task_id_migration --project PATH --exclusive-storage --machines-drained
```

Dry-run and apply check the required Project directories. When the cutover retains
the ready index, its state record must already declare the ready-v2 writer floor.
Resolve a reported layout or writer-floor mismatch on the bridge before retrying.

Before installing the Task ID migration fence, dry-run and apply validate stored Submission
Task observation settings against the ordered Task IDs. Errors identify the source record.

Dry-run and apply check the progress snapshots of Tasks that need renaming before
installing the migration fence. If either reports an invalid snapshot, correct the
reported file and repeat the dry-run. A historical orphaned Attempt can migrate
after retry has fenced its ownership. An unresolved orphan still blocks cutover.

After completion, restore storage access and register or enable the Project on
upgraded machines. Look up renamed Tasks in
`.qexp/upgrades/task-id-v140/rename_map.json`. Existing compact IDs retain
their values. Each renamed Task with an empty name acquires its old ID as its
name. Update external scripts holding IDs. Submitting again with an old
idempotency key creates new work. A machine's stale `@last` refreshes on its
next submission.

The cutover also backfills missing Task phase-change times from the last update
(or creation time) and rebuilds the dashboard projection. A Project that already
completed the compact-ID cutover uses the same command and offline prerequisites.
This observation-only upgrade retains its Task IDs, rename map, Submission
Operations and idempotency keys. A Project with both projections already active
under schema 6 still needs the format cutover. Dry-run and apply verify the
retained dashboard counts and per-phase entries against Task records. If
verification fails, restore a consistent Project backup before retrying.

The cutover requires recovery preparation for every eligible registration,
including offline peers. Retired peers keep their retirement credentials.
The migrator records verified registrations in the Project journal before
converting them to version 1 with a boolean `recovery_prepared`. It invalidates
older cached Idle Job decisions when required, then commits schema 7 in
`schema/version.json`. Individual Task, Attempt and Group records keep schema 6.
After a crash, keep exclusive access and repeat the command to reconcile the
journal and remove obsolete bridge files. A repeated run reports `current`
after cleanup. The cutover writes only to the selected Project. MachineRuntime
files retain their bridge format, including on offline machines.

## Machine-local diagnostic history upgrade in 1.3.35

Before installing 1.4.0 on a machine with an existing scheduler history index,
complete the following procedure on 1.3.35 and verify the layout version below.

Upgrade qqtools on one machine and run `qexp agent restart` there. Restart
stops the previous local agent before starting the patched agent. Continue to
the next machine as soon as restart succeeds. Each agent packs only its own
MachineRuntime history, so other machines can continue running 1.3.34 and
using the same shared Project while the rollout proceeds.

Use the upgraded CLI for diagnostics against a converted MachineRuntime. An
older history reader targeting that same runtime can report `store_corrupt`
when continuing a page inside a packed segment.

After local startup recovery, background maintenance packs
existing history in bounded transactions, including the partial final window.
Each batch releases the writer lock. Interruptions resume from the pending
record or the last committed index. Read `layout_version` in the machine's
`diagnostics/scheduler-v1/history/index.json` to verify completion: it is
`2` after the last eligible run is packed. New stores start at version 2.
Space pressure or lock contention can defer completion until a later turn.

## Release 1.3.30 from 1.3.29

Upgrade the package and restart each machine's agent. Running Attempts retain
their identity. Use `qexp admin upgrade status --format json` to check each
registered Project, including Projects that were offline during the rollout.
Resolve inaccessible roots and reported blockers while 1.3.30 is installed.
Agent readiness alone does not establish that every Project has finished migration.

New dependency declarations and edits require the Project's `task-dependencies-v2`
activation. Retry after the reverse-dependency projection finishes building.
Submissions that create a Group or add Workers require the Group publication
capability before the operation is persisted. Existing durable submissions
retain their recovery path. Group discovery continues through bootstrap. An
installed Group-service capability with a missing activation record requires
repair and cannot authorize a return to historical Group scanning.

Full-audit descriptors use schema v2 and deadline scans write v3 cursors.
The 1.3.30 reader can still convert Stage 1 audit descriptors and restart
obsolete scan cursors. Inspect any reported audit intervention before using
`admin repair --retry-intervention`. Historical ownership, termination decisions,
and registration conversion remain available throughout this release.

## Registration replacement upgrade (target 1.3.28)

This one-time upgrade from 1.3.27 requires coordinated downtime, explicitly
approved by the owner. Complete each stage across the fleet before the next:

1. Stop training and all old qexp processes, including agents, standalone CLI and
   recovery commands, and residual Project I/O workers. Prevent old processes
   from restarting. `qexp agent stop` alone is not proof that all writers exited.
2. Upgrade qqtools on every participating machine. Do not start any agent until
   all package upgrades are complete. Old executables must never write converted
   Project state afterward.
3. Run `qexp agent start` on each machine. Starts need not be simultaneous.
   Registered Project conversion runs automatically; no per-Project activation
   or manual metadata edit is required.

Use `qexp admin upgrade status --format json` for optional progress inspection.
Inaccessible registered roots remain pending. Preserve unfinished registration
journals and recovery evidence; stopped processes do not make those records
disposable. Unknown or malformed records require diagnosis. The conversion
preserves runtime IDs, names, generations, enablement and historical attribution.
Starting in 1.3.29, registration writes require the version-3 replacement protocol.
The converter can still read version-1 and version-2 registrations and publishes them as version 3.
The source artifact is `qqtools-1.3.27-py3-none-any.whl`, SHA256
`1c996115980d188858f87766455166059210f0ee51be5fb5e8d07481dcc1e4e7`.

Conversion processes at most one registration per slice with budgets of 32 metadata
operations and 512 KiB of JSON I/O. Directory enumeration is capped at 4,096
machine entries; only the selected entry receives a metadata check. The configured
post-start slice budget is 1 second, excluding operator-controlled downtime.
A Linux `/tmp` qualification with real file and directory synchronization on
2026-11-02 measured a maximum of 0.013 seconds across seven slices for one source
registration. This is local evidence, not a latency guarantee for remote storage.

A separate source-wheel lifecycle qualification started and stopped 1.3.27,
retained version-1/version-2 registrations and an unfinished registration journal,
then started the target checkout against that stopped runtime. Both shared
Projects activated in 21.245 seconds with runtime and registration generations
preserved; the local registry converted to version 2. Integration coverage also
waits for the migration journal to finish and exercises staggered coordinators.
These measurements describe the qualified local filesystem and do not bound
fleet downtime or remote-storage recovery.

After activation, change one Project's local registration with:

```bash
qexp project register /path/to/project --machine g2 --replace-current
```

The requested name is reserved before admission under the old name is disabled.
Running work continues under the old name. A pending result returns exit 0;
rerun the same command after the listed obligations finish. Before old retirement
commits, cancel with:

```bash
qexp project register /path/to/project --cancel-replacement
```

Cancellation restores the original enabled/disabled state. After retirement
commits, follow the exact resume command instead. `qexp project list` exposes the
pending transaction. Do not delete its journal or reservation.

Replacement changes only this Project's registration. `qexp init` replaces the
machine runtime identity; `qexp agent name --set-to` changes the global default
for future default-source registrations; `--adopt-existing` takes over an
ineligible logical name through its separate confirmation and eligibility rules.
None is an interchangeable shortcut for replacement.

## Release 1.3.27

Release 1.3.27 introduces Project-wide Task dependencies behind the permanent
`task-dependencies-v2` capability. Upgrade the package and restart each
machine's global agent in turn:

```bash
python -m pip install --upgrade qqtools
qexp agent restart
qexp admin upgrade status --format json
```

Existing Projects retain `task-dependencies-v1` same-Group behavior until every
eligible registered writer reports the 1.3.27 floor. The coordinator then builds
and audits the reverse-dependency projection before atomically installing the v2
capability. Running Attempts continue; dependency mutation may wait while the
projection is building. A v1 process that returns after activation is rejected
on Project open before mutation or scheduling.

`qexp admin upgrade status` reports participant-floor, projection-build, audit,
and activation blockers. If normal background progress stops, run the bounded
recovery command:

```bash
qexp admin upgrade advance --format json
```

Missing, damaged, stale, or under-repair projection coverage disables Task
cleanup, not Task truth, claim safety, or running work. Recovery rebuilds the
projection from canonical Tasks. Do not edit `schema/version.json`, projection
state, or reverse records. Activation is forward-only; rollback requires a
pre-activation Project snapshot and a compatible process set.

## Release 1.3.23

The supported released-source path for the new maintenance protocols is 1.3.22
to 1.3.23. Upgrade the package and restart each machine's global agent in turn:

```bash
python -m pip install --upgrade qqtools
qexp agent restart
qexp agent status --format json
```

Running training continues. The new agent reconstructs existing Attempt and
reservation evidence before new admission; restart success does not certify that
all background Project maintenance has completed. Project I/O isolation, binding
working sets, and scheduler diagnostics use the operational procedures below.
Explicit `admin repair` now performs a bounded slice: inspect `complete`,
`rerun_required`, and `next_action` before considering a repair finished.

For every current enabled Project binding, the replacement agent renews the existing
shared registration under its original generation and records the version of the
running qqtools package in `client_version`. This happens even when the eligibility
lease is not otherwise due. Writer-floor checks therefore observe the replacement
process after `qexp agent restart`; do not run `qexp project register` merely to
refresh a stale package version. A genuinely older active machine remains a blocker
until that machine is upgraded and restarted or its existing eligibility expires.

Group-service activation reads retained Submission Operations directly through
64 KiB and streams larger valid sources through durable, revision-bound
checkpoints. The boundary limits an individual read chunk; it is not a maximum
legal bulk Submission size. A 1.3.23 agent could apply the 16 KiB locator limit,
and a 1.3.24 agent could treat the 64 KiB direct-read boundary as a source-size
limit, leaving a valid bootstrap in `repair_required`. After installing a release
containing the corresponding correction and restarting the agent, ordinary
upgrade discovery verifies and retries those exact failures automatically. Do
not shrink or delete the Submission, edit the upgrade journal, or create a
Group-service repair plan for these cases. Unrelated path, type, JSON, identity,
or activation failures remain blocked for diagnosis.

Machine-level upgrade status reports `blocked` when any accessible Project is
repair-required, paused, migration-blocked, or admission-blocked. `waiting` is
reserved for healthy pending work that can run or await its next probe.

Compatibility items `QQTOOLS-COMPAT-0018`, `0019`, and `0020` first ship in 1.3.23.
Their `1.4.0-stage1` and `1.4.0-stage2` source labels refer only to earlier
unreleased development data formats; they are not prerequisite package releases
or intermediate upgrade steps. Use the 1.3.35 bridge to finish any outstanding historical full-audit work
before upgrading. 1.4.0 reads capture-bound full-audit descriptors and
schedules current work from its durable outbox.

Executor atomic-write temporaries are not committed request, process, result, or
resolution evidence. Read-only status ignores recognized, locally owned regular
temporaries. Reconciliation reclaims them under the same write lock used by all
executor publishers, preserving live writes and committed records. Malformed
formal evidence, unknown filenames, links, and foreign ownership still block
recovery; do not delete such records to make an executor healthy.

## Upgrade to machine setup and Project enrollment

Release 1.3.22 separates machine identity from shared Project creation and local enrollment. After
upgrading the package, restart the global agent once. The runtime imports version-1 registry
bindings into its Project pool without changing their effective names or shared registration
generations. Imported names have unresolved provenance; existing bindings continue operating, but
future re-enrollment requires one explicit decision per Project:

```bash
qexp project register /path/to/project --name-source default
qexp project register /path/to/aliased-project --name-source explicit
```

Inspect the result with `qexp project list`. Do not infer the source merely because a Project name
equals the current global agent name.

For a blank environment, create the machine identity, create or verify shared Project truth, enroll,
and start the agent as separate steps:

```bash
qexp init --machine gpu2 --agent-mode daemon
qexp project init /projects/example
qexp project register /projects/example
qexp agent start
```

For a copied image whose old runtime remains another environment's responsibility, explicitly
detach and then reconcile only the saved inventory:

```bash
qexp init --machine gpu3 --detach-old-runtime --yes
qexp project register --from-pool
qexp agent start
```

This is a fresh-start procedure, not an idempotent bootstrap: every successful `init` replaces the
runtime identity. Retry a failed register or start step without repeating init. Do not detach the
only recovery copy of unfinished work; ordinary initialization requires the original runtime to
finish terminal publication, claim archival, reservation release, and recovery cleanup first.

## Diagnose a damaged MachineRuntime identity

Run the read-only diagnostic on the machine that owns the runtime:

```bash
qexp admin check --identity --format json
```

Use `--machine-runtime-root PATH` when diagnosing a selected nondefault root. The
result shows that path, how it was selected, each identity evidence check, and a
next action. `healthy` has exit status 0 and covers identity only; Agent
configuration and readiness are outside its scope. `blocked` or `failed` has
exit status 1. A blocked result does not authorize `qexp init` as a recovery
shortcut: `init` creates a new identity. A pending replacement must resume its
recorded target through the existing `init` procedure. Automatic identity
restoration is unavailable, so the same command without `--dry-run` is a usage
error and changes nothing.

## Machine-rolling coordinator for supported future protocols

For a release covered by the machine-rolling coordinator contract, the normal operation on each
already registered machine is:

```bash
python -m pip install --upgrade qqtools
qexp agent restart
```

Restart success means that the old global-agent process stopped and its replacement started.
The result reports available Project readiness evidence. Use `qexp agent status` to check
later convergence. To inspect the machine registry's upgrade view, run:

```bash
qexp admin upgrade status --format json
```

Releases with agent exit diagnostics add only optional machine-local configuration and diagnostic
records; they do not change shared Project schemas or writer admission. Upgrade the package and
restart each machine agent so the new process adopts the configured rotation threshold. Existing
configuration without `log_max_bytes` reads as the 10 MiB default, and current writers preserve the
field on later name or residency-policy updates. Older packages ignore the diagnostic namespace;
downgrading loses diagnostic visibility and rotation behavior but does not reinterpret Project,
Attempt, claim, reservation, or runner truth. Mixed package and running-agent versions are therefore
supported only for the interval before the operator's normal machine-by-machine restart: status
shows the running instance's effective value separately from the newly configured value.

An exceptional recovery pass can advance every project visible in that machine registry while
training processes continue:

```bash
qexp admin upgrade advance --format json
```

The output records the discovery boundary and lists inaccessible or omitted roots. It must not be
interpreted as fleet-wide completeness. A project filter is available for diagnosis, but project
filters are not part of the normal rolling workflow.

### Read upgrade progress

The `Progress` column describes work on the shared Project, including metadata
for all participating machines. For an exact committed snapshot, output can show:

```text
Progress: submissions 183/237 (77.2%)
Submission 96522abab62647c1, 49152/71234 bytes
remaining stages: submission_control, group_control, cleanup, discovery_debt, stable_pass
scope: shared Project
```

The numerator counts fully processed sources in this scan epoch. Byte checkpoints
for one large Submission do not add extra sources. `Slices` counts bounded
coordinator invocations, including inventory and partial-source work. It is not a
record-completion count. Exact percentages describe the last committed snapshot;
status does not scan the directory to discover changes since that snapshot.

During inventory or source churn, a denominator may be unavailable:

```text
Progress: submissions 12 processed in scan 4; total pending
Progress: submissions scan restarted; completed count unavailable; recounting
```

A new epoch resets counts after directory changes or a cursor restart. Inventory
counts entries separately from completed work and cannot hold activation still
to finish a recount. Empty exact stages show `0/0` without a percentage. Missing
or invalid observations show `Progress: unavailable`; inspect the ordinary phase,
state, blockers and next action. This does not itself mean migration failed.

Two machines can invoke advance on the same Project. A losing invocation can
report:

```text
waiting for Project upgrade lock; another coordinator advanced shared Project work
```

The additional clause is past advancement observed between two comparable
snapshots. It does not identify the holder, its machine, or its current health.
Without comparable evidence the command reports `progress unconfirmed`. A schema
lock can instead belong to an ordinary Project writer and is reported as
`waiting for Project schema lock`. Neither lock miss claims an own advancement
delta. Repair-required, pause, validation failures, inaccessible storage and
admission blocking retain their ordinary next actions.

`progress.last_progress_at` records committed source/stage progress; inventory,
recounting and lock probes do not refresh it. The top-level timestamp remains
journal bookkeeping. Old progress alone does not prove a stall: compare later
observations after the declared probe window and inspect blockers. Do not edit
private progress fields or reset activation to obtain a percentage.

This is a permanent optional observation format. Upgrade and restart agents one
machine at a time as usual; older writers can make progress temporarily
unavailable by saving a newer journal revision. No fleet barrier or new migration
command is required.

When a project reports `paused`, `repair_required`, or `pause_pending`, do not edit shared JSON
files directly. Use the explicit project-scoped flow:

```bash
qexp admin upgrade pause --project PROJECT_ID --reason "describe the incident"
qexp admin upgrade status --project PROJECT_ID --format json
qexp admin upgrade plan --project PROJECT_ID --target MIGRATION_OR_PHASE --format json
qexp admin upgrade apply --project PROJECT_ID --repair-id REPAIR_ID --format json
qexp admin upgrade validate --project PROJECT_ID --repair-id REPAIR_ID --format json
qexp admin upgrade resume --project PROJECT_ID --format json
```

Repair plans must preserve revisions, evidence and a durable snapshot proof. Unsupported
authoritative corrections, stale plans, failed snapshots and validation failures remain blocked;
the coordinator does not release reservations or fabricate Task/Attempt completion.

The built-in `upgrade-journal-v1` migration publishes only coordinator-owned metadata under
`operations/upgrades/`. Its target is `metadata:upgrade-journal-v1`; it does not add fields to
`schema/version.json` or activate a new shared writer protocol. This keeps schema-6 roots readable
by strict 1.3.16 readers during a rolling deployment. Audit and activation verify the manifest
version, capability, source and target metadata protocol, and schema digest. A future migration
that changes a shared reader or writer contract must supply durable participant eligibility and
enforceable writer exclusion before activation; this metadata migration is not that proof.
The terminal manifest's schema digest covers the base schema and excludes only
the independently fenced `local-recovery-v1` required capability. Its
[admission protocol](qexp_local_responsibility.md#shared-admission-fence) waits for
the coordinator's existing work to complete before publishing that capability.
Audit evidence and repair plans still fingerprint the complete schema record;
changes after audit or repair planning remain invalid, including a capability
change outside the admission protocol. Unknown capabilities and changes to other
schema fields are not excluded from manifest drift detection.
Migration implementations must use the supplied upgrade storage facade for callback-owned JSON I/O;
it rejects reads and writes that exceed the declared slice byte budget before the operation proceeds.

The existing `admin migrate schema6` flow below is a historical drained transition and is not converted
to an online coordinator migration by this guide.

### Submission-owned Group publication in 1.3.22

`submission-group-publication-v1` protects Groups created inside Submission Operations. Upgrade the
package and restart the global agent on each registered machine, one machine at a time. Running
training continues. The agent advances the existing machine enrollment and Group-authority fence;
only after the project requires the new capability may a submission publish a provisional Group
carrying `creation_operation_id`. A 1.3.21 process then fails before project mutation instead of
reading that Group as an ordinary active Group.

Inspect rollout state with `qexp admin upgrade status --format json`. If normal enrollment cannot
finish, use `qexp admin upgrade advance --format json` from the machine scope and resolve every
reported inaccessible Project or participant. Do not remove `creation_operation_id`, edit the
required-capability set, or delete a provisional Group file manually. Same-key `qexp submit` retry
and `qexp admin repair --project PATH` own recovery. Submission-operation commit evidence must be retained for as
long as any Group refers to it.

## Do not treat every qqtools upgrade as an agent restart

### Scheduler diagnostics v1

The scheduler diagnostic store is a forward-only, machine-local derived format.
Upgrade the qqtools package and restart that machine's global agent:

```bash
python -m pip install --upgrade qqtools
qexp agent restart
qexp status
```

Run `qexp status` from the Project whose scheduling evidence you want to check.
The agent retires superseded findings in the background and retains their history.
When status reports a storage or ownership blocker, use the machine-scoped
`qexp agent diagnostics repair --dry-run` command it prints. The preview reports
whether apply is needed and supplies the machine-scoped apply command when
eligible. Apply reports the verified backup location and can run during training.

There is no Project schema migration, legacy-counter import, Task-history
backfill, dual write, or old-format adapter. Before the restarted writer produces
evidence, status and diagnostic commands report `coverage=unknown`; they do not
infer a healthy empty store. Existing `degraded_reasons` behavior remains
available through its established readers and is not copied into scheduler-v1.

Upgrade and restart machines one at a time. An older running process does not
produce scheduler-v1 evidence. Invoking an older writer, or downgrading a
MachineRuntime after the new writer has operated it, is unsupported. Rollback may
lose or stop updating the new diagnostic history, but it does not reinterpret or
change Project Task/Attempt truth, claims, reservations, scheduling authority, or
recovery authority. Do not copy `diagnostics/scheduler-v1` between machine
runtimes, edit its JSON to clear a scheduling blocker, or treat its loss as proof
that a fault resolved.

### Blocking Project I/O isolation

Project I/O isolation is an L1 machine-rolling change. Upgrade the package and restart one
Machine's global agent at a time; do not stop or drain running training:

```bash
python -m pip install --upgrade qqtools
qexp agent restart
qexp agent status --format json
```

The restarted agent reconstructs reservations and existing-Attempt supervision before new
admission. Old and new machines may operate against the same Projects during the rollout because
the executor adds no shared Project schema or writer capability. Its permanent atomic-JSON state is
machine-local under `project-io-executor-v1/`; old packages ignore it. There is no SQLite database,
Project migration, legacy reader, dual writer, or temporary compatibility shim.

If restart finds an interrupted registration CLI journal, recovery admission
automatically restores its captured shared records and local registry under the
existing machine exclusions, durably retires the journal, and reloads the registry
before continuing enrollment. A malformed journal or an uncertain partial replay
keeps that Machine fail-closed and visible as worker failure or ambiguity. Do not
delete `registration-transaction.json` or edit the registry to bypass recovery;
preserve both for exact replay and diagnosis.

Primary-demand scan and verification continuations are disposable controller
state. Restart obtains new proofs before admitting borrow work; ordinary ready
cursors and previously created reservations are not deleted or repurposed as
absence evidence. CPU and GPU reservations preserve `admission.admitted_as_borrow`
using the existing reservation record. This adds no shared migration or CLI
compatibility mode.

Borrow proof consumption may allocate one bounded local provisional offer before
the shared claim wins its fair request grant. If the agent restarts in that gap,
it releases only an exact offer with no request/process/result evidence; existing
or unreadable evidence still requires ordinary ambiguous-claim reconciliation.
Do not delete offers to make this recovery appear complete.

Submission-control repair now uses bounded isolated slices instead of a direct
shared-I/O maintenance thread. Its traversal continuation is disposable, while
source witnesses, parser checkpoints and proof receipts remain in the shared
Project. Restart resumes those proofs without a format migration or payload
copy into MachineRuntime.

Application progress keeps its existing shared and local formats. The restarted
agent may give one captured observation/publication pair two bounded background
opportunities, then requires another background family to run before repeating
that preference. This is disposable admission state: restart neither migrates
progress records nor treats the lost preference as publication evidence.

Retained recovery keeps its existing target capture, source hold and pending
backfill records. Source-hold publication/replay and pending source-record reads
use isolated transactions; local process capture consumes only exact retained
identities. A missing worker result after source retention is unknown until the
worker's exit is positively verified, after which exact hold replay recovers it.
Do not delete holds, regenerate a responsibility ledger or discard pending
capture batches to clear this state. These transactions introduce no shared
format migration and do not by themselves certify recovery readiness or source
release.

Retained evidence discovery resumes from a bounded directory cursor in the
existing machine-local capture-backfill checkpoint. It does not require a
source-format migration or a persistent worker. Discovery paths are journaled
before source record reads; restart replays pending identities before advancing
the cursor. A replaced source directory invalidates the advisory cursor and
requires rediscovery, not manual journal removal or assumed empty history.

Re-registration preserves the existing capture-generation journal and source
holds. The agent first isolates the source's generation-pending fence, applies
the local reset, isolates source normalization, then clears the local intent.
Each phase replays after interruption without advancing the census twice or
discarding captured responsibilities. Group namespace activation and source
retirement are independent transactions: active Group truth does not mean that
legacy source responsibilities have retired. Source hold removal requires the
existing exact local release receipt; missing or ambiguous executor results are
not permission to delete recovery files manually.

Progress v1/v2 retain their producer channels, local accepted observations and
shared snapshot formats. The agent samples locally and uses isolated shared
identity/publication transactions; cadence advances only after exact result
consumption. Restart conservatively restores cadence and preserves observation
timestamps. Existing training, producers and viewers need no migration. Do not
remove progress caches or executor records to clear an ambiguous publication.

Upgrade discovery and one-phase advancement now use the same four-slot Project
I/O executor as other shared services. The existing Project upgrade journal
remains the migration and replay authority. Machine-local pending, admission,
idle and retry summaries are disposable and rebuilt on restart; missing evidence
blocks that Project until observed rather than being treated as no upgrade work.

Legacy notification reconciliation also runs as isolated Project work. Existing
private policy revisions, credential files and conflict resolution are retained;
no new credential migration or compatibility period is introduced. Executor
records contain no webhook contents. Restart safely repeats unfinished imports
against the same private policy; do not delete that policy or its credentials to
clear ambiguous executor work. Private aged-credential cleanup does not wait for
another notification transaction.

In status, inspect `project_io_isolation`. Capacity is four workers and the supported hang limit is
two. `degraded` means isolation is active but at least one request is overdue or otherwise impaired;
`exceeded` means the supported two-hang peer-service envelope has been exceeded; `unknown` means the
agent cannot establish safe executor state. Preserve the MachineRuntime and investigate the listed
blocking Project IDs and scheduler diagnostic reason. Do not delete request, result, process, epoch,
or resolved records to clear status. Those files can be the only local evidence that a shared
mutation or provisional resource offer remains ambiguous.

Isolation does not provide a load-independent 15-second response guarantee. The 15-second
qualification covers two blocked bindings and one recovered healthy peer completing primary
admission and a due renewal under the workload defined in the
[product specification](qexp_product_spec.md#blocking-project-io-isolation). More healthy demand or
startup/recovery work can increase latency without exceeding the hung-worker envelope. Inspect
worker state and existing scheduling diagnostics; do not delete executor records, disable Projects,
or interpret queued renewal as successful renewal to reduce the apparent delay. The approved
2026-09-29 latency-contract correction introduces no migration, compatibility shim, tuning option,
or change to the L1 rollout and downgrade prerequisites.

The local activation/idle fence uses an optional, atomically replaced
`agent/activation-wake.json` record in MachineRuntime. No backfill is required:
absence is the initial generation, and the first activation creates the record.
It contains only a runtime identity and fresh UUID, not experiment history or
shared scheduling authority. Malformed or foreign-runtime evidence inhibits
idle exit; do not delete it while the agent is running to bypass that check.
An unchanged generation alone is never an idle proof. Local CLI activation
participates even for an already-running agent; `--no-activate` and the rule
that remote submissions do not wake stopped machines remain unchanged.

Agent stop fences the executor epoch, gives workers two seconds to return, sends `SIGTERM`, waits
another two seconds, then sends `SIGKILL`. A signal delivery is not proof that a worker in blocked
kernel I/O exited. The controller may stop successfully while status retains a nonzero
`unreaped_worker_count`; do not reuse, move, copy, or remove that MachineRuntime until each recorded
PID plus process start time is proven absent and shared transaction/reservation evidence is
reconciled. When a container hides the host process boundary, restoring that certainty may require
the container or cluster operator to terminate the owning container/host process namespace.

After the ordinary epoch is shut down, final eligible Project snapshots run through a fresh
two-second stop-publication epoch rather than controller threads. Retained ambiguous requests keep
their slots and can prevent their own stop snapshot. Responsive peers still use remaining slots;
an incomplete publication is recorded as cleanup failure while local stopped status and final
diagnostics continue. Do not delete retained requests to make the stop snapshot appear successful.

The executor-specific downgrade precondition is a fully quiescent executor after stopping the new
agent: live and exit-unverified worker counts are zero, every request/result is resolved, and no
provisional offer or possible shared mutation remains ambiguous. This condition is necessary, not
sufficient; it does not override the stricter no-downgrade rules of scheduler diagnostics,
registry-authoritative enablement, or another MachineRuntime protocol used by the source and target
versions. If an uninterruptible worker cannot be proven absent, do not start the older agent on that
MachineRuntime. Restore process certainty at the container or host boundary first, restart the new
version, and allow reconciliation to complete. Deleting the executor directory is not a downgrade
procedure and does not prove that a worker or shared mutation ended.

### Registry-authoritative Project enablement

The Project enable/disable correction keeps the existing registry and inventory
formats. It adds no Project schema migration, compatibility reader, dual writer,
or enablement journal. Upgrade the package and restart each machine's global
agent while running Attempts continue:

```bash
python -m pip install --upgrade qqtools
qexp agent restart
qexp project list --format json
```

After restart, a live binding's registry value is effective and its inventory
value is a repairable mirror. `project list` shows both values and their separate
revisions. An inventory-only entry still carries reusable intent. Do not edit
either JSON file or copy MachineRuntime state between machines to resolve a
disagreement.

If `project enable` or `project disable` exits 1 with
`status=partially_committed`, the reported registry value is already effective.
Retry the same command; the retry is idempotent and repairs the inventory mirror.
If it returns `status=outcome_unknown`, first inspect a fresh `project list`, then
retry the same requested operation to establish durable convergence. Never issue
the inverse operation as rollback. `registry_enablement_unknown`, a missing exact
inventory entry, or an identity/path conflict requires preserving the runtime
and repairing its local records; inventory is not authority for reconstruction.

The corrected ordering is guaranteed only after the machine-local agent restart.
Using an older qqtools writer afterward, or downgrading a MachineRuntime already
operated by the corrected version, is unsupported. There is no version
negotiation or old-writer adapter. Running and launch-authorized Attempts retain
their existing authority across the rolling restart and across later explicit
disablement; disable affects later claims and demand contribution only.

The binding working-set format is disposable machine-local coordination state.
After installing a release that introduces it, restart each machine agent through
the normal rolling procedure. Every current registration generation starts
resident, revalidates authority and service obligations, and only then may become
dormant. Do not copy `working-set-v1.json` between machine runtimes or registration
generations. A missing or corrupt record causes conservative resident replay; it
does not require a Project schema migration. The shared
`operations/project-activation-v1/checkpoint.json` is preserved with the Project
and must not be reset as a way to clear work.

Binding removal now records an `activation-consumer-retirements-v2` intent in
the owning MachineRuntime and returns without synchronously accessing the shared
Project root. Preserve that directory across ordinary agent restarts until the
isolated worker clears each exact intent. Do not copy it to another
MachineRuntime or delete it to unblock re-registration; a pending intent safely
forces a fresh consumer generation. This is disposable machine-local
coordination and introduces no shared Project schema migration or mixed-writer
compatibility mode.

Preserve the complete `operations/project-activation-v1/` directory, including
events, snapshots, membership, and consumer records. Do not delete an activation
suffix or consumer cursor to speed an upgrade. Agents from before the journal
format are handled by conservative epoch bootstrap only when the event directory
is wholly absent; a partially missing journal is damage and requires repair.
Rolling older writers remain discoverable through bounded cold reconciliation,
but current agents should be restarted promptly so supported writers publish the
recoverable activation transaction directly.

Use the target protocol's documented activation procedure. An unchanged root
protocol can use an agent restart; a new capability requires either an explicit
upgrade or a qualified rolling admission protocol. The `local-recovery-v1`
admission protocol automatically waits for every participant's prepared
registration after package installation and global-agent restart. Its released
writer qualification covers 1.3.17 and 1.3.18. Admission fencing alone does not
certify local writer capture or activate history-independent discovery.

For the historical drained transitions below, stop mixed-version agents and
clients before protocol activation.

Release 1.3.15 introduces the paired schema-6 capabilities `cpu-lane-v1` and
`task-dependencies-v1`. Existing schema-6 roots require the explicit `schema6` upgrade procedure
below. A plain restart does not activate or convert the root.

## Recover a degraded ready index

If agent status or diagnostics report `ready_index=degraded` or `marker corrupt`, qexp has found a
ready marker that disagrees with authoritative Task, Submission, Group, or dependency records. It
stops new claims intentionally rather than scheduling potentially wrong work.

1. Stop normal clients that access this root. Do not manually remove files below `.qexp/indexes`.
2. Inspect the failure:

   ```bash
   qexp --project PROJECT_ROOT admin check --format json
   ```

3. If no running Task, active claim, or unfinished control operation requires intervention, rebuild
   the derived projection from durable Task truth:

   ```bash
   qexp --project PROJECT_ROOT admin repair --format json
   ```

   A member audit can return `verification.state: building` while its projection remains active.
   Repeat the same command while `complete=false` and `rerun_required=true`, preserving the
   returned `scope.work_generation`. Stop and investigate an `outcome=blocked` result. Restart the
   machine agent only after repair is complete and reports both projections as active
   (or reports the member projection as legacy on a root where that capability is not installed).

4. Restart the machine agent:

   ```bash
   qexp agent restart
   ```

   Restart returns after process replacement. If Project readiness is unverified,
   follow the scoped inspection in the result. Use `qexp status` from the affected
   Project to inspect its binding and current scheduling evidence.

`admin repair` regenerates the ready markers, catalog, and reservations. It does not discard
Task or Attempt truth. If repair reports `blocked`, resolve the listed operation or execution
evidence first; do not force-delete it.

On the 1.3.35 bridge, if an upgraded schema-1 full-audit descriptor reports
`legacy_capture_identity_unknown`, repeating the ordinary command deliberately
remains attached to that blocked generation. Inspect the intervention evidence,
then use `qexp --project PROJECT_ROOT admin repair --retry-intervention` to
create a successor audit with a fresh source capture. This preserves the blocked
legacy descriptor as evidence and does not discard Task or Attempt truth.

## Activate the 1.3.15 capabilities on an existing schema-6 root

Perform these steps one project at a time. `MACHINE_RUNTIME_ROOT` is required only when the
machine runtime is not at qexp's default location.

1. Install the same qqtools version on every participating machine, but do not restart normal
   qexp agents or clients for this project yet.
2. Stop submissions for the project. Let Tasks finish or cancel them, then confirm there are no
   active claims, running process evidence, reservations, or unfinished operations. Stop normal
   agents, CLIs, and Python processes that have this root open. If a shared machine-global agent
   supervises other projects, account for those projects before stopping it.
3. From a coordinator machine, run the read-only preflight:

   ```bash
   qexp --project PROJECT_ROOT admin migrate schema6 check --format json
   ```

   Proceed only when `blockers` is empty.
4. Create the activation and save the returned `activation_id`:

   ```bash
   qexp --project PROJECT_ROOT admin migrate schema6 start --format json
   ```

5. On every machine listed in the returned `participants`, verify that normal clients remain
   stopped and attest with that machine's logical qexp name:

   ```bash
   qexp --project PROJECT_ROOT --machine MACHINE_NAME \
     admin migrate schema6 attest \
     --activation-id ACTIVATION_ID \
     --confirm-clients-stopped \
     --format json
   ```

6. On the coordinator, complete the conversion:

   ```bash
   qexp --project PROJECT_ROOT \
     admin migrate schema6 resume \
     --activation-id ACTIVATION_ID \
     --format json
   ```

   Success requires `phase: completed`. If interrupted, use `admin migrate schema6 status`, correct the
   reported blocker, collect fresh attestations, and rerun `resume` with the same activation ID.
7. On 1.3.35, select the separate Group member activation while clients are drained.
   A session started in 1.3.16–1.3.17 retains its original ID. Collect a fresh
   owner-bound attestation from each machine for this session. Repeat resume until
   the bounded build and audit finish with `phase=completed` and an active projection.

   ```bash
   qexp --project PROJECT_ROOT admin migrate schema6 check --group-ready-members
   qexp --project PROJECT_ROOT admin migrate schema6 start --group-ready-members
   qexp --project PROJECT_ROOT admin migrate schema6 status --group-ready-members
   qexp --project PROJECT_ROOT --machine MACHINE_NAME admin migrate schema6 attest \
     --group-ready-members --activation-id MEMBER_ACTIVATION_ID --confirm-clients-stopped
   qexp --project PROJECT_ROOT admin migrate schema6 resume \
     --group-ready-members --activation-id MEMBER_ACTIVATION_ID
   ```

8. Before returning the project to service, verify and repair its derived ready projection:

   ```bash
   qexp --project PROJECT_ROOT admin check --format json
   qexp --project PROJECT_ROOT admin repair --format json
   ```

   Repeat verify or repair while `complete=false` or
   `group_ready_members.verification.state` is `building`. Continue only after verification is
   completed and healthy, with both `ready_index.state=active` and
   `group_ready_members.state=active`. Run `admin check`
   after each repair slice to inspect the ready projection independently of
   other background work. Treat `blocked` or `degraded` as a blocker. Use
   `--max-work-items 1` when a deliberately small maintenance slice is required.

9. A drained 1.3.14–1.3.17 registry can predate MachineRuntime identities.
   Keep that runtime directory intact. Once all its registered Projects have been
   drained and attested and local obligations reconciled, initialize a fresh
   root on the same machine and register each enabled Project under its original
   name. Preserve disabled bindings as disabled. Use the new root for subsequent
   agent and Project commands.

   ```bash
   qexp --machine-runtime-root NEW_MACHINE_ROOT init --machine MACHINE_NAME --yes
   qexp --machine-runtime-root NEW_MACHINE_ROOT project register PROJECT_ROOT --machine MACHINE_NAME
   ```

10. Restart the machine agents. Verify Project log readiness with `admin upgrade status`
   and submit a Task using `qexp submit --no-activate -- true` before returning clients to service.

## Updating CLI scripts for 1.4.0

| Previous command | Replacement |
| --- | --- |
| `run --after TARGET` | `run --depends-on TARGET` |
| `cancel --queued` / `retry --failed` | `cancel @queued` / `retry @failed` |
| Duration options ending in `-seconds` | Drop the suffix. Bare numbers still mean seconds. |
| `admin clean --older-than-days N` | `admin clean --older-than Nd`. The default remains 30 days. |
| Machine-wide commands with `-p PATH` | Remove the Project selector from the invocation, including global options before the command. |
| `task logs ID` | `logs ID` |
| `task attach ID` | `attach ID` |
| `task share ID [--after D] [--with M]` | `task availability set ID --sharing spillover [--offer-after D] [--fallback-machines M]` |
| `task unshare ID` / `task offer ID` | `task availability set ID --sharing private` / `task availability set ID --offer-now`. The latter requires a spillover Task. |
| `task recover-prelaunch`, `project takeover`, `project recover` | `admin recover-prelaunch`, `admin takeover`, `admin recover`. Reuse the original target, operation ID and confirmation options. |
| `group config show NAME progress` / `group config set NAME progress` | `group show NAME --progress` / `group set NAME --live-progress` or `--no-live-progress` |
| `group worker add GROUP MACHINE` | `group worker set GROUP MACHINE --add`. Conflicting policy on an existing worker still fails. |
| `agent config idle-job disable` | `agent config idle-job set --disable` |
| `config show agent` / `config set agent` | `agent config show` / `agent config set` with the same options. |
| `config show notifications` / `config set notifications` / `config reset notifications` | `notifications show --scope project` / `notifications set --scope project` / `notifications reset --scope project`. Keep `--scope global` for a global policy. |
| `admin repair identity --dry-run` | `admin check --identity` on the selected MachineRuntime. |
| Ordinary `--machine NAME` | `--expect-machine NAME` to check the local identity. Use `--machine NAME` after `init`, `project register`, or `admin takeover` for their naming or target options. |

For `notifications set`, omit `--provider feishu`, replace `--unset-secret-env` with
`--unsigned`, and keep the other settings flags. Use `--webhook-stdin` to set a private
destination from standard input without changing enablement. Project policy commands require
a local Project registration. Unbound read-only Project commands can omit the identity assertion.

In 1.3.35, `task show --watch` and `task logs --follow` finish at a terminal
result by default. In 1.4.0 use `show --watch` and `logs --follow` to follow
later Attempts. Remove `--follow-retries` and use `--interval` to set the polling
interval. Both viewers stay open if no retry arrives. For scripts that must
finish, use `task wait TASK_ID` then `show TASK_ID` or `logs TASK_ID --attempt NUMBER`.

## Historical migration support matrix

Run the historical `admin migrate agent`, `admin migrate schema`, `admin migrate schema6`, and
`admin migrate log` commands below with the released 1.3.35 package.

Complete the applicable rows and verify the outcome before installing 1.4.0.

Every existing installation must finish the released 1.3.35 bridge before upgrading
to 1.4.0. This includes 1.3.30 and 1.3.34 Projects with shared logs. Install 1.3.35
on every participant, bring each registered Project online, complete all applicable
migrations and verify log readiness and completion with `qexp admin upgrade status`.
Keep the 1.3.35 agents running until each Project reports active Group authority in
`qexp agent status --format=json`. For Projects with Groups, verify the
`group-service-v1` migration has completed. Empty Projects acquire their locator
layout when the first Group is created. Then stop the bridge agents and upgrade
the participating clients. Fresh 1.4.0
Projects can be initialized normally. The owner approved this boundary on 2026-12-04.

| Source package and actual data | Direct to 1.3.35 | Direct to 1.4.0 | Procedure and observable completion |
| --- | --- | --- | --- |
| Schema 5, introduced in 1.2.30, still present on disk | Bridge | Via bridge | Drain all participants. Run `admin migrate schema --project PATH --machine NAME --to-schema 6`, then complete the schema-6 activation below. Verify the ready projection with `admin check` before restarting clients. |
| Schema 6 from 1.3.0 onward, missing the 1.3.15 capabilities, no activation journal | Bridge | Via bridge | Follow the drained procedure above. Read-only `check` must report no blockers. Run `start`, attest on every listed machine, then `resume`. Verify `completed` and a healthy ready projection. |
| Any source carrying an unfinished schema-6 activation | Bridge | Via bridge | Run `admin migrate schema6 status --project PATH --format json`. Use its original activation ID and participant list. Collect missing or newly required attestations. Resume and verify as above. |
| Missing or unfinished 1.3.16–1.3.17 Group member activation | Bridge | Via bridge | Use the separate `--group-ready-members` session above. Confirm the active projection and a committed submission. |
| Per-Project agent runtime from before 1.3.8, including data retained across later installations | Bridge | Via bridge | Follow [Per-Project runtime handoff](#per-project-runtime-handoff) on the owner machine. |
| Attempt using the standard machine-local log from 1.2.30–1.2.32 | Verified with an independent execution witness and sharing grant; blocked without either | Via bridge | Verify on the execution machine. Completion requires reading the original bytes using top-level `logs` after conversion. |
| Standard private 1.2.30–1.2.32 log with only the released pathname and terminal manifest | Blocked, execution witness unavailable | Via bridge, still blocked until evidence exists | The owner confirmed these installations have no independent witness. Keep the original bytes and reference. Inspect the named Attempt in the migration blocker. |
| Attempt with a custom reference, including a nonstandard name under shared logs | Unsupported for automatic conversion | Unsupported | Report the Task and Attempt. Preserve the reference and logs. The Project cannot obtain log readiness while the reference remains. |
| Current Project from an earlier package, including 1.3.34 with standard shared logs | Supported | Via bridge | Finish 1.3.35 on all machines, including its generation-bound inventory. Verify the original Attempt and log bytes. |
| Project fully prepared by the released 1.3.35 bridge | Already on bridge | Supported | Verify the ready index, read historical output and submit a Task. |
| Batch-era data predating schema 5 | Unsupported | Unsupported | Preserve the archive. The schema-5 converter accepts only the Group/Task/Attempt format. |

### Per-Project runtime handoff

1. For a Project awaiting migration, stop admitting work in the old per-Project
   runtime and let its runners finish under their source installation. On the
   owning machine, switch to
   the released 1.3.35 bridge and run
   `qexp admin migrate agent --project PATH --machine NAME --format=json`.
   Verify `migration_state: active` and the binding in `qexp project list`.
2. If migration already ran while an old runner was active, keep the bridge
   agent running with the original runtime mounted. Use
   `qexp task show TASK --project PATH --format=json` to verify that each
   original Attempt reached a terminal outcome without a replacement launch.
   Check `launch-intents/`, `process-registrations/`, and
   `process-observations/` in the old runtime. Any record still needed for
   reconciliation must be present in the machine runtime's Project partition.
   The bridge can retain source copies for cleanup. Verify that queued records
   under the old runtime's `events/` have reached the machine runtime or the
   Project event log.
3. Complete the remaining bridge steps before switching versions. If a runner
   or a source-only pending record remains, keep 1.3.35 and resolve it there.
   Preserve both runtime roots and their journals. A successful migration
   result verifies the binding handoff, while terminal outcomes and delivered
   records verify runner reconciliation.

### Historical migration qualification

The installed 1.3.35 candidate qualified drained Projects from 1.2.30,
1.3.7, 1.3.14, 1.3.15 and 1.3.17 through committed submission, an active
ready index and a generation-bound log receipt. The 1.3.17 case resumed the
released Group member activation ID and allowed the 1.3.34 registration
backfill to finish across a bridge renewal. The 1.3.34 live case used two
MachineRuntimes and retained the original training PID through terminal
reconciliation. These checks ran on a local Linux filesystem.

All five drained sources also passed the installed cleanup candidate after the
published 1.3.35 bridge. The candidate read the original 1.2.30 binary log and
the original 1.3.7 Attempt output. With an authorized private log offline on an
otherwise current Project, 1.3.35 named the blocked Attempt. The candidate
rejected submission without changing the Project tree. Restoring the source
and running the bridge on the same Project admitted the same submission.

An unfinished submission, active claim, reservation or operation reported
by the drained check must be reconciled by its source owner before starting
that procedure. For a rolling 1.3.34 Project, preserve the active runner and
all upgrade journals; a peer may still be completing a released migration.
Verify the original Attempt's terminal result and the outcome of any retained
operation before declaring the Project ready.

Run `qexp project list` and `qexp admin upgrade status --format json` on each
participating machine. Record its package version, Project identity and root,
reachability, migration phase, missing participants and observed completion
separately. Discovery covers the local registered roots. Keep an inaccessible
root pending and inspect it once storage is mounted. Inventory archived Projects
separately and apply the same table before reenrollment. A returning machine
must inspect its own runtime and outstanding operations before resuming writes.
A successful package installation or agent restart alone cannot certify Project
data, archived roots or another machine's runtime.

During the 1.3.34 rolling upgrade, a verified owner running 1.3.35 commits
a permanent write-protocol discriminator for its own machine on renewal after
the Project has completed earlier migration journals.
Rolling that machine back to 1.3.34 prevents it from reacquiring write authority.
Other machines can continue on 1.3.34 until their own upgrade. The Project
installs the log capability after each slot has a durable fence, then inventories
Attempts. Keep each upgraded agent on the bridge or a compatible successor.

### Recover a historical standard log on its owner

For 1.2.30–1.2.32 the released path was
`ORIGINAL_LOCAL_RUNTIME/logs/TASK-ATTEMPT.log`. The released terminal process
manifest records the child and wrapper identities. It contains no stdout file
identity. An installation with only that manifest and a pathname cannot
authenticate a historical file for publication.

Where the execution machine independently witnessed the runner's opened file,
the owner can authorize publishing its captured bytes to one Project. Store
the JSON grant in
`$QEXP_LOG_PUBLICATION_ROOT/PROJECT_ID/ATTEMPT.json` (the default root is
`~/.qqtools/qexp-log-publications`). The per-Project directory and grant must
belong to the invoking user, with modes 0700 and 0600 respectively. Include
integer `version` 1, `authorization` equal to `publish_standard_stdout_stderr`,
the original `project_id`, `shared_root`, `task_id`, `attempt_id`, execution
`machine`, its `host_id` (machine-id), and the absolute standard `source`.
The `file_identity` array holds the witnessed device, inode, final byte length
and nanosecond ctime. `sha256` is the lowercase digest of those final bytes.
Derive these facts from trusted execution evidence. Hashing the current
pathname alone cannot recover the witness.

For a terminal Attempt, run the following on its original machine. For a
schema-5 Project first drain all participants as required for schema cutover.
Repeat on the other execution machines for a multi-machine Project.

```bash
qexp admin migrate log --project PROJECT_ROOT --machine MACHINE_NAME \
  --runtime-root ORIGINAL_LOCAL_RUNTIME --task-id TASK --attempt-number NUMBER
qexp logs --project PROJECT_ROOT TASK --attempt NUMBER > recovered.log
```

Compare the redirected bytes to the original digest. Interrupted publication
can be rerun with the same grant. The command preserves an existing destination
with different bytes. Missing owner evidence, a custom reference or a conflict
requires investigation of the named Attempt. After repair, run
`qexp admin upgrade advance --project PROJECT_ROOT` and inspect
`attempt_logs.state` using `qexp admin upgrade status --project PROJECT_ROOT --format json`.

## Older schema-5 projects

Schema-5 roots use a different, one-way migration. They must be drained before conversion:

```bash
qexp admin migrate schema --project PROJECT_ROOT --machine MACHINE_NAME --to-schema 6
```

If the root still has per-Project machine metadata (the normal 1.2.30–1.2.33
layout), import it on each owner machine before capability activation. Initialize
a machine-global runtime only on a machine that has never had one. Preserve
the old runtime and pass its original location if it was customized:

```bash
qexp admin migrate agent --project PROJECT_ROOT --machine MACHINE_NAME --runtime-root ORIGINAL_LOCAL_RUNTIME
```

On a root missing the CPU-lane capability this returns the active ownership
migration with `outcome=waiting` and defers agent startup. Run the schema-6
capability procedure while the clients remain stopped. If a schema-5 conversion
is interrupted around either root rename, rerun the same schema command against
the original path. Preserve its sibling journal, staging directory and backup.
Recovery verifies the saved manifests before committing the replacement.

## Quick decision table

| Situation | Correct action |
| --- | --- |
| Same qexp protocol, healthy ready index | Upgrade every participating machine, restart agents one at a time, then confirm readiness with `agent status`. |
| `ready_index=degraded` or `marker corrupt` | Stop normal clients, run `admin check`, then `admin repair`; restart only after the index is active, and observe post-restart readiness with `agent status`. |
| Existing schema-6 root moving to 1.3.15 | Drain all participants and run `admin migrate schema6 check/start/attest/resume`. |
| Existing schema-5 root | Drain it and run `qexp admin migrate schema --project PATH --to-schema 6` before the schema-6 capability upgrade. |

## Durable Attempt ownership rollout

Durable Attempt ownership first ships in 1.3.27; the published 1.3.26 package does not include it.
Targets 1.3.27 through 1.3.29 support direct machine-rolling upgrades from the source rows below.
Install the target package and restart each machine's global agent one machine at a time. Do not
drain training, wait for idle GPUs, run per-Project repair, or install an intermediate qqtools
release.

| Source package and persisted data | 1.3.27 | 1.3.28 | 1.3.29 |
| --- | --- | --- | --- |
| 1.3.23 | supported | supported | supported |
| 1.3.25 | supported | supported | supported |
| 1.3.26 | supported | supported | supported |
| 1.3.27 | same-version restart | supported | supported |
| 1.3.28 | no downgrade | same-version restart | supported |

At launch authorization, the Task records a durable ownership receipt and changes the Attempt from
a revocable pre-launch lease to `holder_bound`. A restarted agent validates the same process and
Attempt; an old lease deadline cannot signal training, orphan the Attempt, release its reservation,
or launch a replacement. Supported legacy live Attempts are converted in place after exact process,
token, reservation, and control checks. Unavailable or conflicting evidence defers shared mutation
while training continues.

Historical deadline-only termination decisions are suppressed before fixed signal lanes run and
are reconciled by exact receipt. Do not delete their files or clear shared stop fields manually.
An unavailable machine remains pending; elapsed time is not process-absence evidence.

Use `qexp agent status` and `qexp admin upgrade status` to observe deployment and bounded Project
progress. `qexp admin upgrade advance` may advance background work but is not a prerequisite for
compatible scheduling or training continuity. A user who deliberately wants to abandon one exact
active durable owner may run `qexp task retry TASK --supersede-attempt ATTEMPT`; this warns that the
old process may still run and write outputs, does not stop it, and keeps its reservation until exact
absence is verified.

In 1.3.28, new post-launch lease renewals and deadline-only termination decisions are
removed. Pre-launch claims still use bounded leases. Exact historical ownership adoption,
completion of already-committed renewals, and timeout-decision retirement remain available;
incomplete ownership evidence cannot authorize another execution lease or signal. The registry
keeps these items at `legacy_removed` through the final 1.3.30 migration release.
Temporary compatibility is scheduled for removal in 1.4.0.
In 1.4.0, timeout-retirement envelopes and old deadline-only decisions are ignored
unconditionally. They do not block startup or recovery and do not authorize signals.
Their files may remain as inert history; no retirement-proof validation or conversion
is performed. Current ownership receipts and explicit stop decisions retain their
normal identity checks. Complete other historical recovery obligations on the bridge.

## Task history pagination

After upgrading the package and restarting each machine's global agent, registered
projects automatically prepare their Task observation indexes. Existing projects
first satisfy the canonical Group/recovery writer boundary; running training
continues. There is no mandatory per-project activation command. New projects
initialize their empty index during `qexp init`.

With Project-I/O isolation, the agent advances index builds and obsolete-generation
cleanup using bounded isolated requests instead of a separate shared-I/O thread.
Existing shared build checkpoints and pagination formats remain unchanged.
Restart resumes unfinished work automatically; do not delete the projection or
copy MachineRuntime files to recover a build.

An ordinary agent restart also resumes an expired registration when the exact
same runtime still owns its generation. No re-registration or `--adopt-existing`
is required merely because the agent was offline past its eligibility lease.
If a successor runtime has acquired the logical machine name, the old binding
remains fenced; restart never overwrites that successor or relaunches an orphaned
Attempt.

Use `qexp task list --page-size 50 --format json` for indexed pages. Preserve
`--phase` and `--group` when following `next_cursor`. `index_not_ready` means the
background build has not completed; legacy Task listing remains available with
its original scan cost. `index_unavailable` means the query projection cannot
currently establish completeness. Inspect `qexp admin check --project PATH --format json` and
its `task_observation` status. Interrupted publication is recovered automatically;
after correcting damaged source data, `qexp admin repair --project PATH` requests another build.
Do not remove required capabilities or downgrade writers to bypass the gate.
A rebuild invalidates old cursors; restart explicitly without `--cursor`.

## Group working-set cutover from 1.3.29

Coordinate the 1.3.30 package switch across submitting clients, automation,
agents and workers. Pause Group mutations, wait for in-flight commands to exit,
and stop processes that can still mutate Group state. Upgrade the packages
before restarting those processes. Keep launched training and its runner alive.
The 1.3.29 runner records the exit outcome in machine-local process evidence
for the restarted agent to reconcile.

During each Project's name inventory, submissions and Group-record controls
pause on that Project. Running training continues. After inventory, unsealed
Groups accept changes while enrollment continues. A Group record over 8 MiB
gets its own write pause while the converter streams that record. Other Groups
remain available. Retry a fenced command after its record finishes. Formerly sealed Groups open
when the Project activates its complete index. Restart cached readers as well as
writers so all clients use the converted format.

After restart, inspect `qexp admin upgrade status` on machines with registered
Projects. Bring inaccessible Projects back online and finish their conversion
on 1.3.30 before installing 1.4.0. Use `qexp admin upgrade advance` for bounded
recovery. 1.4.0 requires the converted Project format.

Replace inventory scripts with `group list --all` and follow every continuation
cursor. Remove uses of `admission_state`, `group seal`, and `group reopen`.
Coordinate all submitters when freezing a cohort. Cancellation captures current
membership and subsequent submissions may run.

### Working-set qualification

The first default page returned the ten current Groups in each Linux fixture.
The history index and historical Group files were populated before measurement.
The cold measurement used POSIX cache eviction advice on the selected Group and
index files. Bytes sum the JSON file sizes opened by the page. Each page opened
55 files, with zero historical Group-detail opens and zero directory enumerations.

| Historical Groups | JSON bytes | Cold-advised ms | Warm ms |
| ---: | ---: | ---: | ---: |
| 0 | 24,915 | 4.55 | 3.24 |
| 1,000 | 24,918 | 3.39 | 2.71 |
| 100,000 | 24,920 | 10.92 | 6.64 |

In a separate injected-clock expiry run, an empty queue took 0.71 ms (seven
opens). With 64 entries scheduled in the future, the poll took 0.71 ms (eight
opens) and examined zero candidates. With all 64 due, the first eight-candidate
slice took 32.39 ms (331 opens). After all 64 settled Groups retired, a poll
examined zero candidates in 0.72 ms. Four explicit wakes restored four entries.
Seven days is the initial shipping interval. The workload measured retention
and explicit wake behavior under controlled inputs. Production wake frequency
has not been measured.

A released 1.3.29 runner kept its training process through agent shutdown,
interrupted Project conversion and agent restart. The same Attempt finished
successfully with one launch. A local 1.4.0 candidate with the Group converter
and bootstrap list fallback removed listed the converted Project in both views.
After a forced exit during Submission finalization, it recovered the committed
operation, replayed its idempotency key and appended the next membership sequence.
