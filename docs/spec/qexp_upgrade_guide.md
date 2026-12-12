---
doc_type: spec
status: active
updated_at: 2026-12-12
archived_at:
---

# qexp Upgrade and Ready-Index Recovery Guide

This guide is for an existing qexp project rooted at `PROJECT_ROOT` (for example,
`/mnt/share/myproject/.qexp`). Run commands with its explicit Project path. Use the [1.3.35 bridge appendix](qexp_1_3_35_bridge.md) for earlier data formats.

Before upgrading any existing installation to 1.4.0, complete the released
1.3.35 bridge on every participating machine and verify each Project. Follow
the [historical migration support matrix](#historical-migration-support-matrix).
Fresh installations can initialize a Project directly on 1.4.0.

Projects created with 1.3.35 start with a verified empty Attempt log inventory.
Existing Projects acquire the writer fence and verify their historical Attempts
through the upgrade coordinator.

## Check each machine after an upgrade

Run `qexp status --check` on each host. Exit 0 means the machine can accept
new work and needs no intervention, not that GPUs are free. For a failed
check, read the reason and run `qexp doctor` outside a Project for machine-only
diagnosis. An intentionally inactive host can fail the check without needing repair.

For Project-specific checks use `qexp status --check -p /shared/project` or
`qexp doctor -p /shared/project`. Neither command selects a Project from
`qexp use` or `QEXP_SHARED_ROOT`. Scripts relying on the previous implicit
Doctor selection must pass the intended path explicitly. Use `qexp project status`
for the detailed Project overview, not the new machine-first `qexp status`.

An unsupported local inventory can prevent verification even when existing
registrations still dispatch work. An unreadable registry can stall dispatch
and delay completion reports. Preserve the files and check the reported path,
permissions and installed version before attempting recovery. Do not edit the
version number, resubmit queued work or assume `doctor --fix` migrates inventory.

## One machine name per MachineRuntime

From 1.4.1 onward, every Project on a MachineRuntime uses its `agent.name`.
Shared Project, Task, Group and Attempt records are unchanged.

A binding that kept an older name after `qexp agent name --set-to` (for example
registered as `g2` on a machine now named `g3`) stays supervised after the
upgrade but admits no new Tasks. `qexp project list`, `admin binding`,
`agent status` and `ps` mark it `name_mismatch`. Repair it in one of two ways:

```sh
qexp agent name --set-to g2          # keep the registered name
# or drain the Project, then
qexp project disable PATH && qexp project remove PATH
qexp project register PATH           # registers it as g3
```

`project register --machine`, `--name-source`, `--replace-current`,
`--cancel-replacement` and `qexp admin takeover` are removed. Replacement
hardware initializes as the lost machine (`qexp agent init --machine g2`) and runs
`qexp project register PATH --adopt-existing`. To serve a lost machine's Tasks
from a peer, use Group spillover or `qexp admin retire`.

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

On released 1.3.35, keep the agent supervising owned work after
`qexp project disable PATH`. Inspect `qexp agent status` and the Project upgrade
status before stopping the agent. For an unfinished Group member activation,
use `qexp --project PATH admin migrate schema6 status --group-ready-members`
and follow the same activation session in the bridge guide.

The separately built 1.3.36 maintenance candidate adds per-machine
`qexp project drain PATH --wait --json` and read-only
`qexp admin migrate-preflight PATH --json`. Its distribution is pending the
release owner's decision. A prepared 1.3.35 Project can go directly to the
target converter. See the [maintenance bridge procedure](qexp_1_3_35_bridge.md#schema-6-maintenance-candidate).

Run the following with the 1.4.0 installation. The first command inspects the
Project. The second confirms the drain and storage restriction and applies the
cutover. After interruption, repeat the second command with the same Project.
If 1.4.0 stopped in Group verification with prefix 64 and a larger tail, keep
storage exclusive and use the corrected converter for that retry. It rebuilds
from the staged source using the existing rename map.

```sh
qexp admin migrate PATH --dry-run
qexp admin migrate PATH --exclusive-storage --machines-drained
```

The underlying registered L3 module entrypoint remains available with identical
semantics (and accepts `--machine-runtime-root` when targeting a non-default
local runtime):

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
A historical starting Attempt can also migrate after explicit supersession when
its receipt, ownership annotation and later Attempt match. Drain the old machine
even when the successor succeeded. A local reservation for the Project still
blocks migration. After a Task rename, use the new Task ID and the original
Attempt ID to replay the same supersession request. Retain the rename map
with the Project so replay can verify the original receipt identity.

After completion, restore storage access and register or enable the Project on
upgraded machines. Look up renamed Tasks in
`.qexp/upgrades/task-id-v140/rename_map.json`. Existing compact IDs retain
their values. Each renamed Task with an empty name acquires its old ID as its
name. Update external scripts holding IDs. Submitting again with an old
idempotency key creates new work. A machine's stale `@last` refreshes on its
next submission.

The cutover also backfills missing Task phase-change times from the last update
(or creation time) and rebuilds the dashboard projection. Unreleased schema-6
snapshots with compact Task ID or dashboard capabilities are rejected before the
migration fence. Format 7 accepts ready-v2. A ready-v1 writer declaration blocks
both writes and repair. Correct the writer floor on the bridge before cutover.
The supported source is the released 1.3.35 bridge. Preserve its completed preparation evidence until the cutover succeeds.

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

## Diagnose a damaged MachineRuntime identity

Run the read-only diagnostic on the machine that owns the runtime:

```bash
qexp admin check --identity --format json
```

Use `--machine-runtime-root PATH` when diagnosing a selected nondefault root. The
result shows that path, how it was selected, each identity evidence check, and a
next action. `healthy` has exit status 0 and covers identity only; Agent
configuration and readiness are outside its scope. `blocked` or `failed` has
exit status 1. A blocked result does not authorize `qexp agent init` as a recovery
shortcut: `agent init` creates a new identity. A pending replacement must resume its
recorded target through the existing `agent init` procedure. Automatic identity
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

The 1.4.0 baseline ships with an empty plugin registry. Project validation still checks
the current format. An unfinished journal whose plugin is unavailable requires repair
and blocks the affected Project. Preserve the journal when investigating. Future plugins
use the coordinator's bounded storage and the same status, pause and recovery commands.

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
   follow the scoped inspection in the result. Use `qexp project status` from the affected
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

## Updating CLI scripts for 1.4.0

| Previous command | Replacement |
| --- | --- |
| `run --after TARGET` | `run --depends-on TARGET` |
| `cancel --queued` / `retry --failed` | `cancel @queued` / `retry @failed` |
| Duration options ending in `-seconds` | Drop the suffix. Bare numbers still mean seconds. |
| `admin clean --older-than-days N` | `admin clean --older-than Nd`. The default remains 30 days. |
| Machine-wide commands with `-p PATH` | Remove the Project selector from the invocation, including global options before the command. |
| `task logs ID` | `logs ID` |
| `task attach ID` | Removed in 1.5.0 (use `logs -f ID` or `show -w ID`) |
| `task share ID [--after D] [--with M]` | `task availability set ID --sharing spillover [--offer-after D] [--fallback-machines M]` |
| `task unshare ID` / `task offer ID` | `task availability set ID --sharing private` / `task availability set ID --offer-now`. The latter requires a spillover Task. |
| `task recover-prelaunch`, `project takeover`, `project recover` | `admin unstick`, `admin takeover`, `admin rebind`. Reuse the original target, operation ID and confirmation options. |
| `group config show NAME progress` / `group config set NAME progress` | `group show NAME --progress` / `group set NAME --live-progress` or `--no-live-progress` |
| `group worker add GROUP MACHINE` | `group worker set GROUP MACHINE --add`. Conflicting policy on an existing worker still fails. |
| `agent config idle-job disable` | `agent config idle-job set --disable` |
| `config show agent` / `config set agent` | `agent config show` / `agent config set` with the same options. |
| `config show notifications` / `config set notifications` / `config reset notifications` | `notify show --scope project` / `notify set --scope project` / `notify reset --scope project`. Keep `--scope global` for a global policy. |
| `admin repair identity --dry-run` | `admin check --identity` on the selected MachineRuntime. |
| Ordinary `--machine NAME` | `--expect-machine NAME` to check the local identity. Use `--machine NAME` after `agent init`, `project register`, or `admin retire` for their naming or target options. |

For `notify set`, omit `--provider feishu`, replace `--unset-secret-env` with
`--unsigned`, and keep the other settings flags. Use `--webhook-stdin` to set a private
destination from standard input without changing enablement. Project policy commands require
a local Project registration. Unbound read-only Project commands can omit the identity assertion.

By default, `show --watch` and `logs --follow` emit a concise terminal status summary
to stderr and exit `0` when the Task reaches a terminal state (unless a retry is already
queued in transition). Pass `--follow-retries` to stay open and follow later retry Attempts,
and use `--interval` to set the polling interval.

## Per-Task Environment Capability (`task_env_v1`, L1)

Fresh Projects initialized with 1.5.0+ start with `<project>/.qexp/project/writer-capabilities.json`
(`{"version": 1, "task_env_v1": true}`). Upgrade all participating 1.4.x machines before
enrolling them into a fresh 1.5.0+ Project or running
`qexp admin upgrade advance --project PATH --enable-task-env-writers`: enabling `task_env_v1` is a
one-way switch that does not verify offline peer versions, and an un-upgraded 1.4.x runner will
ignore `-e`/`--env` and launch with the legacy environment.

## Removal of `libtmux` and tmux observers in 1.5.0 (L1)

In 1.5.0, `qexp attach`, `qexp run --tmux/--no-tmux`, manifest `defaults.tmux`/`tasks[].tmux`,
`qexp project config tmux`, and `qexp show --observer-attempt-id` are removed (use `qexp logs -f`
and `qexp show -w` for continuous observation). Legacy 1.4.x `<project>/.qexp/tmux-policy.json`,
`AttemptRecord.process["tmux_reference"]`, and `operations/submissions/<op>.json["task_observation"]`
remain read-tolerant without compatibility shims. `--idempotency-key` request digests do not span
1.4.x -> 1.5.0 CLI upgrades.

## Historical migration support matrix

Run the historical `admin migrate agent`, `admin migrate schema`, `admin migrate schema6`, and
`admin migrate log` commands in the [bridge appendix](qexp_1_3_35_bridge.md) with the released 1.3.35 package.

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
| Schema 6 from 1.3.0 onward, missing the 1.3.15 capabilities, no activation journal | Bridge | Via bridge | Follow the [drained activation procedure](qexp_1_3_35_bridge.md#activate-the-1315-capabilities-on-an-existing-schema-6-root). Read-only `check` must report no blockers. Run `start`, attest on every listed machine, then `resume`. Verify `completed` and a healthy ready projection. |
| Any source carrying an unfinished schema-6 activation | Bridge | Via bridge | Run `admin migrate schema6 status --project PATH --format json`. Use its original activation ID and participant list. Collect missing or newly required attestations. Resume and verify as above. |
| Missing or unfinished 1.3.16–1.3.17 Group member activation | Bridge | Via bridge | Use the separate `--group-ready-members` session in the bridge appendix. Confirm the active projection and a committed submission. |
| Per-Project agent runtime from before 1.3.8, including data retained across later installations | Bridge | Via bridge | Follow [Per-Project runtime handoff](qexp_1_3_35_bridge.md#per-project-runtime-handoff) on the owner machine. |
| Attempt using the standard machine-local log from 1.2.30–1.2.32 | Verified with an independent execution witness and sharing grant; blocked without either | Via bridge | Verify on the execution machine. Completion requires reading the original bytes using top-level `logs` after conversion. |
| Standard private 1.2.30–1.2.32 log with only the released pathname and terminal manifest | Blocked, execution witness unavailable | Via bridge, still blocked until evidence exists | The owner confirmed these installations have no independent witness. Keep the original bytes and reference. Inspect the named Attempt in the migration blocker. |
| Attempt with a custom reference, including a nonstandard name under shared logs | Unsupported for automatic conversion | Unsupported | Report the Task and Attempt. Preserve the reference and logs. The Project cannot obtain log readiness while the reference remains. |
| Current Project from an earlier package, including 1.3.34 with standard shared logs | Supported | Via bridge | Finish 1.3.35 on all machines, including its generation-bound inventory. Verify the original Attempt and log bytes. |
| Project fully prepared by the released 1.3.35 bridge | Already on bridge | Supported | Verify the ready index, read historical output and submit a Task. |
| Batch-era data predating schema 5 | Unsupported | Unsupported | Preserve the archive. The schema-5 converter accepts only the Group/Task/Attempt format. |
