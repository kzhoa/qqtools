---
doc_type: spec
status: active
updated_at: 2026-12-20
archived_at:
---

# qexp Upgrade and Ready-Index Recovery Guide

The observation upgrade operates on the machine registry. Commands that explicitly
select a Project use its Project path. Historical pre-1.4.0 bridge procedures
(`1.3.35` and earlier) are archived in git history (`v1.4.8` and earlier releases).

## Wave 1 Cutover: `v1.4.11 -> v1.4.12` (Owner-Approved L2)

`v1.4.12` retires active `orphaned` Attempt lifecycle and both orphan recovery
pipelines (`attempt_recovery.py`, `orphan_recovery.py`, `authority_orphan_recovery`,
and `full_audit` phase `"orphan_recovery"`), bumps `full_audit` descriptor schema
to **v3** (8 phases), and completes the owner-approved early purge of five completed
compatibility shims (`QQTOOLS-COMPAT-0035`, `0037`, `0038`, `0039`, `0041`).

Three mixed-version (`1.4.11 <-> 1.4.12`) couplings make rolling L1 unsafe without
temporary bridges: running `1.4.11` controllers require `route_revisions=None` and
`earliest_offer_deadline_utc=None` in `scheduler_primary_probe`; running `1.4.11`
agents/`qexp admin repair` reject `full_audit` schema v3 and can still write v2;
and running `1.4.11` daemons can emit `authority_orphan_recovery` from local
manifest state. Therefore, **L2 is locked and owner-approved**:

- **Normal & recovery level:** **L2** (coordinated agent stop, training uninterrupted)
- **New compatibility IDs:** None (`next_id` stays `42`; no `0042` bridge)
- **Supported source version:** `1.4.11` only
- **Mixed-version active agent window:** None (all agents stopped during upgrade; passive runners continue uninterrupted)
- **Workload continuity & interruption budget:** `workload_continuity = true`; `interruption_budget_seconds = 30.0` (control-plane restart only)
- **Normal commands:** `qexp agent stop` (all machines) -> `python -m pip install --upgrade qqtools==1.4.12` -> `qexp agent start`
- **Status / recovery commands:** `qexp status --json`, `qexp agent start`, and read-only `qexp doctor`

### Pre-cutover read-only audit checklist (run under `v1.4.11`)

Inspect **all discoverable Projects** on every participating machine: live
registered Projects, disabled Projects, and registration-transaction-journaled
Projects. Any unreadable, inaccessible, or corrupt root **fails closed** (never
counted as zero). Confirm all of the following before stopping agents to upgrade:

1. **Zero active/current `orphaned` Attempts** (`task.attempt_control.current_attempt_id == attempt.attempt_id` and `attempt.phase == "orphaned"`).
2. **Zero unfinished orphan recovery transactions:**
   - Attempt recovery markers
   - Task `active_claim` recovery IDs
   - Standalone `kind == "orphan_recovery"` maintenance descriptors
   - `group_discovery` recovery journals
   - Pending `authority_orphan_recovery` Project I/O requests
   - Local reservation/manifest token mismatches
3. **Zero unactivated `ranked-queue-v1` Projects.**
4. **Zero open migrated prelaunch claims.**
5. **Zero Projects lacking `task-events-v2`.**
6. **Zero pending legacy `machine_scope` cleanup cursors.**
7. **Zero in-progress `full_audit` v2 descriptors** (settle via `qexp admin repair` under `v1.4.11` before upgrading).

### Rollout steps

1. Run the pre-cutover read-only audit above on every participating machine and settle any findings under `v1.4.11`.
2. Stop agents on **all** participating machines: `qexp agent stop` (passive runners and training processes continue uninterrupted).
3. Upgrade every machine: `python -m pip install --upgrade qqtools==1.4.12`.
4. Start agents on all machines: `qexp agent start` (startup reconciliation atomically quarantines/retires dead prior-epoch leftover `v1.4.11` local `project_io` envelopes when no live worker process is attached, and fails closed if a live worker process is attached or current-epoch records are malformed).
5. Verify with `qexp status --json` and `qexp doctor`.

### Rollback boundary

- **Safe downgrade point (L2):** With all agents stopped, downgrading machines back to `v1.4.11` is safe **only until** the first `v1.4.12` agent or CLI writes a schema-v3 `full_audit` descriptor to `full-audit.current.json`.
- **Post-v3 forward-only point:** Once a Project writes a schema-v3 `full_audit` descriptor, `v1.4.11` rejects v3; recovery is forward-only (`v1.4.12`).

### Historical & fail-closed record guarantees in `v1.4.12`

- Active/current `orphaned` Attempts, new `orphaned` writes, and unknown Attempt phases **fail closed**.
- Retired historical non-current `orphaned` Attempts detached by prior `qexp retry` remain **read-only inspectable** in offline audit views without crashing unrelated Tasks.
- Already-recovered `running`/`succeeded`/`failed`/`cancelled` Attempts retaining historical `orphaned_at` + `recovered_at` remain **valid and readable**.
- Normal `v1.4.11` Attempts with `orphaned_at: None` are accepted transparently (omitted on new writes).
- `claimed` Attempts with non-null `orphaned_at` remain **blocked from auto-requeue** (`launch_evidence_conflict`).
- Historical terminal Tasks with legacy `placement_policy`/`placement_runtime` remain **permanently decoded and retryable** (`qexp_runtime_spec.md` permanent terminal codec rule).
- Completed `full_audit` schema-v2 descriptors (frozen 9-phase v2 layout) are recognized as valid read-only ancestors for atomic v2->v3 supersession; pointer repair writes each descriptor's own `schema_version`.

## Rolling upgrade note for `qexp cancel --supersede-attempt` (L1)

Normal rolling upgrades (`pip install --upgrade` + `qexp agent restart`) are L1-safe: no automatic
agent or scheduler path produces a cancel-superseded Task. Invoking the explicit opt-in operator
command `qexp cancel <task-id> --supersede-attempt <attempt-id>` creates a `cancelled` Task whose
historical Attempt remains `starting` or `running` (or later settles independently on a returning
host). Before invoking `qexp cancel --supersede-attempt` on a shared Project or Group, upgrade
active peer agents and CLIs first so peer `worker_remove_v2`, `wait`, `show`, `logs`, and `task list`
readers recognize cancel-superseded ownership cleanly instead of failing closed on older `1.4.8`
coherence checks.

Additive incarnation provenance (`owner_registration_generation` / `owner_runtime_instance_id` on
claims) and optional adoption forensic provenance (`adopted_from_generation`,
`adopted_from_runtime_instance_id`, `adopted_at` on `registration.json`) are strictly L1-safe.
`1.4.9+` writers and `1.4.8` lease renewals preserve `adopted_from_*`; if a downgraded `1.4.8`
client performs same-owner re-enrollment, it may omit `adopted_from_*` without affecting
registration validity, machine liveness, or ownership detection.

## Coordinated observation upgrade from 1.4.7 to 1.4.8

The owner approved L2 for `QQTOOLS-COMPAT-0039`. The released writer can advance Task
truth without preserving the new observation publication contract. Mixed active
writers could therefore leave an apparently current index with missing Tasks.
The new required capability fences returning 1.4.7 writers. Rolling activation is
unsafe because it would also prevent old agents from supervising upgraded Projects.

Run each step on **every participating machine** before moving to the next step.

1. Suspend submissions and recovery commands, stop automatic agent restarts, run
   `qexp agent stop`, and let residual Project I/O workers exit. Leave running training
   processes and their passive runners alone. A runner can finish during this window
   and publish its machine-local exit record for reconciliation on restart.
2. Run `python -m pip install --upgrade qqtools==1.4.8` on all machines, including
   hosts that run standalone qexp commands. Keep old agents and clients stopped.
3. Run `qexp admin upgrade advance --enable-task-events-v2 --format json` once per
   MachineRuntime. It holds local scheduler authority and cannot verify remote
   processes. It visits all locally registered Projects, including disabled ones.
   It also checks the local registration transaction under the registry lock.
   An interrupted first enrollment can leave a Project only in this journal.
   The coordinator verifies and upgrades that root once, preserving the journal
   for normal agent startup recovery. The report identifies these roots with
   `discovery_source: registration_transaction`. Projects absent from both the
   registry and journal on every machine are outside discovery. The command reports
   each result and exits nonzero on incomplete coverage. Restore missing mounts,
   resolve identity or protocol errors and retry the same command after contention
   or interruption. A completed Project keeps its generation on replay. Never edit
   schema capabilities manually or roll back a converted Project to an old writer.
4. Once all machines report `all_roots_complete`, run `qexp agent start` and resume
   submissions. Inspect `qexp admin upgrade status --format json` and `qexp agent status`.
   Confirm the original Attempt outcome for work that finished while agents were down.
   For this command, `all_roots_complete` covers the observation cutover only.
   Projects awaiting ranked activation still show `pending` and `admission_blocked`
   with a `legacy` or `activating` ranked state. Restart agents to resume that work.

The coordinator accepts format 7 with `task-events-v1` or no observation capability.
It preserves ranked, pre-ranked and interrupted ranked activation state. Under the
exclusive Project schema lock it first invalidates the old observation generation,
then atomically replaces the capability with `task-events-v2`. It reads no Task
inventory. Unknown or contradictory capabilities block that Project. Ordinary
readers and writers require both `task-events-v2` and `ranked-queue-v1`.
Background repair rebuilds observation after restart. Indexed queries may remain
unavailable while scheduling and terminal reconciliation resume. For the single
local running-Attempt test, the budget from coordinator invocation through restart
and reconciliation is 30 seconds. Fleet coordination, installation, remounts and
background repair are separate from this measured interval.

## Ranked queue activation after the observation upgrade

The earlier `QQTOOLS-COMPAT-0037` L1 scheduling transition remains peer-gated.
Its wire compatibility does not permit mixing v1 and v2 observation writers.

1. **Fresh roots and admission.** New Projects initialize both capabilities directly.
   The coordinated observation upgrade must complete before automatic or explicit
   ranked activation on existing roots.

2. **Automatic peer-gated `ranked-queue-v1` activation:**
   - Ordinary `1.5.0` readers and writers fail closed in `validate_project_schema()` unless
     `"ranked-queue-v1"` is present in `schema/version.json::required_capabilities`.
   - Upgraded `1.5.0` machine agents automatically inspect all locally registered Projects via
     `agent/upgrade_discovery.py`. Once all active peers registered on a legacy `cursor_v1` Project
     advertise `"ranked-queue-v1"`, the agent automatically executes fenced `ranked-queue-v1`
     activation—converting live non-terminal Tasks to Fork B+ `placement`/`scheduling`, initializing
     `scheduling/rank-authority.json` and `ready_v3/`, and recording pre-activation claim provenance
     under `operations/upgrades/ranked-queue-migrated-claims/`.
   - Historical terminal (`succeeded`, `failed`, `cancelled`) `cursor_v1` Task files remain on disk
     without an offline rewrite and normalize in memory at decode time into Fork B+ `placement` with
     `scheduling = None`.

3. **Explicit operator activation and interrupted-activation recovery:**
   To inspect upgrade status across locally registered Projects or explicitly activate / resume an
   interrupted `"ranked-queue-activating-v1"` Project without waiting for the next background probe:

   ```bash
   qexp admin upgrade status --format json
   qexp admin upgrade advance --project PATH --enable-ranked-queue
   ```

   Pass `--allow-offer-after` to `qexp admin upgrade advance --project PATH --enable-ranked-queue`
   when converting a legacy Project that still holds live Tasks with `offer_after > 0`.

4. **CLI and YAML manifest changes in `1.5.0`:**
   - Fresh `qexp project init` roots initialize `"ranked-queue-v1"`, `scheduling/rank-authority.json`,
     and `ready_v3/` directly with zero legacy `.qexp/indexes/ready/` or `.qexp/operations/availability/`
     scaffolding.
   - `qexp admin migrate` and `qqtools.plugins.qexp.task_id_migration` (`QQTOOLS-COMPAT-0029`) are
     removed. Any pre-`1.4.0` root must complete format-7 conversion on `1.4.0–1.4.6` before
     upgrading to `1.5.0`.
   - `qexp task availability set` and legacy `run`/`clone` flags (`--home-machine`, `--sharing`,
     `--offer-after`, `--fallback-machines`, `--fallback-group`) are removed. Use
     `qexp run [--worker MACHINE...] [--front]`, `qexp clone TARGET [--worker MACHINE...] [--front]`,
     `qexp task placement set TASK (--group-pool | --worker MACHINE...)`,
     `qexp task move TASK (--front | --back)`, and `qexp task pause|resume TASK`.
   - YAML submission manifests use canonical Fork B+ placement
     (`placement: {mode: group | machines, machines: [...]}`). Persisted `1.4.6` ranked
     `operations/submissions/*.json` records remain replay-compatible with `--idempotency-key` and
     in-flight recovery in `1.5.0`.

## Rolling changes to maintenance queue ordering

The optional maintenance ordering and scan fields support L1 machine-rolling
upgrades. This applies only to these fields; follow the separate Project format
and observation procedures above when crossing those boundaries.

- **During rollout**, restart each upgraded Agent so its writers adopt the new
  queue logic. Older writers can discard service order and partial scan
  evidence, in which case upgraded writers rebuild the order and re-verify the
  queue. Finite revisit bounds apply after the last such reset and assume
  continued service turns; a single visit does not guarantee completion.
- **Before downgrading a nearly full queue**, let an upgraded writer drain
  enough entries for the older indented JSON encoding to fit with headroom for
  timestamp and revision growth. Both writers enforce a 512 KiB limit, so
  current compact file size alone does not prove the older writer has space. If
  headroom is uncertain, defer the downgrade and let maintenance drain active
  descriptors normally.

See [retry and service rules](qexp_maintenance.md#retry-and-service-rules)
for the ordering, invalidation, and encoding guarantees.

## Historical L1 `gather-v1` rollout

The following mixed-version and rollback instructions apply only before the
observation cutover. After activation, all clients and agents accessing the
Project must support `task-events-v2`.

`qexp task gather` / `ungather` (`gather-v1`) rolls out as an **L1 machine-rolling** capability
on `ranked-queue-v1` Projects without bumping `schema/version.json::required_capabilities`:

1. **No Project capability bump & `1.4.6` 3-layer non-target readers:**
   - `required_capabilities` stays unchanged, so `1.4.6` peers continue reading and operating on
     the Project without migration, and `QQTOOLS-COMPAT-0037` single-host wire-envelope
     compatibility remains intact (missing Gather capacity fields default conservatively, never
     fabricating permissive admission).
   - `1.4.6+` ranked peers already exclude `task.scheduling.gather.target_machine not in (None, self)`
     across `observe`, `primary_demand`, `quiescence`, and authoritative `claim`.
2. **Target `gather-v1` capability & registration gate:**
   - `qexp task gather <TASK_ID> --worker <MACHINE>` fails closed unless the target Machine passes
     current Project identity and canonical shared root checks, active non-expired registration
     with matching `registration_generation`, active agent state with bounded heartbeat age and
     future clock skew, `"ranked-queue-v1"` + `"gather-v1"` in `agent.json::writer_capabilities`,
     and valid GPU policy evidence.
3. **Upgraded-peer automatic offline recovery:**
   - Bounded maintenance on upgraded peers reconciles abandoned `"arming"` records in
     `scheduling/gathers/<machine>.json`, stale sidecars after old-CLI mutations or claims,
     retired registrations, and confirmed lease expiries (`gather_released_target_offline`), even
     when the target Machine is offline or has 0 free GPUs.
4. **Operational boundaries (sole-upgraded-offline & rollback):**
   - **Sole upgraded Machine offline:** Automatic offline target release requires at least one
     online upgraded peer. If the sole upgraded Machine goes permanently offline while all
     remaining peers are on `1.4.6`, recover by running `qexp task ungather <TASK_ID>` from an
     upgraded CLI.
   - **Downgrade / rollback:** Before downgrading a target Machine `g1` to `1.4.6`, run
     `qexp task ungather <TASK_ID>` for any active Gather targeting `g1`. A `1.4.6` agent cannot
     enforce the `U - w >= W` capacity barrier on itself (though execution authority remains safe).

## Check each machine after an upgrade

Run `qexp status --check` on each host. Exit 0 means the machine can accept
new work and needs no intervention, not that GPUs are free. For a failed
check, read the reason and run `qexp doctor` outside a Project for machine-only
diagnosis. An intentionally inactive host can fail the check without needing repair.

For Project-specific checks use `qexp status --check -p /shared/project` or
`qexp doctor -p /shared/project`. Neither command selects a Project from
`qexp use` or `QEXP_SHARED_ROOT`. Scripts relying on the previous implicit
Doctor selection must pass the intended path explicitly. Use `qexp project status`
for the detailed Project overview, not the machine-first `qexp status`.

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
from a peer, use Group Worker Set membership or `qexp admin retire`.

## Retired 1.4.0 offline Task ID migration (`QQTOOLS-COMPAT-0029`)

The `1.3.35 -> 1.4.0` single-Project offline Task ID converter (`qexp admin migrate` and
`python -m qqtools.plugins.qexp.task_id_migration`) reached its scheduled `1.5.0` purge boundary
and has been removed from `1.5.0`. Installations still on `1.3.35` or pre-format-7 data must
complete the historical `1.3.35` bridge and format-7 conversion using a `1.4.0–1.4.6`
release (and upgrade through `1.4.6`) before upgrading to `1.5.0`. Fresh installations initialize
format-7 `ranked-queue-v1` Projects directly on `1.5.0`.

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

## Recover a degraded ready index (`ready_v3`)

If agent status, `doctor`, or `admin check` reports `ready_v3` or `rank_authority` degradation (such as
orphaned dirty markers, corrupt bucket pages, or missing/out-of-range `rank-authority.json`), qexp
withholds new claims intentionally rather than scheduling inconsistent work.

1. Stop normal clients that access this root. Do not manually delete files under `.qexp/ready_v3/`,
   `.qexp/scheduling/`, or `.qexp/indexes/`.
2. Inspect the failure:

   ```bash
   qexp --project PROJECT_ROOT admin check --format json
   ```

3. If no running Task, active claim, or unfinished control operation requires manual intervention,
   rebuild `ready_v3` and repair `scheduling/rank-authority.json` from durable Task truth:

   ```bash
   qexp --project PROJECT_ROOT admin repair --format json
   ```

   Repeat the same command while `complete=false` and `rerun_required=true`, preserving the
   returned `scope.work_generation`. Stop and investigate an `outcome=blocked` result. Restart the
   machine agent once repair completes with `ready_v3.state: "active"` and `rank_authority.state: "active"`.

4. Restart the machine agent:

   ```bash
   qexp agent restart
   ```

   Restart returns after process replacement. If Project readiness is unverified,
   follow the scoped inspection in the result. Use `qexp project status` from the affected
   Project to inspect its binding and current scheduling evidence.

`admin repair` regenerates `ready_v3` owner manifests, bucket pages, and `scheduling/rank-authority.json`
without creating legacy `.qexp/indexes/ready/` directories or discarding Task or Attempt truth. If repair
reports `blocked`, resolve the listed operation or execution evidence first; do not force-delete it.

On the 1.3.35 bridge, if an upgraded schema-1 full-audit descriptor reports
`legacy_capture_identity_unknown`, repeating the ordinary command deliberately
remains attached to that blocked generation. Inspect the intervention evidence,
then use `qexp --project PROJECT_ROOT admin repair --retry-intervention` to
create a successor audit with a fresh source capture. This preserves the blocked
legacy descriptor as evidence and does not discard Task or Attempt truth.

## Updating CLI scripts for 1.4.x and 1.5.0

| Previous command | Replacement (`1.5.0` canonical surface) |
| --- | --- |
| `run --after TARGET` | `run --depends-on TARGET` |
| `cancel --queued` / `retry --failed` | `cancel @queued` / `retry @failed` |
| Duration options ending in `-seconds` | Drop the suffix. Bare numbers still mean seconds. |
| `admin clean --older-than-days N` | `admin clean --older-than Nd`. The default remains 30 days. |
| Machine-wide commands with `-p PATH` | Remove the Project selector from the invocation, including global options before the command. |
| `task logs ID` | `logs ID` |
| `task attach ID` | Removed in 1.5.0 (use `logs -f ID` or `show -w ID`) |
| `run --home-machine M` / `--sharing ...` / `--fallback-machines M` | `run --worker M` (repeatable) for machine-pinned/subset placement, or omit `--worker` with `--group G` for group-pool placement; add `--front` for front-of-queue ordering |
| `task share ID` / `task unshare ID` / `task offer ID` / `task availability set ID ...` | Retired in 1.5.0; use `task placement set ID --group-pool` or `task placement set ID --worker M...` (plus `task move ID --front\|--back` and `task pause\|resume ID`) |
| `admin migrate PATH ...` | Removed in 1.5.0 (`QQTOOLS-COMPAT-0029` purged; use `1.4.0–1.4.6` for historical pre-format-7 offline conversion, and `admin upgrade advance --project PATH --enable-ranked-queue` for `1.4.6 -> 1.5.0` L1 activation) |
| `task recover-prelaunch`, `project takeover`, `project recover` | `admin unstick`, `admin rebind` (`admin takeover` removed; use `project register PATH --adopt-existing`). Reuse the original target, operation ID and confirmation options. |
| `group config show NAME progress` / `group config set NAME progress` | `group show NAME --progress` / `group set NAME --live-progress` or `--no-live-progress` |
| `group worker add GROUP MACHINE` | `group worker set GROUP MACHINE --add`. Conflicting policy on an existing worker still fails. |
| `agent config idle-job disable` | `agent config idle-job set --disable` |
| `config show agent` / `config set agent` | `agent config show` / `agent config set` with the same options. |
| `config show notifications` / `config set notifications` / `config reset notifications` | `notify show --scope project` / `notify set --scope project` / `notify reset --scope project`. Keep `--scope global` for a global policy. |
| `admin repair identity --dry-run` | `admin check --identity` on the selected MachineRuntime. |
| Ordinary `--machine NAME` | `--expect-machine NAME` to check the local identity. Use `--machine NAME` after `agent init`, `up`, or `admin retire` for their naming or target options. |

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
remain read-tolerant without compatibility shims. Persisted `1.4.6` ranked submission operations retain `--idempotency-key` digest replay
compatibility in `1.5.0` (while retired `--tmux` CLI flags are no longer accepted).

## Submission schema-lock and `1.4.6 -> 1.5.0` idempotency replay

On `1.5.0+`, `validate_project_schema()` and `is_schema_narrow_protocol_active()` require Project
format `7` with `"ranked-queue-v1"` in `schema/version.json::required_capabilities`. Un-activated
`cursor_v1` Projects and Projects carrying the `"ranked-queue-activating-v1"` fence fail closed for
ordinary readers and writers before any mutation.

Active `ranked-queue-v1` writers hold a shared schema lock (`schema_writer_lock(cfg, require_narrow=True)`),
while capability activation (`ranked_queue_activation.py`) and `scheduling/rank-authority.json` repair
hold the exclusive `schema_lock`. Within the shared schema fence:

1. Submission acquires its keyed `idempotency_lock`, optional Project `dependency_lock`, target Group
   lock (when grouped), and sorted Task locks.
2. `ReadyIndex.prepare_submission(...)` pre-validates `MAX_SUBSETS_PER_OWNER` and writes a write-ahead
   dirty marker at `ready_v3/dirty/sub_<operation_id>.json`.
3. `commit_plan.allocated_ranks` reserves a contiguous monotonic `queue_rank` block from
   `scheduling/rank-authority.json` (under leaf `rank_authority.lock`).
4. After `operations/submissions/<operation_id>.json` commits (`state: "committed"`),
   `ReadyIndex.commit_submission(...)` publishes indexable entries under normative `ready_v3` leaf
   lock order (`ready_v3_catalog.lock -> sorted ready_v3_owner -> sorted ready_v3_bucket`), bumps
   `index_revision`, verifies membership, and clears only `sub_<operation_id>.json`.
5. `ReadyIndex.abort_submission(...)` rolls back staged `ready_v3` entries only for proven
   non-committed operations; `committed`, unreadable, or `OutcomeUnknown` submissions are never
   aborted or deleted.

`SubmissionPlanInput` (`runtime/submission_plan.py`) normalizes `qexp run`, `qexp clone`, and
`qexp run -f` into one canonical `raw_request` dict hashed by `semantic_digest()` (`SHA-256` over
compact sorted-key JSON), covering `group`, Fork B+ `tasks` (`placement`, `command`,
`working_directory`, resources, optional `name`/`key`/dependencies/`live_progress`/`env`/non-default
`inherit_env`), `worker_set`, `worker_set_declared`, `position_intent`, and
`default_grouped_placement`. Persisted `operations/submissions/<operation_id>.json` stores
`raw_request_digest`, `resolved_context_digest`, `original_submitting_machine`, `target_group`,
`state`, optional `scheduling_model: "ranked_queue_v1"`, `resolved_context`, `commit_plan`,
`live_progress_selection`, and optional `task_env`.

To prevent `IdempotencyConflict` when retrying `--idempotency-key` or reconciling an in-flight
`v1.4.6` operation after upgrading to `1.5.0`, `submission_request_matches_existing()` enforces a
two-stage check:

1. **Exact digest match:** Return `True` immediately when `existing_digest == effective_request.raw_request_digest`
   (or matches the pre-activation `ranked=False` digest for historical `scheduling_model is None` operations).
2. **Bounded `v1.4.6` semantic + SHA-256 verification (`_matches_v146_persisted_digest`):** Verify
   `target_group`, task count, and canonical Fork B+ `(mode, machines)` placement equivalence (using
   `original_submitting_machine` for `"current"`), then reconstruct the bounded `v1.4.6` `"full"` and
   `"minimal"` raw-request shapes and require exact `SHA-256` equality against `existing_digest`.
   Genuine semantic differences always fail with `IdempotencyConflict`.

## Historical migration support matrix

Installations predating `1.4.0` must finish the released `1.3.35` bridge (using the `admin migrate`
procedures shipped with the `v1.3.35`–`v1.4.6` releases; archived in git history) and convert to
format 7 before upgrading to `1.5.0`. Fresh `1.5.0` Projects initialize format 7 directly.

| Source package and actual data | Direct to 1.3.35 | Direct to 1.4.0 | Procedure and observable completion |
| --- | --- | --- | --- |
| Schema 5, introduced in 1.2.30, still present on disk | Bridge | Via bridge | Drain all participants. Run `admin migrate schema --project PATH --machine NAME --to-schema 6`, then complete the schema-6 activation below. Verify the ready projection with `admin check` before restarting clients. |
| Schema 6 from 1.3.0 onward, missing the 1.3.15 capabilities, no activation journal | Bridge | Via bridge | Run the drained schema-6 activation procedure on `1.3.35` (`check`, `start`, attest on every listed machine, then `resume`). Verify `completed` and a healthy ready projection. |
| Any source carrying an unfinished schema-6 activation | Bridge | Via bridge | Run `admin migrate schema6 status --project PATH --format json`. Use its original activation ID and participant list. Collect missing or newly required attestations. Resume and verify as above. |
| Missing or unfinished 1.3.16–1.3.17 Group member activation | Bridge | Via bridge | Run the `--group-ready-members` activation session on `1.3.35`. Confirm the active projection and a committed submission. |
| Per-Project agent runtime from before 1.3.8, including data retained across later installations | Bridge | Via bridge | Complete per-Project runtime handoff on the owner machine using the `1.3.35` release. |
| Attempt using the standard machine-local log from 1.2.30–1.2.32 | Verified with an independent execution witness and sharing grant; blocked without either | Via bridge | Verify on the execution machine. Completion requires reading the original bytes using top-level `logs` after conversion. |
| Standard private 1.2.30–1.2.32 log with only the released pathname and terminal manifest | Blocked, execution witness unavailable | Via bridge, still blocked until evidence exists | The owner confirmed these installations have no independent witness. Keep the original bytes and reference. Inspect the named Attempt in the migration blocker. |
| Attempt with a custom reference, including a nonstandard name under shared logs | Unsupported for automatic conversion | Unsupported | Report the Task and Attempt. Preserve the reference and logs. The Project cannot obtain log readiness while the reference remains. |
| Current Project from an earlier package, including 1.3.34 with standard shared logs | Supported | Via bridge | Finish 1.3.35 on all machines, including its generation-bound inventory. Verify the original Attempt and log bytes. |
| Project fully prepared by the released 1.3.35 bridge | Already on bridge | Supported | Verify the ready index, read historical output and submit a Task. |
| Batch-era data predating schema 5 | Unsupported | Unsupported | Preserve the archive. The schema-5 converter accepts only the Group/Task/Attempt format. |
