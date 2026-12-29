---
doc_type: spec
status: active
updated_at: 2026-12-26
archived_at:
---

# qexp Product Spec

## Format-7 Clean-Break Cutover (Owner-Approved L3)

The current `qqtools.plugins.qexp` runtime implements the clean-break Format-7 architecture
(`name: "qexp-runtime"`, `format: 7`, `minimum_reader_format: 7` in flat `schema/version.json`)
with zero legacy Format 5/6 or nested-Format-7 runtime fallbacks. Legacy roots fail closed before
mutation (`FailClosedError`); see
[Format-7 Clean-Break Cutover (Owner-Approved L3)](qexp_upgrade_guide.md#format-7-clean-break-cutover-owner-approved-l3)
for the mandatory stop/drain/snapshot/re-init cutover runbook and
[qexp CLI Design §6.4](qexp_cli_design.md#64-visual-language-and-core-command-surface) for the
current CLI surface and visual language.

New Projects initialize flat Format-7 truth (`schema/version.json`, `scheduling/rank-authority/`,
`indexes/ready/`, `indexes/dependency/`, `indexes/observation/`, `obligations/`, and `groups/`/`tasks/`).
Machines register directly. The optional `qexp admin qualify-mount` diagnostic records results in
`project/mount-qualification.json`. Missing or failed diagnostics never block registration or scheduling.
All read-only observation queries run over 6-view shared-FS CoW shards (`obs:00..0f`, zero SQLite)
and fail closed when a projection is unbuilt or degraded; `qexp admin repair` rebuilds projections
from authoritative truth.

## One machine name per MachineRuntime

A MachineRuntime has exactly one machine name, `agent.name`, set by `qexp agent init --machine NAME`.
Every Project registered on that runtime uses it: `qexp project register PATH` and
`qexp project register --from-pool` always enroll under `agent.name`, and the command accepts no
per-Project name. Task `placement.machines`, Group Worker Sets and shared registrations therefore name the
same machine that `qexp ps`, `qexp agent status`, `qexp admin binding` and `qexp run` display.

`qexp agent name --set-to NAME` and `qexp agent config set --name NAME` succeed only when no local
binding uses a different name. To rename a machine with Projects, run `qexp project disable PATH`,
`qexp project drain PATH --wait`, and `qexp project remove PATH` for each affected Project. Rename
the machine, then run `qexp project register PATH` again. Setting the name that every binding
already uses is always allowed.

Replacement hardware that takes over a lost machine initializes under that machine's name
(`qexp agent init --machine g2`) and runs `qexp project register PATH --adopt-existing` for each
expired `g2` registration. A peer that helps without becoming `g2` joins the Group Worker Set
(with `placement.mode = "group"` or `qexp task placement set`), or retires the expired peer with
`qexp admin retire` and retries or cancels its Tasks.
Two hosts using one name in a Project is a machine-level naming collision; the superseded host
removes the Project locally or renames itself once no other bindings remain.

### Bindings frozen under an earlier name

A binding that retains an earlier name after a runtime rename is reported as
`name_mismatch` by `qexp project list`, `qexp admin binding`, `qexp agent status`
and `qexp ps`, with both names and two mutually exclusive repair options. Restore the registered
name with `qexp agent name --set-to NAME` if every local binding uses it. To keep the current name,
disable, drain, and remove the affected Project, then register it again. Until then the agent
keeps supervising its running Attempts and renewing the registration, but admits no new Tasks
for that binding. Project write commands,
`project enable` and `admin rebind` fail with the same guidance; `project disable` and
`project remove` stay available. See [qexp_upgrade_guide.md](qexp_upgrade_guide.md) for historical
release context.

### Explicit remote target workers

`--worker NAME` (repeatable) and YAML `placement: {mode: "machines", machines: [...]}` select any
machine with an `eligible` Project registration (and active Group Worker membership when grouped).
Under strict remote registration admission (Owner Decision O1 = A), both `--dry-run` preview and
committed submission reject missing, retired, or superseded remote target machines with
`error.code = "unregistered_target_machine"` and actionable remediation (`qexp project register`
for missing targets, `qexp project register --adopt-existing` for ineligible existing
registrations, and `qexp machine list`). Lease expiry alone does **not** reject submission:
an expired lease whose durable registration remains `eligible` is accepted, as are valid
`eligible` remote registrations whose agent is currently offline. The submission JSON keeps
`schema_version` 1.

## Retiring an expired peer registration

On a current-format Project, an operator on another registered machine can preview retirement
with `qexp admin retire PATH --machine NAME --plan`. Inspect the generation, lease expiry,
and unresolved work. Resolve active claims and non-terminal Attempts before running
`qexp admin retire PATH --machine NAME --apply PLAN_ID`. A changed registration, competing
reservation, or changed ownership evidence requires a fresh preview. Historical Tasks, Attempts,
logs and machine metadata stay accessible. Once a peer registration is `retired` (or durably `superseded` in shared Project state), terminal
Task cleanup automatically waives that peer's local acknowledgement inside `acknowledgements[NAME]`
(L1-compatible) without waiting for its offline agent. Note that a local machine rename
(`qexp agent name --set-to`) updates local configuration only and does not automatically mark an
old shared registration `superseded`; cleanup waivers require durable evidence of shared
supersession. On return, a fresh enrollment (without a surviving local binding) uses
`qexp project register PATH` to acquire a fresh generation; recovering with a surviving local
binding whose previous generation was retired requires explicit adoption via
`qexp project register PATH --adopt-existing` so a new generation is selected (ordinary
re-registration reuses the existing generation and fails with `generation_already_used`). If it
re-enrolls reusing its old `runtime_root` (`--adopt-existing`), stale local
responsibility-ledger and reservation evidence self-heals against missing Task truth and completed
cleanup tombstones (`tombstones/<task-id>.json`); residual local `<MachineRuntime>/logs/` or
`<MachineRuntime>/evidence/` artifacts for already-tombstoned Tasks do not block enrollment or
execution. Local removal uses `qexp project remove`.

## Format-7 clock capability and local-safe execution

This section supersedes prior statements that every qexp path needs chrony. Qualified clock
capability permits `bounded_lease` for revocable pre-launch coordination; without it, machines that
satisfy Task `placement` (`mode: "group"` or `mode: "machines"`) and Group Worker Set rules may win
`holder_bound` claims. Locks, CAS, fencing, process identity, and local GPU reservations still
serialize initial execution, while time-based cross-machine takeover is deliberately disabled.

Machine-pinned Tasks (`placement: {mode: "machines", machines: [m1]}`) are claimable only by `m1`.
Multi-machine (`placement.machines: [m1, m2, ...]`) and group-pool (`placement: {mode: "group", machines: []}`)
Tasks allow eligible active workers to compete in ranked First-Fit order, and the winning machine's
clock capability decides authority mode. Retarget unclaimed queued Tasks in place with
`qexp task placement set TASK_ID --group-pool` or `qexp task placement set TASK_ID --worker MACHINE...`.
Claim authority selection records `bounded_lease` or `holder_bound` on the claim itself; current
`doctor` and `agent status` outputs do not expose a separate clock provider, full/local-safe
capability, authority mode, or exact clock-blocking reason projection.

## Historical termination diagnostics and retry eligibility

Cleanup and retry authority are separate decisions. Exact terminal convergence
may settle process, claim, and reservation obligations while the historical cause
remains unknown. Current writers never terminate launch-authorized work because a
lease deadline elapsed.

Ordinary `qexp retry TASK_ID --project PATH` permits `failed` Tasks only and fails
closed with `task_not_retryable` for any other phase (including `cancelled`), without
rewriting Task or Attempt history or allocating a successor.

Exit code, heartbeat age, missing cancellation fields, and manually inserted
receipts never grant retry authority. Missing cause history alone does not block
safe cleanup or admission of unrelated work. Ordinary failed retry and
explicit active-Attempt supersession retain their existing contracts.

## 1. Purpose

This document defines the product contract of `qexp`:

1. which real user problem qexp exists to solve
2. how users are expected to operate it across one or several machines
3. which concepts belong in the public mental model
4. which scheduling and recovery behaviors are required
5. what qexp deliberately does not own

Runtime truth layout, locking, claims, leases, fencing, and repair implementation belong
in [qexp_runtime_spec.md](qexp_runtime_spec.md).

## 2. Contract Status

This is the authoritative qexp product contract. The installed implementation uses the
Group, Task, and Attempt model, including cross-machine claims, leases, and fencing.

Where the current runtime spec conflicts with this document, this document defines the
target product behavior and the runtime spec defines the corresponding persistence and
recovery protocol.

Document authority is divided as follows:

- this product spec owns user-visible concepts, command semantics, state semantics, and safety
  requirements
- [`qexp_cli_design.md`](qexp_cli_design.md) owns CLI surface design: story-line evaluation,
  concept tiers, Porcelain/Plumbing/Admin tier rules, option and target grammar, human-output
  rules, help contracts, and CLI conformance checks
- `qexp_runtime_spec.md` owns storage layout and the concrete concurrency, lease, fencing,
  compensation, and repair protocols

Anything marked **Assumption / Unverified** is not a guarantee of the installed version.

## Compatibility policy

Project-wide temporary compatibility lifecycles are registered in
[`compatibility-registry.toml`](../compatibility-registry.toml) and governed by
[`compatibility-governance.md`](../../development/compatibility-governance.md). The registry schedules removal and
purge work; this specification remains authoritative for qexp behavior and protected workflows.

Workflows listed under **Protected workflows**, and workflows explicitly marked as stable in
this specification, are stable public behavior. Experimental workflows are excluded only when
explicitly labeled experimental.

A change is backward incompatible if an existing documented successful workflow:

- becomes invalid;
- requires an additional mandatory user step;
- gains a new prerequisite;
- changes supported persisted-state interpretation; or
- implicitly changes project or agent ownership.

Such changes require an explicit compatibility decision recorded in the relevant requirement
pitch or delivery change description, with explicit approval.

## Protected workflows

- **Additional machines join directly.** After local Agent initialization, a second or later
  machine can run `qexp project register PATH` without coordinating with another host.
  A missing or failed mount report must never block registration, submission, claim, launch
  or retry. Keep lock, identity and fencing checks in place.
  See [ADR-QEXP-0014](../../adr/qexp/0014-direct-registration-and-project-paths.md#direct-registration).
- **Project directory aliases work at CLI input.** Users can initialize, register and select
  a Project through a valid directory symlink, including a linked parent. Save the physical
  Project root and reject a linked `.qexp` control directory.
  See [ADR-QEXP-0014](../../adr/qexp/0014-direct-registration-and-project-paths.md#project-directory-aliases).
- **Agent lifecycle independence:** submit and launch a Task, stop or crash only the machine agent,
  allow the real runner to finish, then start the agent and observe the original Task/Attempt
  terminal outcome without manual repair or a successor launch.
- **New project activation:**
  `qexp agent init --machine NAME -> qexp project init -> qexp project register -> qexp agent start`
- **New project submission and observation:**
  `qexp agent init --machine NAME -> qexp project init -> qexp project register -> qexp run -- <command> -> qexp ps / qexp show @last / qexp logs @last`
  (`qexp run` accepts `-- COMMAND...`, direct `qexp run python ...`, or `qexp run -f MANIFEST`;
  see [`qexp_cli_design.md`](qexp_cli_design.md) §2.4).
- **Format-7 `admin upgrade` inspection boundary:** Without `-p/--project`, `qexp admin upgrade status`
  returns a static `NoActiveUpgrade` response; with an explicit `-p/--project`, it inspects the
  target Project root and fails closed on missing, corrupt, or non-Format-7 roots.

`agent init --machine NAME` initializes or deliberately replaces only the local MachineRuntime identity
and global agent configuration. `project init [PATH]` creates shared Project truth, and `project
register PATH...` enrolls existing Projects in the current runtime. None of these commands starts
the agent. `agent start` waits for current-generation readiness; it never initializes or
enrolls a Project. After MachineRuntime initialization, daemon mode permits startup without
enabled, registered Projects. On-demand mode also permits empty startup without an enabled,
registered Project, suppressing idle exit until an enabled binding is first observed in the local
Project registry (without requiring successful processing of that binding). Machine-only daemon
startup is independent of optional idle work.

After a successful commit, `run` and `clone` request local agent activation only when the
Project binding is enabled and the caller omitted `--no-activate`. Skipping activation for a
disabled binding is a successful submission. No extra flag is required.

## Machine setup, Project enrollment, and image reuse

One local MachineRuntime owns one random runtime ID, one global `agent.name`, one global
residency policy, one Project inventory, and one resource authority. Every Project binding uses
`agent.name` (see [One machine name per MachineRuntime](#one-machine-name-per-machineruntime)).
Names are administrative assertions rather than host attestations.

`qexp agent init --machine NAME [--agent-mode daemon|on_demand]` always means fresh machine setup. The
first invocation creates an identity without prompting. Replacing an existing identity, including
with the same name, requires `--yes` (there is no interactive replacement prompt), creates a new runtime ID, keeps
configuration and inventory, and isolates old bindings and runtime evidence. It never changes
shared registrations, Tasks, claims, or reservations. Verified or ambiguous live local execution
always blocks replacement. Ordinary replacement also requires all recovery and terminal-publication
obligations to be settled.

A successful fresh `init` names the new machine and selected runtime. Its human
result explains that Project enrollment and agent startup are separate steps.
When an initialized Project is available through ordinary Project selection,
the guidance supplies a registration command for that path and runtime.
Otherwise it explains how to initialize and enroll the intended directory.
Successful replacement reports the change in local authority and any retained
archive and unresolved obligations.

Machine identity checks distinguish a fresh runtime from unreadable or malformed identity.
Only a missing identity with no remaining runtime data receives initialization guidance.
A missing identity alongside configuration, inventory, generations, reservations or execution
records is a recovery failure; `init`, including `--yes`, must not treat it as fresh setup.
Empty layout directories and lifecycle lock files alone do not establish prior identity.
A validated pending identity-replacement transaction retains its existing resume path.
Errors identify the affected path and direct access failures to runtime selection, mount and
permission checks, or damaged identity to preservation and recovery of the original identity.
Validation must not synthesize identity or change durable runtime data on these failures.

`qexp admin check --identity` diagnoses the selected MachineRuntime without
requiring a Project or loading Agent configuration. Select the root with
`--machine-runtime-root` or `QEXP_MACHINE_RUNTIME_ROOT`; otherwise the default
machine root is used. The result reports `status`, `runtime_root`, and `issues`
(bounded by `--max-work-items`, 1–64). JSON output uses `--format=json`. Possible statuses are
`fresh`, `healthy`, `host_mismatch`, `corrupt`, `incomplete_replacement`, and `legacy_or_conflict`.
Only `healthy` exits 0 (with `--strict` also requiring empty `issues`); all other statuses exit 1.
`healthy` covers identity, current-generation, binding, and host-continuity checks only. It does
not certify Agent configuration or readiness. The diagnosis makes no filesystem changes.
Automatic identity restoration is unavailable. Project metadata maintenance remains
`qexp --project PATH admin repair`.

`host_mismatch` requires investigation on the original host.
For `incomplete_replacement`, resume the recorded `qexp agent init --machine NAME --yes`
transaction with its original target and policy. Neither result authorizes
copying an archived identity into the current generation or replacing identity
to make the diagnostic pass.

`--detach-old-runtime` is currently disabled and unconditionally fails with
`detach_old_runtime_disabled` (including when confirmation is supplied) until its isolated
archive preservation contract is implemented. Use confirmed identity replacement via
`qexp agent init --machine NAME --yes` instead.

CLI Project directory inputs may contain symlinks in the directory name or its ancestors.
For example, if `/root/proj` links to `/shared/proj`, then `qexp project init /root/proj/lieformer`
and `qexp project register /shared/proj/lieformer` address the same Project. The CLI resolves
the directory before selecting its `.qexp` root. Registration through either spelling is
idempotent. Changing a link later cannot redirect a saved context or registration.
This applies to Project setup, `up`, `use`, shared Project commands with `-p/--project`,
and `QEXP_SHARED_ROOT`. Top-level `qexp status` retains local-only lexical matching.
Dangling links, loops and a symlink at `.qexp` fail with `invalid_project_path`.

`qexp project init [PATH]` creates only shared Project truth and preserves a valid existing Project.
`qexp project register PATH...` and `qexp project register --from-pool` enroll existing Projects
without creating them or starting an agent, always under `agent.name`. The saved inventory
(version 2) is distinct from effective bindings and records stable Project ID, canonical path and
enablement. With `--from-pool`, a missing mount, name mismatch, or registration conflict is
recorded as an entry-specific failure while enrollment continues for remaining entries; explicit
`project register PATH...` fails fast at the first error, retaining earlier successful
registrations without rolling them back.

`qexp project register PATH --adopt-existing` explicitly takes over one registration for this
machine's name that has no active write eligibility. It never replaces an actively eligible
registration. The flag cannot be combined with `--from-pool` or multiple Project paths. Ordinary
registration keeps the existing ownership guard. Both `qexp project register --adopt-existing` and
`qexp up --adopt-existing` disclose prior-registration active claims with an explicit
`active_claims_status` (`verified` vs `unknown`), never presenting an unverified scan as zero
affected claims.

`project list` reports inventory-only, registered, disabled, name-mismatch and conflicting entries. `project
remove ID_OR_PATH` removes an inventory-only entry without mounting or reading the Project. A
current binding retains its existing disable, recovery, reservation, and process-safety checks.
Removal and pool enrollment serialize so a stale selection cannot recreate a removed entry.

For an existing live binding, the registry's `enabled` value is the effective
operator decision. The inventory value is a repairable mirror; it remains reusable
intent only while no live binding exists. Registry and inventory revisions are
independent envelope fields on `project list`. For a binding with an exact
inventory match, `project list` preserves its existing `enabled` field as the
stored inventory value; for a binding without an exact inventory match, it falls
back to `binding.enabled` for `enabled`, returns `inventory_enabled=null`, and
reports `inventory_converged=false`. Each row also includes `effective_enabled`,
`inventory_enabled`, and `inventory_converged`. An inventory-only entry has
`effective_enabled=null`. Human output labels the registry value as effective
and warns on divergence. An unreadable registry is an operational failure and
never falls back to inventory enablement.

`qexp agent name` reads `agent.name`; `qexp agent name --set-to NAME` and `qexp agent config set
--name NAME` update the same locked global value without changing the runtime ID. Either command
fails while a local binding uses another name. The default residency for a new
runtime is `daemon`; `on_demand` is explicit.

The running agent may make an idle registered binding dormant after every service
lane proves quiescence against the same durable Project activity/scope state.
Dormancy only evicts hot machine-local service context. New shared work advances
hints and is found by a cold poll where 4 dormant-binding probes per scheduler
cycle and 64 renewals per selection window are selection caps (not guarantees).
Roster traversal can be $O(N)$, and exclusions, rescan intervals, and contention
preclude an unconditional `ceil(N / 4)` revisit latency guarantee. A stopped
agent is not remotely awakened. New borrow claims remain blocked whenever an
enabled binding is omitted from primary-demand inspection. See
[Binding working set and residency](qexp_runtime_spec.md#binding-working-set-and-residency).

Project activation and binding lifecycle are tracked through the local working set,
`local_wake_turn` wake signals, and Project registry generations. Each binding stays resident
while it has active work or pending obligations and becomes dormant only after all local lanes
prove quiescence against current coverage evidence. Removing a binding updates the local registry
without blocking on the shared Project root. Re-enrolling the same runtime against a matching
`eligible` shared registration renews and reuses its existing `registration_generation` rather
than unconditionally allocating a fresh generation.

`agent start` is detached and idempotent. Its positive `--timeout` defaults to 30 seconds.
Process startup readiness is separate from Project scheduling eligibility: exit 0 and
`ready=true` require a live response from the current runtime generation (`started`,
`already_running`, or `handed_over`) and can coexist with unknown (`null`) or `false`
`projects[].write_eligible` values while telemetry or diagnostics are unobserved or faulted.
Timeout is non-destructive. `agent run` remains foreground; stop and restart preserve
runner and recovery independence.

Recommended reading order:

- Sections 3-5 explain product position, deployment reality, and goals.
- Sections 6-10 define the durable product model and scheduling contract.
- Section 11 grounds the contract in representative workflows and failure cases.
- Sections 12-16 define commands, observation, and operating boundaries.
- Section 17 is the release acceptance gate.

## Breaking Schema Cutover

Format-7 is a clean-break L3 cutover:

- legacy Batch-era, schema-5, schema-6, and nested-Format-7 roots are not migrated in place
- unsupported or malformed schemas fail closed before any agent or mutating command starts
- there is no external offline migration converter; upgrade uses archive-and-reinitialize cutover
- see [Format-7 Clean-Break Cutover (Owner-Approved L3)](qexp_upgrade_guide.md#format-7-clean-break-cutover-owner-approved-l3) for the drained cutover procedure

## 3. Product Summary

`qexp` is a lightweight, project-scoped experiment command queue for a trusted set of GPU
machines.

It is local-first for standalone work and Group-pooled across declared workers:

- an ungrouped Task defaults to the machine from which it is submitted (`placement = {mode: "machines", machines: [<current>]}`)
- a grouped Task defaults to its Group's active Worker Set (`placement = {mode: "group", machines: []}`), or pins to explicit machines via `--worker MACHINE` / `placement: {mode: "machines", machines: [...]}`
- each machine has at most one active global `qexp agent`, serving explicitly registered projects
- process, PID, local launch backend, and GPU reservation remain machine-local; qexp-captured
  Attempt stdout/stderr logs are shared for cross-machine inspection

qexp launches each runner directly from the local agent with an explicit working directory and
the agent's current environment. Execution does not depend on interactive-shell readiness;
`show --watch` and `logs --follow` provide continuous read-only observation over shared truth
and Attempt logs.

It cooperates across machines through ranked First-Fit scheduling:

- Tasks receive monotonic `scheduling.queue_rank` values at submission time (total order `(queue_rank, task_id)`)
- idle eligible agents pull fitting queued Tasks from the Format-7 `ready` CoW projection in ranked First-Fit order
- operators can reorder, pause/resume, or retarget unclaimed queued Tasks in place (`qexp task move`, `qexp task pause|resume`, `qexp task placement set`)
- one globally exclusive claim decides who executes

qexp does not require a central scheduler service and does not act as a remote shell.

It is responsible for:

- submitting one Task
- reliably submitting multiple flat Tasks from a manifest
- organizing Tasks into a bounded Experiment Group
- recording scheduling and execution Attempt history
- running a lightweight local agent
- showing Group, Task, Attempt, machine, and ranked queue state
- cancelling, retrying, reordering, pausing/resuming, and retargeting work
- coordinating multi-machine Group Worker Set and machine-subset placement
- diagnosing and repairing scheduler metadata

It is not responsible for:

- training log formats or metric schemas
- artifact or scientific result management
- source snapshots or Git revision enforcement
- remotely logging into machines or starting their agents
- physical GPU utilization scheduling outside qexp reservations
- a permanent background service unless daemon mode is enabled (the default for new runtimes)
- a general cluster scheduler or workflow DAG engine

## 4. Why This Product Exists

### 4.1 Primary Shared-Filesystem Deployment Model

The primary qexp deployment model is several machines sharing both the project filesystem
and the project scheduling control state. This is a first-class product premise, not an
incidental compatibility scenario.

The shared filesystem carries two different categories of data:

- project code, configs, and user-owned experiment inputs under one common absolute path
- qexp coordination truth under the project-level `.qexp` root

Runtime processes remain local even though code and scheduling truth are shared.

Typical users have:

- about 10 GPU servers, sometimes more
- one project directory mounted at the same absolute path on all machines
- one shared project `.qexp` control root
- one or more registered qexp machine identities per physical server, with one identity for
  each independently scheduled GPU resource pool
- one local agent per registered machine
- machine-local GPU, PID, local launch backend state, and runtime state
- experiment sets containing tens or hundreds of independent commands

The project source is usually edited once on the shared filesystem. Machines execute the
code visible at execution time. qexp does not freeze the source tree.

### 4.2 Why Users SSH and Submit Repeatedly

New machines use daemon mode by default. Operators who do not want a persistent service select
`on_demand` explicitly.

In `on_demand` mode, after a long period without qexp submissions, agents are likely to have
exited. qexp does not promise remote wake-up. The user therefore needs to SSH into each intended
machine and start or wake its agent.

Once the user already has 10 SSH sessions open, submitting one machine-specific manifest
in each session (optionally pinned with `--worker` or `placement: {mode: machines, machines: [current]}`)
is natural and efficient:

```text
g1: qexp run -f runs-g1.yaml --group stage-c1 --worker g1
g2: qexp run -f runs-g2.yaml --group stage-c1 --worker g2
...
g10: qexp run -f runs-g10.yaml --group stage-c1 --worker g10
```

This is not a product failure or an obsolete workflow. It expresses deliberate placement:
each machine executes the Tasks pinned to it while Group observation aggregates all 10 submissions.

### 4.3 Why One Submission Must Also Work

The same user may prefer to submit all 200 Tasks from g1 into a Group Worker Set and then activate
the remaining agents:

```text
g1: submit all work into stage-c1 (workers g1..g10, group-pool placement)
g2...g10: start agents later
```

This should not require 10 public Batch objects or manual reshaping of the experiment.
Agents claim only work they can promptly execute, leaving remaining Tasks queued in monotonic
`queue_rank` order for newly activated workers.

### 4.4 Why Capacity Must Be Pooled and Controlled Dynamically

Machine load is rarely balanced:

- one machine may have a long local queue
- another machine may become idle after finishing earlier work
- agent activation times may differ
- GPU counts and Task GPU requirements may differ

In Format-7 ranked placement:

1. Task **eligibility** (`placement: {mode: "group" | "machines", machines: [...]}`) is orthogonal to
   **logical queue order** (`scheduling.queue_rank` within the canonical scheduling order
   `(role_rank, priority_band, queue_rank, task_id)`).
2. Candidate dispatch uses **First-Fit** across `(role_rank, priority_band, queue_rank, task_id)`
   (Invariant 1): a wide head-of-line Task that does not fit currently unreserved GPUs does not
   block narrower fitting Tasks behind it unless an explicit `Gather` overlay is active.
3. Unclaimed queued Tasks can be reordered, paused/resumed, or retargeted in place without changing
   Task ID, Attempt history, or dependency edges:

```bash
qexp run --front --group stage-c1 -- python urgent.py
qexp task move <task-id> --front
qexp task move <task-id> --back
qexp task pause <task-id>
qexp task resume <task-id>
qexp task placement set <task-id> --group-pool
qexp task placement set <task-id> --worker g2 --worker g3
```

### 4.5 Why Failure Recovery Is Conservative

A missing heartbeat does not prove that a process stopped. The machine may be computing
while disconnected from the shared filesystem or network.

Automatically starting the same Task elsewhere can therefore create duplicate execution
and conflicting side effects. qexp must distinguish:

- an unclaimed queued Task whose pinned worker is unavailable
- a pre-launch claim that can be safely released
- a running Attempt whose process state is unknown

Only a pre-launch claim may be automatically returned to schedulable work after proven expiry, while
an unclaimed queued Task pinned to an offline worker can be retargeted explicitly with
`qexp task placement set`. An ambiguously running durable Attempt retains ownership and blocks
automatic retry. Pre-Format-7 `orphaned` records are retired; see
[qexp_upgrade_guide.md](qexp_upgrade_guide.md#format-7-clean-break-cutover-owner-approved-l3).

## 5. Product Goals

qexp must:

- keep single-Task submission lightweight
- preserve current-machine execution by default for ungrouped Tasks
- let several machine-local submissions populate one Experiment Group
- support one-machine Group submission followed by gradual agent activation
- separate orthogonal placement eligibility (`group` vs `machines`) from monotonic `queue_rank` order
- dispatch eligible Tasks in ranked First-Fit order without head-of-line starvation from wide Tasks
- support in-place reordering, single-Task pause/resume, and placement retargeting for unclaimed queued Tasks
- keep logical Task counts stable across retries
- preserve concrete machine-specific Attempt history
- support later additions to an open Experiment Group
- make dangerous uncertainty visible rather than hiding it behind automatic failover

## 6. Core Mental Model

The public model is:

```text
Project
  -> Experiment Group
       -> Task
            -> Attempt 1
            -> Attempt 2

Machine <- exclusive claim -> active Attempt
```

### 6.1 Experiment Group

An Experiment Group is one clearly bounded logical experiment collection.

It may receive Tasks:

- through multiple commands
- from multiple machines
- at different times
- with group-pool or machine-subset placement

Every published Group accepts later submissions, including while dispatch is paused.

Group is the primary observation and management boundary.

### 6.2 Task

A Task is one logical command that should eventually succeed, fail, be cancelled, or
become blocked pending recovery.

Task identity is stable across retry and in-place queue controls. Task owns:

- command and working directory
- requested qexp GPU count (or CPU slot count on the CPU lane)
- Group membership
- Fork B+ `placement` (`mode: "group" | "machines"`, sorted unique `machines`)
- `scheduling` state (`queue_rank`, `paused`, `paused_at`, optional `gather` overlay)
- dependency edges (`depends_on_task_ids`)
- current Attempt reference

Task does not own a permanent PID, GPU assignment, exit code, or execution machine.

### 6.3 Attempt

An Attempt is one concrete execution of a Task.

Attempt owns:

- attempt number
- assigned machine and GPU IDs
- claim and fencing token
- lease timestamps
- PID, process group, and log references
- start and finish timestamps
- exit code, signal, and terminal reason

Attempt phases (six Attempt phases) are:

```text
claimed | starting | running | succeeded | failed | cancelled
```

The legacy `orphaned` phase is retired in Format-7; legacy roots containing `orphaned` Attempts
fail closed at the Project boundary. See
[qexp_upgrade_guide.md](qexp_upgrade_guide.md#format-7-clean-break-cutover-owner-approved-l3) for
retired-format handling.

`claimed` is pre-launch and revocable through the fenced control protocol. `starting` means
the final launch gate has committed and local process creation is authorized.

Retry authorizes the next Attempt and returns the same Task to the queue (preserving its existing
`queue_rank` and `placement`). The concrete Attempt is created when a machine later claims that Task,
because machine, GPU, claim, and fencing data do not exist before claim.

### 6.4 Machine

A Machine is one registered, independently scheduled GPU resource pool with a local agent
and local runtime. It is a qexp scheduling boundary, not a physical server identity or other
physical machine entity.

One physical server may expose multiple qexp Machines. For example, a server with eight GPUs
may expose two Machines with four GPUs each. Each Machine owns only the GPUs visible and
permitted to that Machine; qexp does not infer the physical server topology, discover GPUs
assigned to other Machines, or coordinate reservations outside the current Machine boundary.

Concurrently active Machines must not expose overlapping underlying GPU resources unless an
external isolation layer guarantees exclusive access. Separate machine identities and local
runtime directories do not by themselves prevent physical GPU oversubscription across
overlapping resource pools.

It owns:

- machine identity
- local agent lifecycle
- local qexp GPU reservations
- local process namespace
- machine heartbeat and snapshots

A Machine may execute ungrouped Tasks pinned to it, grouped Tasks pinned to a machine subset
containing it, and grouped Tasks with `placement.mode = "group"` in Groups where it is an active
Worker.

### 6.5 Submission Operation

A Submission Operation is an internal transaction for safely creating one or more Tasks.
Both command and file modes of `qexp run` use it so single and bulk creation share one atomic
runtime path.

It is not a public management object. Users do not pause, cancel, retry, or monitor work by
submission-operation ID.

It persists:

- a canonical raw-request digest over normalized semantic manifest content and
  submission-affecting CLI arguments (`raw_request_digest` / `semantic_digest`)
- immutable submission plan references covering the original submitting machine, resolved
  Task specifications and IDs, target Group, placement constraints, and Worker Set change
  plan

### 6.6 MachineRuntime and Machine Agent

`MachineRuntime` is the disposable, machine-local resource authority for one qexp Machine.
It owns the unified visible GPU reservation set, process supervision, local recovery
evidence, machine scheduler lock, project registry, and cross-project scheduling cursor. It is
not a project control plane: each bound project's `.qexp` remains authoritative for its Tasks,
Groups, Attempts, claims, leases, fencing tokens, logs, and terminal transitions.

A machine agent binds explicitly registered projects to that one resource authority. A project
binding contains the stable project ID from `project/identity.json`, canonical shared root, the
machine name (always the runtime's `agent.name`), and persistent `enabled` state. The registry has no Task copies,
commands, environments, credentials, or project lifecycle truth. Its observable state is:

- `enabled`: the binding may supply new candidates;
- `draining`: the binding is disabled but local Attempts, reservations, process evidence, or
  pending terminal writes still require supervision;
- `disabled`: the binding is disabled and has no such local blockers.

Disable excludes the binding from subsequent global-agent scheduling cycles while preserving
supervision and convergence. Removal requires `disabled` and no local blockers; it never
force-removes a project with active evidence. After terminal truth converges, machine-local
execution evidence is consumed rather than retained as history; successful removal deletes the
binding's disposable local runtime partition.

The default machine runtime root is `~/.qqtools/qexp-machine/`. Every global-agent path resolves
the same root from `QEXP_MACHINE_RUNTIME_ROOT` when set, otherwise that default. Path resolution
is read-only; scheduling and registry mutations create and validate
the writable layout on demand. The resolver rejects a project `.qexp` root; deployment must not
place it on a shared control filesystem. The shared scheduler lock is held for the agent lifetime,
so no second qexp agent can acquire local GPU scheduling authority.

Machine-local execution records use `(stable_project_id, task_id, attempt_id)` as their identity;
project-local IDs alone are insufficient. Within each local admission layer, the machine agent uses
deterministic unweighted round-robin over enabled bindings sorted by stable project ID. The primary
layer is considered before borrow; a project with no eligible candidate, no fitting capacity, or a
failed project-level claim does not block the remainder of its layer. Project-level eligibility and
fenced claim protocols remain the final authority.

#### Agent diagnostics and local log rotation

Each agent startup attempt has one instance ID shared by its launcher, lifecycle status, and
diagnostic record. The managed agent log resides at `<MachineRuntime>/logs/agent.log`. Detached
launcher stdout/stderr are redirected to `DEVNULL`; the managed log writer records startup and
shutdown lines directly to `agent.log` with owner-only directory and regular-file validation.
Foreground `agent run` keeps its terminal streams and writes the same managed lifecycle lines.

The machine-global `agent.log_max_bytes` setting defaults to 10 MiB and accepts an integer byte
count or an integer with `K`, `M`, `G`, `KiB`, `MiB`, or `GiB`, inclusively bounded from 64 KiB
through 1 GiB (`AgentConfig.log_max_bytes`).
`qexp agent config set --log-max-size SIZE` changes the next daemon launch; it does not restart a
running agent, and an idempotent `agent start` keeps the running instance's effective value.
`qexp agent config show` exposes `configured_log_max_bytes` and, only when live daemon telemetry
is readable and verified, `effective_log_max_bytes` (when config is missing,
`qexp agent config show --json` returns only `{"config": null}`). Rotation checks on write and
renames the active `agent.log` to `agent.log.1` via atomic replace before opening a new `agent.log`.
The threshold is a trigger, not a strict cap.

`qexp agent status` exposes bounded agent health and lifecycle telemetry (`lifecycle_state`,
`process_alive`, `instance_id`, `pid`, `boot_id`, `telemetry_coverage`, `summary_health_state`,
`sample_seq`, `lanes`, `gpu_probe`, `active_fault_count`, `overflow_count`, `idle_summary`,
`projects`, `coverage`, and `reasons`). When terminal evidence is missing or telemetry cannot be
verified, `agent status` reports `process_alive: false` with `telemetry_coverage: "unavailable"`
(or `"partial"`), `summary_health_state: "unknown"`, and unverified coverage; qexp does not infer
OOM, signal, exit code, or exit time from a vanished PID or stale heartbeat.

SIGTERM and SIGINT request orderly agent shutdown in both detached and foreground modes.
`AgentRunResult` records `stop_reason` (`signal_term` or `signal_int`), `handled_signal`, and
`sighup_count` (the published instance payload contains `stop_reason` and `handled_signal`).
SIGHUP increments `sighup_count` without terminating the agent and is not a
configuration-reload request. Shutdown retains running Attempt ownership and does not terminate
training processes.

Diagnostic capture and persistence are best effort. Failure is visible as degraded or unavailable
coverage but never grants scheduler authority, changes Attempt or reservation ownership, signals a
runner, or changes readiness and command exit-code semantics. Agent stop, crash, and restart retain
the protected lifecycle-independence workflow.

#### Blocking Project I/O isolation

The machine agent isolates shared Project filesystem work in a persistent four-slot QXP2 worker
pool. Within the supported two-hung-worker envelope, a blocked Project must not block the
controller, retain a transient machine-wide lock across shared I/O, or starve eligible responsive
peers. With a finite eligible roster and returning healthy operations, primary scheduling,
supervision, and background work receive fair service opportunities. Successful completion
additionally requires a finite transaction chain and sufficiently stable shared revisions. The
MachineRuntime filesystem and process table must remain responsive, at least two logical CPUs must
remain available, and peers must be resident or discovered through the existing local working-set
and wake contract.

There is no fixed service-completion bound independent of healthy workload, recovery size, or
request count. Registration is not capped to manufacture such a bound. Local process safety and
pre-launch lease-safe-deadline actions continue independently of worker availability; queued renewal
is not proof of renewed authority, and fairness does not guarantee every pre-launch lease survives
overload.

The mandatory latency qualification is a real-agent scenario with two blocked bindings and one
eligible, already recovered healthy binding B. B has one primary candidate, sufficient local
capacity, and a registration renewal or bounded pre-launch lease renewal due (or active running
supervision). B may already have one responsive background request in flight at the measurement
start. Each complete B worker invocation over the reused pool slot, including Project-lock waits,
mutation, applicable notification work, and result publication, returns within two seconds. From
the instant both foreground services are eligible and due, exact primary claim/admission and
application of the due renewal or supervision result must both complete within 15 seconds at the
default five-second loop interval. At other intervals the qualification bound is three intervals with
a 15-second floor. Queuing a request does not count as completion; training launch is verified
separately. This is a qualification workload, not a universal latency guarantee. Cold startup,
activation, cancellation, terminal recovery, and many-Project operation retain their functional
and isolation requirements and require separate measured validation.

This distinction was explicitly approved on 2026-09-29, replacing the feature's earlier
load-independent 15-second wording. It does not relax readiness, claim exclusivity, capacity
accounting, cancellation grace, running-workload continuity, or recovery safety. Acceptance still
requires real-agent qualification; a specification update is not passing validation evidence.

The supported envelope is at most two simultaneously non-returning Project I/O workers per
MachineRuntime. The fixed worker capacity is four, with at most one live request for one exact
`(runtime_id, project_id, registration_generation)` binding; a fifth worker is never created.
See the `PoolHealthSnapshot` envelope classification below for the exact `degraded`/`exceeded`/
`unknown` predicates (three overdue workers alone yield `degraded`). When capacity is exhausted,
qexp preserves fencing, process evidence, and conservative resource accounting, but no longer
promises peer progress through available worker capacity. Ordinary healthy-work queueing does not
by itself mean that the hung-worker envelope is exceeded. A request becomes overdue after ten
seconds; overdue is a diagnostic state, not proof of cancellation, process exit, or an uncommitted
shared mutation.

The controller retains machine-local policy and capacity authority. It prepares a typed QXP2
request, releases every transient machine-local critical-section lock, and dispatches it to an
available persistent worker slot with epoch fencing.
The agent retains its lifetime machine-ownership lock, but the controller never synchronously waits
for a worker under that ownership and the worker never acquires it. The worker may use the existing
Project transactions and Project locks required by that one operation, but it cannot allocate or
release local GPU/CPU capacity or enqueue successor work. Claiming therefore uses a split protocol:
isolated observation, a controller-owned provisional resource responsibility, an isolated fenced
shared claim/Attempt mutation, then exact result or durable-evidence reconciliation. Timeout, missing
output, worker exit, stale output, stop, or restart never releases an ambiguous responsibility by
itself.

Project-visible stop snapshots use the same isolated worker boundary. Agent cleanup never falls
back to controller-side Project writes or an unbounded thread-pool join. After ordinary workers
are fenced, a short stop-publication epoch uses only remaining executor slots; a blocked binding
may make that cleanup step fail, but it cannot prevent responsive peers from receiving their final
snapshot or prevent machine-local stopped status and diagnostics from being attempted.

Application-progress projection remains a background service dispatched via `PublishProgress`.
Bounded admission and arbiter continuation credit ensure initial progress does not wait behind an
entire repeating maintenance rotation, while a continuously updating producer cannot starve
recovery or maintenance.

User-relevant truth remains in the shared Project root: Tasks, Attempts, Submissions, claims,
Groups, experiment history, execution machine, GPU assignment, and start/end facts. The
MachineRuntime contains only disposable executor requests, process ownership, provisional capacity,
and derived diagnostics. It uses bounded atomic JSON, not SQLite, and must not be copied between
Machines or treated as a reconstruction source for shared truth.

Task observation-index rebuilding and obsolete-generation cleanup use the same
isolated Project-I/O admission as scheduling and other maintenance. A blocked
Project cannot hold the controller in an index read or cleanup syscall. Existing
shared build checkpoints survive agent restart; no new pagination format,
user migration step, or machine-local copy of Task history is introduced.
The isolated registration service retains automatic reactivation for an expired
registration still owned by the exact same Machine/runtime and generation.
It cannot overwrite a successor registration or revive an incompatible historical Attempt;
Attempt recovery remains a separate fenced operation.

Internally, the four-slot worker pool tracks a `PoolHealthSnapshot` (protocol version, executor
epoch and active mode, capacity, supported hang limit, active/idle/overdue/foreign-occupied/unreaped
slot counts, buffered events, free slot count, `healthy | degraded | exceeded | unknown` envelope,
oldest overdue timestamp, blocking Project IDs, and per-slot diagnostics). The envelope describes
health, worker and slot counts describe activity, and neither signal alone establishes whether the
executor is quiescent. `unknown` holds when a final fence is pending on an inactive epoch;
`exceeded` holds when `free_slot_count == 0` and combined `overdue + foreign_occupied + unreaped`
workers reach the pool capacity (4); `degraded` holds when `overdue + foreign_occupied > 0`;
otherwise the envelope is `healthy`.

`qexp agent status --format json` publishes the bounded `AgentStatusView` telemetry envelope
(`lifecycle_state`, `process_alive`, `instance_id`, `pid`, `boot_id`, `telemetry_coverage`,
`summary_health_state`, `progress_evidence_stale`, `sample_seq`, `lanes`, `gpu_probe`,
`active_fault_count`, `overflow_count`, `idle_summary`, `projects`, `coverage`, and `reasons`)
rather than exposing raw internal pool structs.

Startup readiness reflects verified `ACTIVE` live-owner process startup, independent of per-Project
telemetry convergence or scheduling eligibility: an overdue Project does not prevent `agent start`
from reporting process readiness once the detached daemon reaches `ACTIVE`, while the agent reports
the degraded/blocking Project in `agent status` / `agent diagnostics` and continues serving healthy
peers. Quiescence is evaluated independently from the health envelope. Prepared requests,
active workers, published but unconsumed results, exit-unverified or unreaped workers, an inactive
epoch, and unknown reconciliation all prevent on-demand idle exit, including when the health
envelope is `healthy`. Only an active verified epoch with no unresolved transport work is
quiescent. Disablement blocks new scheduling and maintenance admission for that binding but does
not cancel a blocked syscall, discard process evidence, release ambiguous capacity, or suppress
supervision/recovery for existing Attempts.

### 6.7 Machine GPU Admission Policy

One MachineRuntime owns one persistent GPU admission policy shared by every registered Project.
Operators inspect and change it without project context:

```bash
qexp gpus
qexp gpus 0,2,3
qexp gpus none
qexp gpus all
```

`qexp gpus ID,...` accepts a strict comma-separated list of unique, nonnegative integer device IDs.
`qexp gpus none` deliberately permits no GPU work. `qexp gpus all` removes the explicit override and exposes
the agent's inherited `QEXP_VISIBLE_GPUS` value when nonempty, otherwise automatic discovery.
`--expected-revision` is available on mutating `qexp gpus <spec>` calls for compare-and-swap automation.

The operator-facing sets are:

- **configured GPUs**: IDs in an explicit persisted or inherited allowlist;
- **discovered GPUs**: IDs returned by the local hardware inventory;
- **visible GPUs**: configured intersect discovered for an allowlist, or discovered in automatic
  mode;
- **reserved GPUs**: IDs held by active or unresolved local responsibilities / qexp reservations; and
- **draining GPUs**: reserved IDs that are no longer visible.

Removing a GPU stops later admission but does not signal, migrate, restart, or rewrite an already
authorized Attempt. Its reservation remains authoritative until ordinary terminal reconciliation
or verified cleanup releases it. Adding a discovered GPU makes it eligible on the next scheduling
cycle. `unreserved` continues to mean visible and not reserved by qexp; it does not prove physical
idleness or account for processes outside qexp.

The policy is machine-local static admission configuration, not Project truth, a physical GPU
utilization detector, or a Group Worker Set control. Every Project bound to the MachineRuntime
observes the same policy.

## 7. No Public Batch Entity

`qexp run -f` (`--file`) is the manifest input mode. It means:

> Reliably validate and submit multiple independent Tasks.

It does not create a public Batch ID.

Rules:

- new Tasks have no public `batch_id`
- Tasks submitted by one invocation do not form a permanent user-visible subgroup
- one invocation must still be atomic from the scheduler's visibility perspective
- interrupted bulk submission must be recoverable and idempotent
- file input must not make command input more complex

Old Batch records are not inspectable through the new product. The new implementation
must reject unsupported old schema instead of preserving a legacy Batch surface.

## 8. Experiment Group Lifecycle

All Groups accept new Tasks. Active dispatch permits claims. Paused dispatch holds
queued work and allows running Attempts to continue. Operators taking a final
cohort snapshot must coordinate all submitting clients.

All published Groups remain visible in `qexp group list` regardless of age or inactivity; there is
no 7-day auto-eviction producer or default listing visibility cutoff (Owner Decision O3 = A).
`qexp group wake <group>` records an activity hint, preserves dispatch state, and creates no Task.

Derived work labels are:

- `active`: at least one current Task is queued or running
- `settled`: every current Task is terminal and no Task is blocked
- `blocked`: at least one Task has unresolved execution safety

`settled` does not imply success; a settled Group may contain failed or cancelled Tasks.
A settled Group accepts new work. Adding later control experiments makes it active again.

Required operations:

```bash
qexp group wake <group>
qexp group pause <group>
qexp group resume <group>
qexp group cancel <group>
qexp group cancel <group> --all
qexp group retry <group>
```

Default Group cancellation cancels current queued Tasks and allows running Attempts to
finish. The operation targets the Group membership snapshot captured when cancellation
starts. It does not cancel Tasks appended later and does not permanently change Group
dispatch state. Group cancellation and Worker removal require the full spelling
`--all` to request termination of running work. Pause the Group to hold subsequent Tasks in the queue.

Pause and cancellation must linearize against process launch through one shared-state
transition. For a pre-launch Attempt in `claimed`, exactly one outcome wins:

- if a pause or cancellation barrier commits first, launch authorization fails, the
  Attempt becomes cancelled, and its claim and provisional GPU reservation are released
- if `claimed -> starting` commits first, the Attempt is durably authorized to launch; a
  later pause lets it proceed, while cancellation applies the requested running policy

`starting` means durably authorized to create the local process. The owning agent must
perform this fenced transition immediately before process creation. It must not implement
the launch gate as an unfenced read followed by a local launch.

Attempt timing distinguishes authorization, local creation and shared confirmation:

- `launch_authorized_at` records the successful fenced launch gate;
- `process_created_at` records successful guardian creation by the passive Runner;
- `running_at` records the owning Agent accepting the fenced registration into shared running truth.

Human-facing execution duration is measured from `process_created_at` to `finished_at`. If that
creation time is unavailable, it may use `running_at`; it must never use `claimed_at`, which also
includes reservation and launch delay. Historical or unverified Attempts without either start
record display an unavailable duration.

## 9. Format-7 Ranked Placement and Queue Controls

### 9.1 Submission Placement & Manifest Policy

Recommended manifest shape:

```yaml
group:
  name: stage-c1
  workers: [g1, g2, g3, g4]

defaults:
  placement:
    mode: group

tasks:
  - name: exp-001
    command: ["python", "entry.py", "--config", "exp001.yaml"]

  - name: pinned-control
    placement:
      mode: machines
      machines: [g1]
    command: ["python", "entry.py", "--config", "pinned.yaml"]
```

Placement rules and defaults:

- `--group` overrides `group.name`; omission of both means an ungrouped standalone submission
- a manifest `group` configuration block may identify the Group and configure its initial or
  additional Worker Set
- `group.workers` is the only manifest Worker Set input; root `workers` and
  `defaults.placement.workers` are invalid
- Fork B+ Task placement uses `placement: {mode: "group" | "machines", machines: list[str]}`:
  - `mode == "group"` requires a non-null `group_name` and `machines == []` (or omitted in YAML); any active Worker in the Group Worker Set is eligible
  - `mode == "machines"` requires a non-empty sorted unique list of machine names; when grouped, every listed machine must belong to the Group's planned active Worker Set; when ungrouped, remote targets must have an `eligible` current-generation Project registration (missing, `retired`, or `superseded` remote targets are rejected), while under the frozen O1 local self-submission exception a missing shared self-registration is permitted when the submitting machine has an enabled local binding (a `retired` or `superseded` local registration is still rejected)
- omitted `placement` defaults to `{"mode": "group", "machines": []}` for grouped submissions and `{"mode": "machines", "machines": [<submitting_machine>]}` for ungrouped submissions
- `"current"` inside `placement.machines` resolves to the verified submitting machine
- `tasks[i].placement` overrides `defaults.placement` (and may specify `machines: [...]` alone when `defaults.placement.mode == "machines"`)
- CLI repeatable `--worker MACHINE` overrides Task placement to `{"mode": "machines", "machines": sorted(unique(workers))}` across single-command, `clone`, and `-f` manifest modes
- removed legacy `cursor_v1` placement keys (`home_machine`, `sharing`, `sharing_mode`, `fallback_machines`, `offer_after_seconds`) and CLI flags (`--home-machine`, `--sharing`, `--offer-after`, `--fallback-machines`, `--fallback-group`) are rejected before Project mutation

Effective dispatch eligibility (`effective_dispatch_eligibility(task, group, machine)`) is the intersection of:

- `task.phase == "queued"`, `not task.scheduling.paused`, no cancellation request, and `active_claim is None`
- when grouped: Group `dispatch_state == "active"`, `machine` is an `active` Group Worker, and `requested_gpus` fits any finite `gpu_limit_gpus`
- `base_placement(task).allows_machine(machine)` (`True` for `mode == "group"`, or `machine in placement.machines`)
- no active temporary `Gather` overlay (`scheduling.gather`) targeting a different machine

### 9.2 Monotonic `queue_rank`, First-Fit, and Single-Task Pause

Every live ranked Task carries `scheduling: {queue_rank: int, ready_generation: int, paused: bool, paused_at: str | null, gather: {gather_id: str, target_machine: str, generation: int} | null}` (plus sparse `expedited: bool`, omitted on disk when `False`; see §9.2.1):

- **Logical queue order:** `scheduling/rank-authority/` allocates monotonic signed integer `queue_rank` blocks at submission commit (`max_rank + 1 .. max_rank + k` by default, or `min_rank - k .. min_rank - 1` with `--front` preserving intra-batch input order). Within the same `(role_rank, priority_band)`, candidate ordering is `(queue_rank, task_id)`.
- **First-Fit candidate selection (Invariant 1):** Candidate selection traverses eligible `(owner_key, eligibility_key, lane, width)` buckets in `indexes/ready/` across populated widths `1 .. free_capacity` and picks the minimum `(role_rank, priority_band, queue_rank, task_id)` whose dependency gate is `ready`. Wide head-of-line Tasks (`width > free_capacity`) do not block narrower fitting Tasks behind them unless an explicit `Gather` overlay is active.
- **Single-Task pause:** `scheduling.paused = True` (with `paused_at` UTC timestamp) applies strictly to unclaimed `queued` Tasks—never to claimed, starting, running, or terminal Tasks. The Task cell linearizes the scheduling state update and advances `ready_generation`; projections are fenced before authoritative commit and published afterward so paused Tasks are retired from `indexes/ready/` while keeping their `queue_rank`. Resuming clears `paused`/`paused_at`, advances `ready_generation`, and re-publishes the Task at its original `queue_rank`.

#### 9.2.1 Queue Priority (Group Priority and Single-Task Expedite)

`qexp` expresses persistent scheduling urgency and one-shot overrides with two orthogonal fields while retaining `queue_rank`:

| Level | Field | Values / Default | Semantics |
| --- | --- | --- | --- |
| Group | `priority` | `low` \| `normal` \| `high` (default `normal`) | Applies to existing and future non-expedited queued Tasks in the Group without rewriting member Tasks. |
| Task | `scheduling.expedited` | `bool` (default `False`) | Single-Task cross-Group urgency flag; overrides Group priority until explicitly cleared. Preserved across `retry`, `move`, `pause`/`resume`, `placement set`, and `gather`/`ungather`; `clone` defaults to `False` unless `--expedite` is passed. |

Canonical scheduling total order within each `(Project, Machine, lane)`:

```text
(role_rank, priority_band, queue_rank, task_id)
```

- `role_rank`: `0` (`primary`), `1` (`borrow`) — unchanged outermost boundary. An expedited `borrow` Task never preempts or creates `primary_demand` against any `primary` Task.
- `priority_band`: `0` (`expedited`), `1` (`high`), `2` (`normal`, including ungrouped `standalone` / `machine.<M>` Tasks), `3` (`low`).
- `queue_rank`: ascending signed integer (`--front` / `--back` / `task move` order within the same band).
- `task_id`: ascending lexicographical tie-breaker.

Product boundaries:

- **Non-preemptive:** Affects only committed, unclaimed `queued` Tasks; running Attempts are untouched.
- **Orthogonal to First-Fit and Gather:** High-priority or expedited wide Tasks still obey First-Fit and do not block narrower fitting Tasks; waiting for GPUs continues to use `qexp task gather`.
- **Static and deterministic:** No dynamic aging, fair-share, or cross-Project priority. Starvation of lower bands under sustained higher-priority load is an accepted property of strict static priority.
- **Selection-snapshot consistency:** Ordering is enforced on the verified `QueueEngine` snapshot; a concurrent Group priority change does not invalidate an already-selected Claim in flight.

See [qexp_runtime_spec.md](qexp_runtime_spec.md#116-queue-priority-and-sparse-format-7-encoding) for Format-7 sparse encoding and locking, and [qexp_cli_design.md](qexp_cli_design.md#65-queue-priority-output-contracts) for CLI flags and output contracts.

### 9.3 In-Place Unclaimed Queue Controls

Post-submission queue controls mutate only committed, unclaimed `queued` Tasks in place without changing Task ID, Attempt history, or dependency edges (and never migrate or stop a running Attempt):

- `qexp task move <targets...> --front [--dry-run]` allocates a contiguous front rank block (`min_rank - k .. min_rank - 1`). Explicit Task targets preserve their explicit argument order in the allocated block, whereas `@queued` bulk selection sorts matched Tasks by existing `(queue_rank, task_id)` order first.
- `qexp task move <targets...> --back [--dry-run]` allocates a contiguous back rank block (`max_rank + 1 .. max_rank + k`), preserving explicit argument order for explicit targets and `(queue_rank, task_id)` order for `@queued`.
- `qexp task pause <targets...> [--dry-run]` marks unclaimed queued Tasks paused, advances `ready_generation`, and triggers recoverable removal from `indexes/ready/`.
- `qexp task resume <targets...> [--dry-run]` clears single-Task pause, advances `ready_generation`, and triggers recoverable re-publication into `indexes/ready/` at the unchanged `queue_rank`.
- `qexp task placement set <targets...> (--group-pool | --worker MACHINE...) [--dry-run]` updates `placement` in place while preserving `queue_rank`, `paused`, and `expedited`, advancing `ready_generation` on the Task cell and publishing updated `indexes/ready/` bucket membership afterward (not as a single cross-index atomic rename; `--group-pool` requires grouped Tasks).
- `qexp task expedite <targets...> [--clear] [--dry-run]` sets or clears `scheduling.expedited` on committed, unclaimed `queued` Tasks while preserving `queue_rank`, `paused`, `placement`, and `gather`. Accepts explicit Task IDs, proven-unique prefixes, or `@last`; rejects phase handles (including `@queued`). `--dry-run` is strictly read-only.
- `qexp task gather <TASK_ID> --worker <MACHINE> [--dry-run]` and `qexp task ungather <TASK_ID> [--dry-run]` attach or release a Project-scoped single-Machine Gather overlay without modifying durable `placement` or `queue_rank` (§9.3.1).

All four queue-rank/placement controls support `@queued` bulk selection (filtered to unclaimed queued Tasks), `--dry-run` preview, and `--format json` (`OutputKind.TASK_QUEUE_CONTROL`). `task gather` and `task ungather` use single-target write resolution (`mode="write"`: exact ID, proven-unique prefix, or `@last`; no names, globs, or `@queued`). Gather and ungather receipts preserve durable Task placement details alongside `queue --worker`.

### 9.3.1 Project-Scoped Single-Machine `Gather` Overlay

Under First-Fit in Queue Order (§9.2), a wide GPU Task (`requested_gpus = W > 1`) can wait indefinitely behind a continuous stream of narrower GPU Tasks. `qexp task gather <TASK_ID> --worker <MACHINE>` closes that gap with a **Project-scoped, single-Machine, non-preemptive, non-destructive overlay** (`task.scheduling.gather = {gather_id, target_machine, generation}`).

**Explicit v1 scope boundaries:**
- **Project-scoped single-Machine only:** no cross-Project remote Gather, no host-local `qexp agent gather` / `qexp gpus gather`, no virtual GPU pre-reservations occupying `gpu_ids`, and no `qexp run --gather` flag.
- **Cardinality & `borrow` restrictions:** at most 1 Gather per Task (`G-01`) and at most 1 active/arming Gather per `(Project, Machine)` (`G-02`; a second Gather fails closed naming the active `task_id`). Forbidden on `borrow` workers (`scheduling_role == "borrow"` on the target Machine).

**Normative invariants (`G-01`..`G-18`):**
- **G-01:** A Task has at most one authoritative Gather binding (`task.scheduling.gather`).
- **G-02:** A `(Project, Machine)` has at most one active or valid `arming` Gather slot.
- **G-03:** Gather never modifies durable `task.placement` (structural worker-removal analysis continues to inspect base placement).
- **G-04:** Arm and release preserve `queue_rank`; explicit `task move` preserves an active Gather and its latest rank.
- **G-05:** Non-target Machines cannot observe, claim, or count a gathered Task as local primary demand or a local training candidate for Idle Job.
- **G-06:** Target GPU claim for an actively gathered Task revalidates the exact Gather overlay (`gather_id`, `generation`) under authoritative locks; ordinary ready-index candidates cannot bypass an active Gather barrier.
- **G-07:** Competing GPU claims on `(Project, Machine)` revalidate the active Gather slot under authoritative locks so a pre-observed competitor cannot bypass a newly armed Gather.
- **G-08:** Existing running Attempts and valid execution authority remain untouched (strictly non-preemptive).
- **G-09:** GPU Gather never constrains CPU-only (`requested_gpus == 0`) scheduling.
- **G-10:** Machine-wide capacity counts active and valid provisional reservations across all Projects without double-counting the current provisional offer.
- **G-11:** Group GPU limits remain strictly per-Worker `(Project, Group, Machine)`.
- **G-12:** Other Projects' `primary` work remains eligible under ordinary scheduling.
- **G-13:** On the target Machine a pending Gather blocks `borrow` (`primary_demand`, reason `group_gpu_limit`, `waiting_gpus`, or `active_gather_target`) and keeps quiescence `pending`. Gather alone never suppresses Idle Job. Ordinary dispatch must observe local training work.
- **G-14:** Read-only paths (`observe`, `primary_demand`, `quiescence`, `queue`, `why`, `--dry-run`) never create, release, repair, or reconcile Gather state; recovery runs only through fenced mutation/maintenance paths.
- **G-15:** Release always clears authoritative `task.scheduling.gather` first, then conditionally unlinks the matching Machine lookup (`gather_id`, `generation`, `task_id`).
- **G-16:** Delayed cleanup/recovery cannot unlink or overwrite a newer Gather generation (ABA-safe via unique `gather_id` + monotonic slot `generation`).
- **G-17:** Unknown/unreadable capacity, Group usage, or registration evidence cannot fabricate `no_primary_demand`, permanent infeasibility, or a safe Gather recommendation.
- **G-18:** Interrupted Gather mutations and offline/retired target Gather slots converge via bounded, fenced maintenance independent of target Machine dispatch capacity.

**Set-subtraction capacity arithmetic & admission barrier on target Machine `g1`:**
Over exact GPU ID sets on `g1` (set subtraction avoids double-counting):
- $V$: policy-visible GPU IDs; $D$: `draining_gpu_ids`; $R$: GPU IDs occupied by capacity-held local responsibilities (`RESERVED_UNSENT`, `MAY_HAVE_SENT`, `AUTH_PENDING`, `LAUNCH_INTENT`, `LIVE`, `LAUNCH_UNVERIFIABLE`, `TERMINATING`) across **all** Projects until evidence-based release (deducting the current offer when already accounted for); $B$: GPU IDs excluded by fresh `skip-busy` `external_vram` evidence (empty under `ignore` or preference-only policies).
- $C = |V - D|$ (structural GPU ceiling), $C_{\text{ext}} = |V - D - B|$ (usable ceiling after `skip-busy` external VRAM), $U = |V - D - R - B|$ (currently usable unreserved GPUs).
- $W$: Gather target `T`'s `requested_gpus` ($W \ge 1$); $L$: target Group Worker's finite `gpu_limit_gpus` on `(Project, Group, g1)` (or $\infty$ if unlimited / standalone); $A$: current active + provisional GPU usage by that Group on `(Project, Group, g1)`.

| Target Gather state | Gather target `T` | Other GPU Task `S` (width $w$) in same Project | GPU `borrow` on `g1` | Scheduler `quiescence` | CPU lane |
| --- | --- | --- | --- | --- | --- |
| **Permanently infeasible** ($C < W$ or $W > L$, or `T` paused/not queued/not ready, Group paused, worker draining/removing/borrow, or target excluded by placement) | Ineligible; emit maintenance hint for fenced auto-release (`gather_released_infeasible`) | Ordinary First-Fit after release | Ordinary demand | Ordinary activity | Unchanged |
| **Unresolved evidence** (unknown visibility, unknown Group usage, unreadable authority/slot) | Conservative unresolved | Conservative blocked/unresolved for affected Project | Deny (`unresolved`) | `pending` | Unchanged |
| **External VRAM suspended** ($C \ge W$ and $C_{\text{ext}} < W$ under fresh `skip-busy`) | Preserve overlay, suspend barrier | Ordinary First-Fit for fitting $w \le U$ | Ordinary primary-demand rules | Ordinary activity | Unchanged |
| **Local Worker quota draining** ($W \le L$ and $A + W > L$, $C_{\text{ext}} \ge W$) | Preserve overlay, wait for local Group usage $A$ to drain | Block same-Group GPU Tasks; allow other-Group GPU Task `S` only if $U - w \ge W$ | Block (`primary_demand`, `group_gpu_limit`) | `pending` | Unchanged |
| **Accumulating** ($A + W \le L$, $C_{\text{ext}} \ge W$, $U < W$) | Accumulate | Block all positive-width competing GPU Tasks ($U - w < W$) | Block (`primary_demand`, `waiting_gpus`) | `pending` | Unchanged |
| **Runnable** ($A + W \le L$, $C_{\text{ext}} \ge W$, $U \ge W$) | **Target-first** under locked Gather overlay validation | Surplus GPU Task `S` permitted only if $U - w \ge W$ **and** (if same Group) $A + w + W \le L$ | Block (`primary_demand`, `active_gather_target`) while target demand exists | `pending` | Unchanged |

**Automatic release:** Gather is automatically released authority-first when `T` is claimed (`running`), cancelled, terminal, paused, or retargeted away from `g1` via `task placement set`; when Group/Worker mutations (`group pause|cancel`, `group worker drain|remove|set --role borrow|--gpu-limit-gpus < W`) invalidate eligibility; or when fenced maintenance observes permanent structural infeasibility (`gather_released_infeasible`). Registration eligibility checks existence, `eligible` status, and generation matching; offline status or lease expiry alone does not trigger automatic Gather release. On release, `T` immediately resumes its original durable `placement` and `queue_rank`.

### 9.4 Claims

A claim is created only when an agent can promptly execute the Task.

Agents must not pre-claim a large queue merely to reserve future work.

A pre-launch claim may be released through a revisioned audited transition. A running
Attempt cannot be migrated by clearing its claim. It must terminate first; later execution
uses a new Attempt.

Claim acquisition records a machine-local responsibility keyed by an `acquisition_id` through
the 10-state `LocalResponsibilityState` lifecycle: 7 capacity-held states (`RESERVED_UNSENT`,
`MAY_HAVE_SENT`, `AUTH_PENDING`, `LAUNCH_INTENT`, `LIVE`, `LAUNCH_UNVERIFIABLE`, `TERMINATING`)
and 3 capacity-released states (`EXIT_AWAITING_SHARED`, `SHARED_SETTLED`, `CLEANUP_RECEIPT_ISSUED`).
The responsibility attaches to the authoritative Attempt only after claim and Attempt creation succeed.

Every failure path must compensate idempotently based on decision evidence (never mere timeout):

- proven claim loss releases the capacity-held responsibility
- Attempt creation failure releases the claim and responsibility
- a lost launch gate cancels the pre-launch Attempt and releases both resources
- local process creation failure marks the Attempt failed and releases both resources
- terminal process reconciliation closes the claim and transitions the responsibility to a released state

Claim authority enforces three exact-holder invariants across pre-launch, launch authorization, and
terminal commit:

- `HOLDER_BOUND` pre-launch expiry requires exact holder `(machine_name, runtime_id, registration_generation)` and `attempt.launch_id is None`.
- `authorize_launch` re-verifies live registration eligibility under the `MACHINE` (`67`) shared lock; superseded, retired, or otherwise ineligible registrations return `registration_ineligible` and cannot authorize new launches.
- `commit_terminal` requires a `LIVE_AGENT` actor's `(machine_name, runtime_id, registration_generation)` to match `active_claim` (raising `claim_holder_mismatch` on mismatch), while preserving `CLI` recovery and same-holder completion.

The global agent and `doctor` reconcile local responsibilities against current claims, Attempt
state, and local process identity. A machine agent does this separately for each supervised project
and may reconcile only responsibilities carrying that project's stable ID. Ambiguous sends,
claims, or process ownership retain capacity conservatively and become blocked recovery work
instead of being treated as free capacity.

## 10. Group Worker Set and Runtime Elasticity

A Group Worker Set defines which machines may execute Group Tasks. For group-pool and
machine-subset grouped Tasks, it is the maximum execution scope. When a Python submission supplies
a per-machine `worker_set` mapping, each declaration accepts only `scheduling_role` and
`gpu_limit_gpus`. Omitting them selects the primary role and no GPU limit. Unknown declaration
fields fail validation before the submission is recorded.

### 10.1 Primary and Borrow Resource Pools

Each active Group Worker has one scheduling role:

- `primary`: normal Group capacity on that machine;
- `borrow`: capacity that may receive a new claim only when the local machine agent has no
  primary demand on that machine.

Worker role is a local admission ordering rule after Task placement authorization. It does not
broaden `placement.machines`, reserve capacity, or preempt an existing Attempt. Under Fork B+
**Invariant 2** (`primary_demand`), only currently fitting Primary Tasks—and, when
enabled, explicitly `Gather`ed Primary Tasks (`group_gpu_limit`, `waiting_gpus`, or `active_gather_target`)—block `borrow` on the affected lane. GPU Gather leaves CPU scheduling unchanged.
Un-gathered wide Primary Tasks that do not fit currently unreserved capacity never withhold
capacity from fitting `primary` or `borrow` work, while recording `min_aggregation_needed` so cached
`indexes/ready/` emptiness proofs invalidate as soon as free capacity reaches that width. Existing
borrow Attempts continue after primary demand appears; only later borrow claims stop.

An enabled Project whose primary demand cannot be established also blocks new
borrow in that resource lane. Returning failures and bounded maintenance yield
to other Projects under the scheduler work-slice contract, so healthy primary
dispatch and supervision continue. A shared-storage call that never returns is
outside this guarantee and requires execution isolation; a work-slice deadline
does not interrupt a synchronous syscall. Explicitly disabling the affected
Project excludes it from later new claims and primary-demand contribution after
the registry commit, but never removes its reservations or supervision duties.
All remaining admission checks still apply before another Project borrows.

With Project I/O isolation, borrow eligibility comes from bounded `indexes/ready/` primary
selection and binding-specific `PrimaryEmptinessProof` entries keyed by `binding_key`
(`binding_gen`), `registry_revision`, `local_wake_turn`, `scope_vector_digest`, and `lane`
(separate from the issued borrow grant). All enabled bindings must complete coverage verification
against current inputs; missing, stale, or changed proof inputs deny borrowing without stopping
healthy primary work. Un-gathered wide Primary Tasks do not block borrow (Invariant 2) and instead
record `min_aggregation_needed` for proof invalidation; a request exceeding machine capacity does
not count as demand. CPU and GPU borrow responsibilities retain their actual admission role for
later inspection. Creating a local responsibility is separate from selecting its shared claim
request; shared claim validation and existing recovery still determine whether it becomes an
Attempt, and no training starts merely because capacity was reserved.

`gpu_limit_gpus` is `null` or a positive integer for both Worker roles. `null` removes only the
Group-level GPU limit; visible free qexp GPUs, placement, primary demand, and machine-wide
reservations still apply. A finite limit is checked by GPU count, not Task count. Lowering a
limit below current usage does not emit an `over_limit` field; it updates the Group aggregate and
blocks subsequent GPU admission exceeding the limit without terminating existing work. All writes
and outputs use `gpu_limit_gpus`. A borrow Worker is persisted as `scheduling_role: borrow, state: active`; `draining` and `removing` remain non-claimable.

Each target machine needs an enabled local Project binding to claim new work. `qexp project register`
creates or restores the binding. Submitting on one machine
does not wake another machine's on-demand agent. A running target agent observes later Group
truth changes without re-registration.

Worker Set invariants:

- every machine in a grouped Task's `placement.machines` must be a claimable, non-draining Group
  worker when the Task is committed (and `placement.mode == "group"` requires at least one
  claimable, non-draining Group worker)
- submission never adds the submitting machine to an existing Group's Worker Set implicitly
- `group create` defaults to `{current}` when `--workers` is omitted; an explicit `--workers`
  list is the exact initial Worker Set
- either input mode may atomically create a missing named Group; without a worker declaration its
  initial Worker Set is the verified submitting machine, while an explicit declaration is exact
- a manifest may add workers explicitly via `group.workers` (and `qexp clone --workers` may append
  active/new workers), while `qexp run --workers` requires exact match against an existing Group's
  active Worker Set; neither silently removes or replaces existing workers
- removal and drain occur only through explicit Group machine operations
- a draining machine cannot claim any Task from that Group

Required operations:

```bash
qexp group worker set <group> g11 --add --role borrow --gpu-limit-gpus 2
qexp group worker set <group> g11 --role primary --gpu-limit-gpus 2
qexp group worker drain <group> g5
qexp group worker remove <group> g5 --all
qexp group worker list <group>
```

Worker removal operations bind the worker's draining incarnation and recover automatically after
interruption without following a later reactivated worker.

Adding a machine:

- makes it eligible for compatible queued Group Tasks (`placement.mode == "group"` or later retargeted Tasks)
- does not modify running or terminal Attempts
- does not remotely start the agent

Role and GPU-limit changes are Group-lock-linearized. They affect later claims and invalidate
`indexes/ready/` emptiness proofs via updated Group epoch/state, without revoking an already
created claim.
Drain, remove, pause, cancellation, lease, and fencing keep their existing launch-gate meaning.

Draining a machine:

- prevents new claims
- allows running Attempts to finish
- remains in `draining` until active work reaches zero and removal would not strand queued
  work

Removal must fail and report blocking Task IDs when any queued Task would become
unclaimable (`post_transition_eligibility`). In particular:

- every remaining unclaimed queued Task in the Group must retain at least one `active` Worker
  permitted by `base_placement(task)` whose static `gpu_limit_gpus` can fit `requested_gpus`
  (temporary Gather overlays, temporary occupancy, and Group/Task pause do not alter structural
  stranding analysis)
- a Task pinned solely to the draining machine (`placement: {mode: "machines", machines: [g5]}`)
  must be retargeted via `qexp task placement set <task-id> (--group-pool | --worker ...)` or
  cancelled before removal can complete
- queued `task placement set` changes remain allowed while a previously listed worker is draining,
  provided the new target placement has an active eligible worker
- forced removal does not bypass queued-work safety checks

Removal advances a durable obligation (internal step statuses `progressed`, `waiting`, or
`completed`). If queued Tasks would be stranded, removal raises `worker_removal_blocked` with
`blocking_task_ids` in error details. On success, the command returns the refreshed Group
aggregate; `--all` does not bypass structural no-stranding validation.

Forced removal:

- records durable termination intent on the Group/obligation
- requires owning-agent acknowledgement where possible
- does not make ambiguous running work immediately safe to retry

## 11. Typical User Scenarios

### 11.1 One Local Task

```bash
qexp run -- python train.py --config configs/a.yaml
```

Expected behavior:

- no YAML or Group is required
- `placement` defaults to `{mode: "machines", machines: [<current>]}`
- remote claim is disabled by default
- the current machine agent may auto-start

### 11.2 Ten Machine-Local Submissions Into One Group

The user SSHs to each machine because its on-demand agent may be asleep.

```bash
# g1
qexp run -f runs-g1.yaml --group stage-c1 --worker g1

# g2
qexp run -f runs-g2.yaml --group stage-c1 --worker g2
```

The same pattern continues through g10 (or omits `--worker` to pool across `stage-c1`'s Worker Set).

Expected behavior:

- all Tasks belong to `stage-c1`
- `--worker gN` pins each batch to `gN` (or omitting `--worker` pools across `stage-c1`)
- no public Batch objects are created
- Group observation aggregates all 10 submissions
- this workflow remains fully supported and is not treated as a compatibility fallback

### 11.3 Submit Once, Wake Other Agents Later

The user submits all Tasks from g1 into a Group with Worker Set `g1..g10` (default `mode: "group"`),
then SSHs to g2 through g10 and starts their agents.

Expected behavior:

- Tasks are committed in monotonic `queue_rank` order with `placement = {mode: "group", machines: []}`
- g1 claims only work it can promptly execute
- remaining Tasks stay unclaimed in `indexes/ready/`
- newly activated agents pull fitting queued Tasks in ranked First-Fit order
- one global claim prevents duplicate execution

If balanced simultaneous start matters, the user may submit into a paused Group, start all
agents, and then resume the Group.

### 11.4 Busy Pinned Machine Pools or Reorders Work

A machine `g1` has a backlog of pinned Tasks while other Group workers are idle. The user retargets
selected unclaimed queued Tasks to the Group pool (or specific workers) or moves urgent work to the
front:

```bash
qexp task placement set <task-id> --group-pool
qexp task move <urgent-task-id> --front
```

Expected behavior:

- only the targeted unclaimed queued Tasks change `placement` or `queue_rank`
- Task IDs, Attempt history, and dependency edges remain unchanged
- running Attempts are never released or migrated
- idle eligible Group agents can immediately claim the retargeted Tasks in ranked First-Fit order

### 11.5 Add Control Experiments Later

The initial 200 Tasks settle. The Group remains open. The user adds three control Tasks:

```bash
qexp run -f additional-controls.yaml --group stage-c1
```

Expected behavior:

- Group total becomes 203
- prior Task and Attempt history is unchanged
- the Group becomes active again
- new control Tasks receive higher `queue_rank` values (or front ranks with `--front`) and may use group-pool or machine-subset placement
- a paused Group accepts the addition and queues its Tasks

### 11.6 Add or Remove Machines During Execution

The user adds g11 after the Group has started:

```bash
qexp group worker set stage-c1 g11 --add
```

After g11's agent starts, it may claim compatible `mode: "group"` queued Tasks.

The user drains g5:

```bash
qexp group worker drain stage-c1 g5
```

g5 stops taking new work and finishes current Attempts.

### 11.7 Worker Disappears Before Claim

For an unclaimed Task eligible on other active workers (`mode: "group"` or multi-machine `placement.machines`):

- another active eligible agent claims it in ranked First-Fit order
- no orphan exists because no Attempt was active

For an unclaimed Task pinned solely to the offline machine (`placement: {mode: "machines", machines: [g1]}`):

- it remains pinned until the user restores `g1`, retargets it with `qexp task placement set TASK_ID ...`, or cancels it

### 11.8 Claimed Machine Disappears

If the agent disappears before process launch, recovery may safely release the expired
claim after verifying no process started.

For a launch-authorized Attempt, heartbeat staleness and old lease timestamps describe
observation freshness only. They never revoke execution ownership, authorize a signal, release
the reservation, or permit a replacement. Keep the same Attempt and durable claim, show an
explicit stale-supervision warning, and reconcile its exact process or exit evidence when the
owning agent returns. Only a `claimed` pre-launch lease may expire automatically after qexp proves
that no process was authorized to start.

For a pre-launch `claimed` Attempt, bounded-lease renewal failures prevent launch authorization
and permit safe expiry recovery once no process was authorized to start. For a launch-authorized
`starting` or `running` Attempt, execution ownership is `holder_bound` with no active lease or
renewal deadline: a holder that loses shared storage retains the process and reservation in
`isolated` state until shared authority is available again, and supervision retries without imposing
an execution deadline. Quarantine remains disabled. Users can inspect diagnostics and any pending
termination reconciliation through `qexp admin check --project PATH`.

qexp must not automatically start a replacement. The legacy `orphaned` phase and orphan recovery
CAS are retired in Format-7 (see
[qexp_upgrade_guide.md](qexp_upgrade_guide.md#format-7-clean-break-cutover-owner-approved-l3)).
For a current durable `starting` or `running` Attempt, the explicit operator escape hatch is:

```bash
qexp retry <task-id> --supersede-attempt <attempt-id>
```

It abandons only the named Attempt's qexp ownership and warns that its process may still run and
write external outputs. It does not signal that process or claim it stopped. The old reservation
remains held until its owning machine proves exact process and wrapper absence; a successor must
use independent available capacity. Group retry never performs this operation.

Ordinary durable-owner restart keeps the original Attempt and fencing token and reconciles it
directly; elapsed time alone never makes the process obsolete or authorizes termination.

Other cases:

- if the process finished, publish its recorded terminal result
- if the process is absent, confirm local cleanup and resolve the Attempt as failed
- if a newer Attempt exists, reject stale writes and retain historical observations; signal the old
  process only for a separately applicable explicit stop instruction

Fencing protects qexp scheduler truth. It cannot undo side effects already produced by an
old process, which is why ambiguous automatic retry remains forbidden.

## 12. Submission Commands

### 12.1 `run`

```bash
qexp run --name qm9-seed-1 --group qm9-study -- python train.py --seed 1
qexp run --worker gpu-b -- python train.py --seed 1
qexp run --front --group qm9-study -- python urgent.py
qexp run --expedite --group qm9-study -- python debug.py
qexp run -f runs.yaml
qexp run -f runs.yaml --group qm9-study --front
```

Batch manifests support `expedited: bool` at `defaults.expedited` and `tasks[i].expedited`, with strict precedence `CLI --expedite > task.expedited > defaults.expedited > False`. `qexp clone` defaults to `expedited=False` unless `--expedite` is passed.

Task dependencies are an explicit `all-of` list. Name every independent direct
prerequisite, but do not repeat a transitive ancestor merely to preserve
execution order. For example, if B depends on A and C depends on B, C need only
name B: B cannot succeed before A, so C is already ordered after both Tasks.
Naming A on C remains valid when A is intentionally also a direct prerequisite.
For independent A and B, a C that must wait for both must name both IDs.

```text
A ----\
       > C    C directly depends on [A, B]
B ----/

A -> B -> C   C directly depends on [B]
```

Dependency lists never infer prerequisites from submission order, Task names,
Group membership, or timestamps. They also do not create a live dependency on
a Group or on Tasks added to that Group later.

Rules:

- exactly one input mode is required: a nonempty command (with or without `--`) or one `--file` manifest
- `run` (command and manifest), `clone`, and their previews require a matching local Project
  binding to identify the submitter. Both `draining` and `disabled` retain that identity.
  Disabling intake alone never causes `project_not_bound`. Missing bindings still fail.
  Project discovery, identity assertions, registration fences and recovery checks still apply.
  An unconfirmed rebind successor cannot preview or submit, even to a remote worker.
- Disabling intake preserves placement. An otherwise valid Task targeting only the disabled
  submitter stays queued until local intake resumes or placement changes. Other eligible targets
  may claim a multi-machine or Group Task. Submission never enables a binding or reroutes a Task.
- single-Task command submission must not require YAML
- mode-specific options are rejected before activation or publication
- Group is optional for ad hoc Tasks
- `--expect-machine` verifies the local identity. Repeatable `--worker MACHINE` selects explicit Task
  `placement = {mode: "machines", machines: sorted(unique(workers))}`; when omitted, ungrouped Tasks
  default to `[<verified_current_machine>]` and grouped CLI Tasks default to `{mode: "group", machines: []}`
- an ungrouped Task pinned to non-current (remote) machine(s) requires `eligible` current-generation
  Project registration(s) (missing, `retired`, or `superseded` remote targets are rejected) and does
  not require a Group. Under the frozen O1 local self-submission exception, submitting to the
  verified current machine with a missing shared self-registration is permitted when an enabled
  local binding exists; a `retired` or `superseded` local registration is still rejected
- selecting a remote target worker never starts or controls that machine's agent
- `--front` allocates a contiguous front-of-queue `queue_rank` block (`min_rank - k .. min_rank - 1`)
  preserving intra-submission order; omitting `--front` appends at the back (`max_rank + 1 .. max_rank + k`)
- either mode may create a missing named Group inside its Submission Operation
- `run` and `clone` allocate Project-scoped 12-character lowercase Crockford Base32 Task IDs;
  Python submissions with an explicit ID must use the same compact alphabet and length
- submission never creates a public Batch
- `--no-activate` persists the Task without requesting local agent activation from that command
  invocation; an already-running eligible agent may still claim the Task
- `--dry-run` performs resolution and read-only validation without registration, activation,
  Task, Group, rank-authority, `indexes/ready/`, operation, or idempotency writes. Internal temporary
  Task IDs may be used for plan validation; omitted input IDs remain null in preview output.

The submission-owned option matrix is:

| Option/input | Command mode | File mode |
| --- | --- | --- |
| `[--] COMMAND...` | Required, nonempty argv | Rejected |
| `-f, --file MANIFEST` | Rejected | Required exactly once |
| `--project PATH`, `--group NAME`, `--workers SPEC`, `--front`, `--idempotency-key KEY` | Supported | Supported |
| `--name NAME`, `--depends-on TARGET` | Supported | Rejected; use Task fields |
| `--only KEY_GLOB`, `--deps fail\|include\|ignore` | Rejected | Supported (`--deps` requires `--only`, default `fail`) |
| `--gpus N`, `--cpus N`, `--cpu`, `--worker MACHINE`, `--cwd PATH`, `-e/--env KEY=VALUE` | Task values | Override every Task |
| `--no-inherit-env`, `--inherit-local-env`, `--live-progress`, `--no-live-progress` | Supported | Supported |
| `--no-activate`, `--dry-run` | Supported | Supported |
| `--format human|json`, `--json`, `-q/--quiet` | Supported | Supported |

`--quiet --format json` and `--quiet --dry-run` are invalid. Unknown options, removed legacy
placement flags (`--home-machine`, `--sharing`, `--offer-after`, `--fallback-machines`,
`--fallback-group`), unknown manifest fields, removed legacy YAML placement keys, duplicate YAML
keys, empty Task lists, and file-mode rewrites of commands, Task IDs, names, or dependencies are
rejected. An omitted idempotency key creates a fresh random key; dry-run may compare a supplied key
but never reserves it.

### 12.2 File input, overrides, and idempotency

`run --file` adds list input, manifest-default inheritance, whole-input validation, and atomic
multi-Task commit. It does not create a different Task type or lifecycle. `group.name` supplies a
manifest Group selector and explicit `--group` takes precedence. Supported file-wide overrides are
`--gpus`, `--cpus`, `--cpu`, `--worker`, `--cwd`, `-e/--env`, `--no-inherit-env`/`--inherit-local-env`,
and `--live-progress`/`--no-live-progress`; each applies to every Task, while `--front` orders the
entire submitted Task block at the front of the queue.
The field precedence is explicit CLI, Task, manifest defaults, applicable Project policy, then the
built-in default. An omitted CLI value never overwrites a manifest value.

A manifest entry's `command` may be a non-empty list of strings or a POSIX-quoted string parsed client-side via `shlex.split()` (explicitly non-shell; malformed quotes or empty commands are rejected). Each manifest entry may also declare a unique `key` of 1–64 ASCII letters, digits, dots, underscores,
or hyphens. Use `depends_on_keys` for prerequisites in the same file, including later entries.
Unknown keys, self-references and cycles are input errors. Use `depends_on_task_ids` for existing
Tasks in the Project. The submission plan merges both lists into sorted, unique Task IDs.
With `--only KEY_GLOB` (repeatable or comma-separated), only Tasks whose `key` matches at least one glob are selected; if an excluded upstream `depends_on_keys` entry is encountered, `--deps fail` (the default) fails closed, `--deps include` pulls in transitive upstream dependencies in manifest order, and `--deps ignore` drops excluded `depends_on_keys` references. Because subset selection changes the normalized Task list submitted, using `--only` with `--idempotency-key` produces a distinct canonical `raw_request_digest` from the full manifest (and from other `--only` subsets).
Dry-run displays the keys and references. For multi-Task submissions, the bounded human receipt
(up to 12 items) shows `key -> task_id` pairings when manifest keys are present and bare Task IDs
for unkeyed entries; for single-Task submissions, the headline includes derived name, resources,
and placement when available (plus Group when set). The JSON receipt returns the complete ordered
ID list. Reusing the idempotency key replays those IDs, while a fresh
submission allocates new ones. Both CLI commands reject `--task-id` and manifests reject
`tasks[].task_id`. Use `name` to label an experiment.

Rules:

- a one-Task manifest has the same transactional guarantees as command input
- the command validates the complete input before commit
- dependency validation overlays the complete submitted Task set on current truth and follows the
  dependency graph reachable from those candidates by exact Task ID; candidate references retain
  same-Project, committed-submission, cleanup, self-dependency, and cycle checks; grouped and
  ungrouped candidates may reference grouped or ungrouped Tasks in that Project
- unrelated retained Task history is outside ordinary submission validation and cannot make a
  fixed submission perform a Task-directory scan or fail because unrelated history is malformed;
  explicit integrity audit and repair own corruption outside the candidate-reachable graph
- Tasks are not claimable until the internal Submission Operation commits
- `--idempotency-key` is the explicit retry contract for scripts and uncertain outcomes
- when omitted, the CLI creates a random key, durably creates the Submission Operation,
  and prints the operation ID and key before Task staging
- automatic retries inside one invocation reuse the same key
- the first use of a key resolves and persists an immutable submission context before Task
  staging
- that context includes the original submitting machine, target Group identity, every
  Task after defaults and `"current"` placement resolution, generated Task IDs,
  resolved Fork B+ placement (`placement_mode`, `placement_machines`), `position_intent`
  (`front` or `back`), and the submission's Worker Set additions
- a retry loads the existing operation before resolving machine-relative values
- the same key and canonical raw request reuse the first operation's resolved context and
  converge even when retried from another machine
- retry never reinterprets `current`, regenerates Task IDs, reallocates `queue_rank` once planned, or recomputes Worker Set additions
  against newer Group state
- the same key with a different canonical raw request fails with `idempotency_key_conflict`
- incompatible later Group changes leave completion recoverably blocked; they do not
  silently rewrite the stored submission plan
- a new invocation without the previous key is a new submission
- manifest hashes are not implicit idempotency keys
- `doctor` checks schema, locks, identity, outbox, ownership, and binding evidence, but does not
  enumerate interrupted submission operation IDs, retry keys, or pending Group commits. Preserve
  the prepared-operation disclosure and idempotency key printed before Task staging, inspect a
  known operation with `qexp admin operation`, and replay using the same `--idempotency-key`
- committed human output reports verified Task IDs/count, optional Group, activation failures, and follow-up hints; schema-v1 JSON contains no placement allocation, queue-rank, or activation fields
- success output does not report a Batch ID

Working-directory resolution is stable: command input without `--cwd` uses invocation cwd; file
input without a Task/default value uses the selected Project directory; a relative Task/default
value uses the manifest directory; and a relative CLI `--cwd` uses invocation cwd. Absolute values
are preserved after normalization. Working directories are resolved before replay lookup and
participate in the canonical raw request digest, so a changed effective working directory can
cause `idempotency_key_conflict`. Same-key replay is Project-scoped: the persisted manifest and
binding inside that Project's `.qexp` store freeze the resolved working directories and Task
identities, while `project.source` (for example `"cli"` vs `"environment"`) and Group resolution
source are per-invocation provenance resolved on each call and excluded from the canonical
request digest.

Human output is the default. `--format json` returns the submission schema version 1 with required
`mode`, `outcome`, `project`, `group`, `operation`, `idempotency_key`, `task_ids`, `preview`, and
`error` fields. Outcomes are `committed`, `rejected`, `pending`, `unknown`, and `preview`.
`--quiet` prints committed Task IDs only and is incompatible with JSON and dry-run. Failed,
pending, unknown, and preview results never present provisional IDs as committed output.

`project` is null before resolution or contains canonical Project `path` and its resolution
`source`. `group` always contains nullable `name`, `source` (`"cli"`, `"manifest"`, `"inherited"`, `"none"`, or `null`), and committed-only `disposition`.
`operation` is null before durable identification or contains `id` and nullable verified `state`.
`task_ids` contains committed IDs in input order only for `committed`; `preview` is non-null only
for successful preview; and `error` is null on success or contains stable `code` and `message`.
Preview contains normalized `tasks` with input indexes and `sources` (currently
containing `task_id` only), `group_action`, `worker_additions`, and `evidence_gaps`.
Environment values and keys (`env_keys`) are omitted from submission and clone payloads.

Input errors exit 2. Conflicts, operational rejection, `pending`, and `unknown` exit 1. Preview
and committed results without activation failure exit 0. When a `run` or `clone` submission commits
successfully but local agent activation fails afterward, the command exits 1 while JSON retains
`outcome: "committed"`, the committed `task_ids`, and a populated `error` object. Automation must
inspect `outcome` (not exit code alone) and avoid blindly resubmitting; if retrying is necessary,
reuse the original `--idempotency-key`. Stable error codes include `invalid_input`,
`idempotency_key_conflict`, `submission_aborted`, `submission_pending`, `commit_unknown`,
`interrupted`, and Project context errors (`project_not_initialized`, `project_not_bound`,
`ambiguous_project`, `no_project_configured`). Caught interruption exits 130. Post-commit
materialization failures can produce `commit_unknown` with empty `task_ids` and exit 1.

Command and manifest submissions report verified Task IDs/count, optional Group, and
Project-scoped inspection commands (schema-v1 JSON omits placement allocation, queue-rank, and
activation fields). A preview explicitly reports that it submitted no Tasks. When activation
fails after commit, the human result warns against resubmitting and supplies scoped follow-up.

Manifest omission is distinct from explicit null. Null optional mappings (`group`, `defaults`,
and `placement`) behave as omitted mappings. `group.name`, `group.workers`, and `name` use their
documented unspecified behavior; `requested_cpus` clears an inherited CPU request; `env` keys
mapped to `null` unset inherited `defaults.env` entries; and `defaults.working_directory: null`
falls back to the selected Project root when supplied. Null command, GPU count (absent a CLI
resource override), `tasks[i].working_directory` (absent a CLI override), `placement.mode`,
`placement.machines` (when `mode == "machines"`), dependency list, or `tasks` is invalid. An
explicitly empty worker declaration is not omission and must still satisfy placement.

## 13. Task Lifecycle and Cleanup

Required meanings:

- `qexp run`: create one new logical Task
- `qexp run -f` (`--file`): create several logical Tasks through the same `TaskSpec` contract
- `qexp clone`: fork any committed existing Task into a new logical Task with optional overrides without mutating the source Task or its Attempt history
- `qexp retry`: queue the next Attempt under one existing Task
- `qexp cancel`: cancel one Task's current queued or active work
- `qexp group retry`: retry Tasks whose current Attempt is failed
- `qexp group cancel`: cancel current Group work under explicit running-process semantics

Retry rules:

- Task ID remains stable
- Task totals do not increase
- historical Attempts remain auditable
- retry is allowed when no active claim exists and the Task projection and current
  Attempt are both failed
- retry reserves the next attempt number; claim materializes the concrete Attempt record
- stale historical failures are not retried after a newer Attempt exists

For an active durable Attempt, `--supersede-attempt <attempt-id>` is a distinct exact-ID operation
available on both `qexp retry` and `qexp cancel`. It accepts only the current `holder_bound` Attempt
in `starting` or `running`, increments fencing once, records an idempotent supersession receipt
(`target_phase` `"queued"` for `retry`, `"cancelled"` for `cancel`), writes an interim nonfinal
cancelled archive, and distinguishes consumed launches (detached for later historical settlement)
from unconsumed launch authority (tracked as a pending release obligation).
`qexp retry --supersede-attempt` rejects unresolved cancellation, termination, removal, or cleanup
control (guiding the operator to `qexp cancel --supersede-attempt` when cancellation intent is
present). `qexp cancel --supersede-attempt` permits unacknowledged cancellation or termination
intent so operators can close the deadlock when an owning host is lost or rebuilt, while still
rejecting already-acknowledged termination, active removal, or active cleanup. Human and JSON output
disclose possible duplicate execution and external output writes.

Read-only ownership observation classifies active `HOLDER_BOUND` claims strictly from shared
registration truth into `supervised`, `unsupervised`, or `unknown` (never inferring `unsupervised`
from heartbeat age, snapshot staleness, or transient read errors). It surfaces unsupervised claims
across `qexp ps` (understated advisory `›` cue, or ASCII `->`, on affected running rows),
`qexp why` and `qexp show` (advisory ownership cue and recovery hint; copyable
`qexp cancel <id> --supersede-attempt <attempt>` is emitted **only** for verified post-launch
`starting`/`running` `HOLDER_BOUND` claims with verified `task_id` and `attempt_id`),
`qexp doctor` (`unsupervised_running_attempt` finding that remains independent of local
`doctor --fix` repairs), ordinary `qexp cancel` (recovery hint when cancelling an already
unsupervised running Task), and `--adopt-existing` on `qexp up` and `qexp project register`
(disclosing prior-registration active claims with explicit `active_claims_status`: `verified` vs
`unknown`, never presenting an unverified scan as zero affected claims). Observation never mutates
shared Task or Attempt truth.

Task cancellation semantics:

- queued or pre-launch work is cancelled without starting a process
- starting or running work receives durable termination intent
- only the owning machine agent signals and reconciles its local process
- the initiating CLI reports pending acknowledgement and never signals a remote PID
- an unreachable orphan is not reported as successfully terminated

`resubmit` is not guaranteed by the new model. It may return only through a separate new
contract and must not silently become an alias for retry.

`clean` must continue to support:

- exact terminal Task cleanup by Task ID
- bounded bulk cleanup under a defined retention policy
- dry-run output

Format-7 cleanup commands are:

```bash
qexp admin clean --project PATH --task-id <task-id> [--waive-unregistered-machine <name> ...] [--waive-offline-machine <name> ...] [--dry-run]
qexp admin clean --project PATH --older-than DURATION --limit <count> [--waive-unregistered-machine <name> ...] [--waive-offline-machine <name> ...] [--dry-run]
```

Bulk cleanup defaults to a 30-day retention window and a candidate limit of 100 Tasks (there is
no hard 100-Task ceiling). `--max-work-items` bounds subsequent obligation stepping, not the
number of cleanup obligations prepared from the collected candidates. Only terminal Tasks without
active claims, live local processes, or active control-operation coverage are eligible. A Task is
removed with its complete Attempt directory; partial Attempt-history pruning remains out of scope.

Cleanup is a durable cross-machine obligation (`obligations/items/<operation-id>/`). It freezes
the required machine set, waits for every required machine agent to remove Task-local reservations,
process manifests, and logs (or obtain an L1-compatible peer waiver), and only then removes shared
Task and Attempt truth. Required machines are strictly the Task placement machines, all
historical Attempt/Claim machines, and any caller-supplied participating machines; unrelated
registered machines and a non-participating CLI
machine that merely prepares cleanup do not block completion (a never-claimed group-placed terminal
Task therefore has an empty required set and finalizes directly without awaiting agent ACKs). While
acknowledgements remain missing, the obligation phase stays `awaiting_acks` (advancing to
`ready_to_finalize` once all required acknowledgements/waivers are recorded); an offline `eligible`
or lease-`expired` required peer delays cleanup by default unless waived explicitly rather than
silently deleting shared truth underneath machine-local resources.

Cleanup waivers are L1-compatible additive entries stored inside `acknowledgements[<machine>]`
while preserving `required_machines` unchanged (`acknowledged_at`, `removed: []`, `waived: true`,
`waived_reason`, `waived_by_machine`, and retirement/supersession/lease provenance when present):

- **Automatic peer waiver (`machine_retired` / `machine_superseded`):** during cleanup
  preparation, `awaiting_acks` reconciliation, and finalization, any required peer whose validated
  registration cell (`machines/<peer>/registration/`) is in `retired` or `superseded` state is
  automatically waived. `eligible`, `expired`, missing, or corrupt/unreadable registrations and
  the invoking local machine fail closed and are never auto-waived.
- **Guarded unregistered-machine waiver (`operator_waived_unregistered_machine`):** repeatable
  `--waive-unregistered-machine <name>` (previewable with `--dry-run`) lets operators waive
  declared or historical offline machines that have no registration cell (with or without
  `machines/<name>/`) without mutating registration state. Cleanup rejects the flag
  if `<name>` is the local machine, has any registration cell (directing live `eligible` peers to
  wait, lease-expired peers to `--waive-offline-machine` or `qexp admin retire`, and
  `retired`/`superseded` peers to automatic waivers), has an active reservation under
  `project/registration-reservations/`, or owns any unresolved shared claims or non-terminal
  Attempts, and re-verifies absence under `machine_lock` before writing the waiver.
- **Guarded offline-machine waiver (`operator_waived_offline_machine`):** repeatable
  `--waive-offline-machine <name>` (previewable with `--dry-run`, and applicable both when
  preparing cleanup and when re-running `qexp admin clean` on an existing `awaiting_acks` cleanup
  obligation) lets operators explicitly waive a registered peer whose registration lease has
  expired beyond the configured clock-skew allowance without retiring the machine. Cleanup rejects
  the flag if `<name>` is the local machine, has no registration cell (directing to
  `--waive-unregistered-machine`), has a live unexpired `eligible` lease, has an active
  registration reservation, or owns any unresolved shared claims or non-terminal Attempts, and
  re-verifies lease expiry under `machine_lock` before writing the waiver. If an offline waived
  machine later reconnects with stale local evidence, it settles via the shared permanent tombstone
  (`task_cleaned_tombstone`).

While cleanup is pending, the Task carries cleanup intent and cannot be retried, claimed, or
cancelled. After cleanup completes, `tombstones/<task-id>.json` remains as the permanent tombstone:
the same Task ID cannot be submitted again. `task_cleaned` is emitted only after shared deletion
succeeds.

Attempt-history retention and Group historical-total behavior require a separate cleanup
spec before implementation changes.

## 14. Observation

Everyday observation should remain Task-first and Group-aware:

```bash
qexp queue
qexp queue --watch
qexp task list
qexp task list --group stage-c1
qexp show c5zxbmxv5h0m
qexp show c5zxbmxv5h0m --format=json
qexp show c5zxbmxv5h0m --watch
qexp logs c5zxbmxv5h0m
qexp logs c5zxbmxv5h0m --follow
qexp group list
qexp group show stage-c1
qexp group show stage-c1 --format=json
qexp project status
qexp machine list
```

`qexp queue` is an Everyday strictly zero-side-effect (`L0`) read-only spatial queue view over
registered Project Machines and `indexes/ready/` ranked First-Fit buckets. It renders
physical GPU slot states (always labeling available slots `unreserved`, never `free`), per-machine
waiting candidates ordered by `(role_rank, priority_band, queue_rank, task_id)` with head-of-line obstruction reasons
(including capacity, single-Task `paused`, Group pause, and `Gather` overlays), separated
dependency-waiting and CPU-only sections, and copyable Task IDs / `Next:` hints without acquiring
exclusive locks, requesting repairs, mutating `indexes/ready/`, or creating local runtime directories.
Unsupported Project formats fail closed at the Project boundary.

`qexp status` reports local-only machine intake (`intake`, `recovery`, `requires_action`,
`roster_known`, `projects`, `issues`), not immediate GPU availability or whether a submitted Task
will run. It does not visit shared Project directories.
The default `--check` covers all enabled Projects and required machine actions,
independent of cwd. `-p PATH` narrows the check to that Project and applicable
machine issues. A live process alone cannot establish readiness. Unreadable
registration records do not establish that there are no enabled Projects.
Top-level `capabilities.idle_job` (`L0` additive observation-only) reports
machine-local Idle Job health (`disabled`, `healthy`, `degraded`, `blocked`, or
`unknown`) without flipping `intake`, `requires_action`, `issues`, `--check`,
or Doctor exit codes. When unresolved ownership or cleanup uncertainty can block GPU or
CPU training admission, `capabilities.idle_job.training_admission_impact`
is `"may_block"` and human output surfaces the warning.

`qexp doctor` can diagnose the machine without a Project (`machine_doctor`) or
include a recognized current Project / explicit target (`project_doctor`), not a
saved or environment-selected one. Both emit consistent structured JSON envelopes,
and `--details` never changes JSON output. See the [CLI design](qexp_cli_design.md)
for selection, JSON and exit contracts. This L0 observation change does not migrate
local files, alter dispatch or change shared lifecycle and ownership rules.

`project status` returns a bounded `ProjectStatusView` containing `project_id`, `shared_root`,
`schema_format`, `phase_counts`, `total_tasks`, `registered_machines`, `mount_qualified`,
`readiness`, coverage metadata, and explicit follow-up hints. It does not enumerate full Task,
Attempt, Group, or operation history. Missing optional evidence produces partial coverage with
explicit reasons rather than invented zero totals. Invalid required Project identity remains an
error.

For a GPU reserved before launch, `qexp admin unstick TASK --expected-target TOKEN` rechecks the
observed claim, returns the Task to its queue after proven expiry, and reports Project requeue and
local reservation release separately. A saved command remains scoped to its original reservation
across retries. Pending local cleanup keeps the GPU occupied.

`qexp admin operation OPERATION_ID --project PATH` inspects a submission manifest or obligation
item strictly read-only under schema and obligations locks. It accepts an `OperationId` and returns
`OperationInspectView` with `operation_id`, `kind` (`"submission"` or `"obligation"`), `status`,
`phase`, and bounded `detail`; missing records return `status="not_found"` with verified coverage.
Single-Task cancellation continues to use `show` and does not fabricate an operation record.

`show` remains the structured single-resource snapshot verb. The target CLI does not
define a parallel `inspect` spelling. `logs` is the specialized application-log
byte-stream command; it is not another structured resource view.

`qexp show` publishes a nullable `progress: ProgressView | null` object (terminal Tasks without
usable archived progress may return `null`) containing `status`, `source`, `protocol_version`,
`activity`, `overall`, `metrics`, `completeness`, `reported_at`, `advanced_at`, `eta_seconds`,
`reason`, and `detail`. In JSON, missing and invalid snapshots both report `status="unavailable"`,
distinguished by `observation_state` (`no_report` vs invalid/read error). Progress is advisory: it
cannot renew a lease, change a claim, determine Task health, or publish completion. Human output
distinguishes pending execution, no accepted report, an available snapshot, and an evidenced
unavailable observation. Available timestamps show both absolute UTC time and relative age. Retry
never displays an older Attempt's report.

Finite structured commands collect one canonical result before selecting JSON or human
presentation. JSON serializes that result without presentation wrappers. Human rendering may
derive labels and summaries only from the same result; it does not perform additional Task-history
queries. Optional empty rows are omitted unless absence is itself decision-relevant. Output uses
distinct operator vocabulary for `No results`, `No matches in this page`, `Unavailable`, `Partial`,
`Accepted`/`Waiting`, `Blocked`, `No change`/`Already`, and `Completed`.

`show --watch` refreshes a compact human Task view on terminal stdout; redirected stdout and
`TERM=dumb` are supported in append mode. It follows the
stable Task ID, shows authoritative Task phase and reason, and includes only a consistently
selected current or terminal Attempt and its advisory progress. Its persistent header shows the
canonical Project directory; an implicit direct watch includes its actual selection source, while
an explicitly bound viewer omits a source suffix. It rejects `--format` and `--json` because no
structured event-stream contract exists. `logs` and `logs --follow` reject `--format`;
they emit application log bytes to stdout as they become readable and send qexp boundaries and
diagnostics to stderr; redirected stdout is supported. Both commands poll shared storage and
therefore cannot force application buffers to flush or promise a visibility deadline.

Continuous observation is read-only. Closing or interrupting a viewer does not signal a runner,
cancel work, start an agent, or change shared authority. By default, `show --watch` renders the
terminal frame and exits 0 (without guaranteeing a separate stderr status summary); finite `logs`
reads available bytes and exits 0 without emitting a terminal status summary or waiting for
retries. `logs --follow` continues waiting if a retry Attempt is already queued during the terminal
transition. Pass `--follow-retries` to keep either continuous viewer open waiting for later retry
Attempts after a terminal result.
Attempt changes and replaced or truncated log files are announced as stream boundaries; bytes
lost before a viewer can read them are not recoverable. `logs --follow --tail N` applies the
tail limit to every new Attempt or file generation, while finite `logs` remains the complete
read available after publication has settled.

A selected nonterminal Attempt may wait for its log to appear. Permission failures, malformed
references, and non-file targets stop the viewer with an observation error. Other temporary
filesystem errors are coalesced while the Task is nonterminal and produce one recovery notice
after reading resumes. Once Task truth is terminal, a missing or temporarily unreadable log gets
one scheduled retry and then fails nonzero instead of waiting indefinitely. These diagnostics and
Attempt/file boundaries use stderr; stdout remains only application log bytes.

Group output should show:

- dispatch controls and working-set visibility
- queued Task counts (including paused Tasks)
- logical Task totals
- Attempt totals and historical failures
- blocked work
- Worker Set state
- Group-pool and machine-pinned placement distribution

`ps` reports project-wide counts, Tasks, and machine views.

GPU terminology must use:

```text
visible reserved unreserved
```

`unreserved` means not reserved by qexp. It does not mean physically idle.

### Training-safe live observation

The extended live view is opt-in observation for new Tasks. It never changes the
submitted command's stdout/stderr descriptors, training control,
or cancellation authority. The application may report progress without an
observer, and exiting a viewer leaves training running. Attempt logs remain
available alongside structured progress reports. A Task without structured reports keeps its log
view. Attachment does not instrument an already running process.
See [ADR-QEXP-0011](../../adr/qexp/0011-training-safe-observation-without-pty.md).

`qexp run --live-progress` and `--no-live-progress` are mutually exclusive
for command and file input. Omission inherits. A manifest accepts exact boolean
or null at `defaults.live_progress` and `tasks[].live_progress`; omission and
null inherit. New and unconfigured Groups default to `live_progress_mode = "off"`
(`effective_live_progress = false`); `qexp group set GROUP --live-progress` sets
`"on"`. Resolution order is invocation > Task > manifest default > Group default >
false. Explicit submission intent (`--live-progress` / `--no-live-progress`,
Task-level, or manifest default) becomes durable in the `PREPARED` manifest,
while an inheriting grouped submission freezes the Group's authoritative
`effective_live_progress` under `SharedLockRank.GROUP` (`40`) when continuation
records `Group.pending_submission` and persists it on the `COMMITTED` manifest
(surviving materialization, finalization recovery, queuing, and retries). At
launch, the frozen per-Task boolean is emitted as `QEXP_PROGRESS_DETAIL` (`"1"` / `"0"`)
whenever a launch receives a `QEXP_PROGRESS_PATH` mailbox. Explicit submission choices never mutate a Group, and changing a Group
default affects only new submissions. At launch time, malformed or timed-out
`project/progress-policy.json` reads (or unsafe/symlinked local `evidence/` paths)
fail closed with no progress mailbox while allowing the Attempt to launch normally.

For an existing published Group, `qexp group show GROUP --progress` reports
the effective boolean, policy revision, source (`default` or `configured`), and
`applies_to: new_submissions` in finite human or JSON output. `qexp group set GROUP --live-progress|--no-live-progress` requires exactly one of the two flags,
persists the updated `GroupObservationPolicy` directly on the Group cell (advancing the Group
revision), and returns the changed Group identity and revision. It affects only subsequent
submissions. Missing, malformed, oversized, unsupported, or unreadable configuration is an explicit
command error.

`qexp show TASK` retains all established Task information and prints a
finite compact progress portion. `--details` prints all accepted current metrics
and completeness information once; `--watch` refreshes a compact human view;
`--watch --details` refreshes the detailed view. Details change presentation only, never collection. `--watch --format` and `--watch --json`
remain invalid, while redirected stdout and `TERM=dumb` append mode are supported. Finite JSON stays a single ANSI-free structured result emitting wire
`protocol_version = 3` progress via the single `progress: ProgressView` envelope. A missing
extension is unavailable, not a fabricated empty metric set.

Human viewers use the same-source wire `protocol_version = 3` selector defined
below and never join old metrics to newer progress. The compact view shows stage, current/total/unit,
and may include a truncated message cue and ETA; report and advancement timestamps with age require
`--details`. Details show every accepted metric and omission reason. Unknown totals do
not create a percentage. An old report retains its original absolute time and
age; the 2-second viewer refresh does not imply a new report. No countdown,
interpolation, inferred stall, or forced 100% terminal progress is shown.
Terminal Task truth and final advisory progress are displayed separately.

Rich is only a renderer. With no Rich, ANSI capable terminals use an in-place
text table; terminals without supported cursor control append a timestamped
block only on new data or a Task/observation-state transition. Finite redirected
human output and JSON contain no cursor controls. Frames are bounded to the
viewport, sanitize producer text, disclose omitted rows, handle resize, and
restore terminal styling on exit. A renderer failure ends or degrades only the
viewer.

Acceptance requires command and manifest precedence, idempotent frozen choices,
Group set/read races, unavailable policy fallback, finite/detail/watch and JSON
parity, no-Rich and no-cursor rendering, truthful stale/terminal states, and unchanged training
identity, outcome, and FDs under observer faults. A selected observer may lose
snapshots but must never hold training waiting for its reader or renderer.

### Scheduling diagnostics and retained execution history

User-visible execution history remains Project-owned shared truth. Task and Attempt
identity, assigned Machine and GPUs, claim/lease/fencing evidence, lifecycle
timestamps, terminal result, progress, and shared log references stay below the
Project shared root so an operator can investigate them from another machine or
after the scheduling container has been replaced.

MachineRuntime scheduling diagnostics are a separate bounded, derived view backed by the
bounded telemetry snapshot and fault store (`TelemetryReader`). They record current scheduling
faults, lane health, overflow counts, and residency/wake state. They are not an audit log or
scheduling authority: loss, corruption, staleness, overflow, or a failed write cannot authorize
or prevent a claim, recovery, or execution-state transition. Viewing diagnostics never activates
a dormant Project or starts repair. Missing evidence is `unknown`, not an empty or healthy result.

`qexp agent status` surfaces this telemetry through `AgentStatusView` (`telemetry_coverage`,
`summary_health_state`, `progress_evidence_stale`, `sample_seq`, `lanes`, `gpu_probe`,
`active_fault_count`, `overflow_count`, `idle_summary`, `projects`, `coverage`, and `reasons`).
`qexp agent diagnostics active` and `history` expose the active fault list and bounded history
ring without enumerating dormant Project truth.

#### Diagnostic recovery after an agent restart

After acquiring MachineRuntime authority, the new agent starts with its own `instance_id` and
`boot_id` and publishes fresh telemetry samples (`sample_seq`) so stale evidence from an earlier
instance cannot be confused with the current owner. Ownership conflicts and findings that require
a fresh Project observation remain visible until resolved. A diagnostic backlog leaves startup
and submission available under their usual rules.

### Machine-agent control-plane health

An active machine-agent process does not by itself certify that its control-plane reactor lanes
are advancing. `qexp agent status` therefore reports `lifecycle_state` and `process_alive`
separately from `summary_health_state`, `lanes`, `sample_seq`, and `progress_evidence_stale`.
Human output keeps a healthy view compact and expands partial failures with bounded failure
evidence, affected Projects, and one next action. `qexp agent diagnostics active` and `history`
remain the detailed diagnostic surface; no second diagnostic command is introduced.

Ordinary cycle exceptions are contained at the lane invocation boundary and retried on a later
monotonic deadline without changing scheduling, Project-write, reservation, runner, or Attempt
authority. `BaseException` is not contained. Fault entries retain only stable reason codes,
bounded source metadata, identifiers, counters, timestamps, and coverage markers; raw exception
messages and tracebacks are not written to the fault store.

A safely finalized historical agent termination may retain a cancelled result with no shared
exit code even when the owning machine later observes a signal exit such as `-15`. Restart
reconciliation preserves both observations and allows unrelated queued work to dispatch after
process absence and resource cleanup are proven. Completion of this recovery does not make a
cancelled Task eligible for ordinary retry; unknown termination causality does not become
retry authority.

## 15. Product Boundaries

### 15.1 One Shared Root Per Project

Official shared control root:

```text
<project_root>/.qexp
```

Do not split truth into one `.qexp` root per experiment. Groups, Tasks, Attempts, machines,
claims, events, and internal operations need one project control plane.

The shared filesystem is qexp's coordination transport. qexp does not require a central
network scheduler service. Operators must provide reliable cross-host file locking, atomic hard links,
write visibility after lock handoff, and durable file and directory sync. Participating hosts are also expected to maintain
bounded clock skew through operator-managed time synchronization for `bounded_lease`
pre-launch coordination.

### 15.2 Explicit Machine Identity

Shared mode requires an explicit machine name:

```bash
qexp agent init --machine gpu2a
qexp project register /path/to/project
```

The machine name identifies one MachineRuntime's logical worker in every Project it joins; it does
not attest a physical server. The one global agent retains one shared GPU resource pool.

Operational commands derive the submitting machine from the unique local `MachineRuntime` binding
for the canonical shared root and stable Project ID. Pass `--expect-machine` or set `QEXP_MACHINE`
to assert the local identity. A mismatch reports the expected and actual names, fails
before mutation, and suggests `--worker` for placement intent where applicable. Saved-context machine/runtime fields do not select operational identity or local resource
ownership. `--runtime-root` is an alias for `--machine-runtime-root` and selects the
MachineRuntime root. See [ADR-QEXP-0004](../../adr/qexp/0004-separate-machine-identity-from-task-placement.md).

Equal `--expect-machine` values at multiple command levels are accepted. Conflicting assertions
fail before dispatch. `agent init --machine NAME` names the machine-global identity that every Project
registration uses, and `admin retire PATH --machine NAME` selects an expired peer.

Ordinary Project commands resolve `-p/--project PATH`, `QEXP_SHARED_ROOT`, the nearest initialized
Project in the current-directory ancestry (`cwd_ancestor`, read-only `git`-style upward search),
saved context (`<machine_runtime_root>/cli/saved-context.json`), then the sole enabled registered
Project in `projects-registry.json`. File/manifest input (`run -f`) checks `manifest_ancestor`
before `cwd_ancestor`. A directory and its `.qexp` control directory normalize to the same Project.
An explicit, environmental, or discovered malformed `.qexp` target fails closed instead of falling
through; read-only discovery creates nothing. Common options may occur before or after the command
path, before a submission payload separator. Equal duplicates normalize to one value and conflicting
duplicates fail. Tokens after `run --` (or the command positional) remain literal.

After a valid implicit selection, a command operating on that one Project presents
`Project: <canonical-project-directory>` once before binding-dependent work. Environment, parent
directory, manifest directory, and saved-context selection append `(from $QEXP_SHARED_ROOT)`,
`(from parent directory)`, `(from manifest directory)`, or the home-abbreviated context-file path.
Discovery in invocation cwd itself has no suffix. The default channel is stderr so finite JSON,
quiet IDs, and application-log stdout retain their existing byte contracts. Human status and Task
watch use integrated Project fields. Single-Project human `ps` and `ps --watch` integrate
the full selection line on stdout, including redirected output. Continuous dashboards show it
once per visible frame. A failure before the first flushed frame reports it on stderr. Explicit selection adds no default notice;
machine/global, multi-Project, setup, inventory, saved-context management, help, syntax-error, and
pre-selection failure paths do not perform discovery merely to print one.

Displayed Project, source-file, and locator paths are one-line encoded. Backslash, LF, CR, and TAB
use `\\`, `\n`, `\r`, and `\t`; other C0/C1 controls use lowercase `\xhh`; Unicode line and
paragraph separators and format controls use lowercase four- or eight-digit Unicode escapes.
Other Unicode and spaces remain unchanged, with no enclosing quotes or re-escaping of generated
backslashes.

`qexp use --project <project/.qexp>` is a local default-project selector. It saves a versioned
metadata envelope (`schema_version`, `project_id`, `shared_root`, `updated_at`) without validating
or registering the Project, creating a machine record, or selecting machine identity. `qexp use`
accepts runtime-root options (`--runtime-root` / `--machine-runtime-root`) to select the local
context store, while rejecting machine identity assertions. `qexp project register` is the normal
enrollment path.

`qexp run --worker <name>` (repeatable) selects explicit Task machine placement independently of the
submitting machine. `"current"` and ungrouped omission resolve to the verified local machine, while
grouped omission selects `{mode: "group", machines: []}`. A remote target machine needs valid
current-generation shared Project machine metadata (and active Group Worker membership when grouped),
but qexp does not remotely activate its agent or transfer project files. A target without a
write-eligible registration is reported as described in
[Explicit remote target workers](#explicit-remote-target-workers).

Submission accepts `--project` as either an initialized Project directory or its `.qexp` control
directory, never as an opaque ID. Command input resolves explicit `--project`, `QEXP_SHARED_ROOT`, nearest initialized
invocation-cwd ancestor, saved context, then the sole enabled registered Project in
`projects-registry.json`. File input first resolves the manifest relative to invocation cwd and
then resolves explicit Project, environment, manifest ancestry, cwd ancestry, saved context, and
the sole enabled registered Project. A selected or discovered malformed root fails without falling
through. The result reports the canonical Project directory and source. Discovery is read-only
and never initializes or registers a Project.

### 15.3 Global Agent Residency

Default behavior:

- submission requests a local wake only for an enabled binding without `--no-activate`
- `on_demand` agents exit after true idleness; `daemon` agents remain active
- one machine-global policy selects daemon or on-demand behavior for every binding; enabling or
  disabling a Project does not change it
- in on-demand mode, unresolved demand, maintenance errors, or local execution evidence prevent
  idle exit
- retained Group history alone does not prevent idle exit; a later normal start resumes durable
  obligation work
- qexp does not remotely wake other machines

Local activation participates in the machine lifecycle fence even when the
agent is already running. With Project-I/O isolation, final on-demand exit uses
completed asynchronous service/replay proofs and a matching local activation
generation, not a synchronous shared-root scan under the lifecycle lock.
`--no-activate` still publishes work without requesting this local wake.

Daemon mode is the default; on-demand is explicit:

```bash
qexp agent init --machine gpu2a --agent-mode daemon
qexp project register /path/to/project
qexp agent start
```

`agent start` ensures one detached process and reports current-generation process startup
readiness. Process startup readiness is separate from Project scheduling eligibility: exit 0 and
`ready=true` can coexist with unknown (`null`) or `false` `projects[].write_eligible` values.
A daemon can also start before Project registration, using machine-only readiness; later
registered Projects enter normal scheduling without restarting the daemon.
Use `qexp agent run` for foreground debugging. It has no `--format` option or finite startup
record, and interrupting it does not signal already launched runners. Neither machine initialization nor Project
registration starts a long-lived process.

### 15.4 Local Process Ownership

Only the owning machine agent may:

- start or signal its processes
- operate its local launch backend
- manage its local GPU reservations
- confirm local process termination

Detached runner execution is the execution path. The continuous Task and log commands are
the ordinary observation path.

Cross-machine commands write shared intent and wait for acknowledgements. They do not
directly operate remote PIDs.

### 15.5 Machine-Agent Operations and Enrollment

Global-agent operations are local to the qexp Machine:

```bash
qexp project register /path/to/project
qexp project register --from-pool
qexp project list
qexp project enable <project-id-or-root>
qexp project disable <project-id-or-root>
qexp project remove <project-id-or-root>
qexp agent start
qexp agent status
qexp agent config show
qexp agent config set --log-max-size 10MiB
qexp gpus
qexp gpus 0,2,3
qexp gpus none
qexp gpus all
```

`qexp project register` is idempotent for a valid current binding, preserves its enablement and
effective name, and reports the actual Project ID and shared path. Ordinary registration never
replaces another runtime's owner through recovery adoption. Runtime identity is bound to both its
local random identity and the current Linux host, so copying only the runtime directory cannot renew
authority on another host. `qexp project enable <project-id-or-root>` revalidates registration
authority before enabling new admission. Pre-Format-7 Projects are not upgraded in place; see the
[Format-7 upgrade guide](qexp_upgrade_guide.md#format-7-clean-break-cutover-owner-approved-l3).

`qexp project enable` and `qexp project disable` commit the requested value to
the live registry first, then mirror it to inventory. Their human and JSON
results expose the same fields:

```text
action: project_enabled | project_disabled
status: committed | partially_committed | not_committed | outcome_unknown
requested_enabled: bool
effective_enabled: bool | null
registry_revision: int | null
inventory_revision: int | null
inventory_converged: bool | null
reason: string | null
```

`committed` exits 0 only after both durable records agree. The three non-success
states exit 1. `partially_committed` means registry authority changed but the
inventory mirror did not converge and uses
`reason=inventory_mirror_incomplete`; retry repairs the mirror and does not
invert the committed choice. `not_committed` is allowed only when failure is
positively known to precede registry replacement and the exact previous binding
remains visible; it uses `reason=registry_not_committed`.
`outcome_unknown` covers failure during or after replacement, an unreadable
result, or any state without positive durability proof; it uses
`reason=registry_outcome_unknown`, reports `effective_enabled=null`, and never
claims rollback. A fresh `project list` inspects current visible authority, but
only an idempotent mutation retry establishes durable convergence after an
unknown outcome. Usage and pre-commit authority failures keep their established
CLI error contract. Results do not expose raw exceptions, tracebacks, or private
paths.

Disable is not cancellation. A claim committed before the disable commit keeps
its authority and follows existing launch gates; candidate selection and a
provisional reservation are not committed claim authority. Claims ordered after
the commit fail the enabled-binding guard. Launch-authorized and running Attempts
remain supervised, and re-enablement restores only future eligibility. Borrow
authorization still revalidates current primary demand and cannot reuse a cached
no-demand result from the disabled interval.

After disablement, `qexp project drain PATH --wait` runs settled cleanup on the local binding
and polls until obligations drain or timeout. Unreadable or ambiguous evidence, unresolved
Attempts, and GPU or CPU reservations continue to block local removal.
`qexp project remove PATH` reports a recognized refusal with exit 1 in both
formats. It gives the reason and a remediation command scoped to the selected
MachineRuntime. Shared Project data remains available to other machines.

`start`, `run`, `stop`, `restart`, and `status` are global-agent commands. They operate on the
machine authority and therefore affect every registered Project. Activation-triggering commands
require their Project to be registered; `qexp run --no-activate` may still persist work without
starting the agent.

`restart` waits for the old process to stop and the replacement to start. Its
result reports the available readiness evidence at that point. A later
`agent status` can observe convergence. The running reactor reloads and applies
`agent_mode` (`daemon|on_demand`) live during cycle phase 1, so `agent status`
does not independently report separate configured versus observed modes. Log
rotation settings such as `log_max_bytes` retain next-launch semantics.

Machine runtime loss is not project loss. A replacement machine agent starts from explicitly
registered bindings and does not infer, supervise, or declare the terminal state of processes
from a discarded runtime. Durable ownership and fencing keep an unreachable previously running
Attempt owned with its reservation retained; no automatic retry follows.

`qexp why TASK` reports authoritative Task phase, `ready`, `summary`, readiness
`reasons`, `blocking_dependencies`, `satisfied_dependencies`, `group_name`,
`group_dispatch_state`, `failure_log_tail`, `last_attempt`, and advisory
`ownership_observation`. It does not currently emit a per-Machine intake sample,
`gather_diagnostics.machine_waits`, or `infeasible_width`. Dispatch and launch
use the current binding, ready route, and claim authority.

### 15.6 Scheduling Logs Only

qexp records:

- submission outcome
- placement, queue-rank, pause/resume, and claim transitions
- Attempt start and finish
- cancellation and retry
- failure category and recovery state

Training logs, metrics, checkpoints, and scientific artifacts remain owned by the training
stack.

### 15.7 Machine-Local Scheduling Boundary

Every scheduling decision made by a machine agent must satisfy the following locality boundary:

> A machine agent must be able to make and explain the decision from bounded local observations
> and authoritative Project facts alone, without predicting future execution or coordinating a
> global dispatch plan.

This establishes a strict division of responsibility:

- **`qexp` owns local execution mechanics:** eligibility, ordering, admission, exclusive claims,
  and honest observation of authoritative facts, machine capacity, and observation freshness.
- **The operator (or external orchestration) owns macro campaign optimization:** wall-clock ETA
  estimation, multi-machine timing, deciding which experiment matters most next, and adjusting
  explicit Task or Group controls.

Under this boundary, qexp scheduling must not introduce:

- implicit global scheduling or cross-machine dispatch planning
- distributed capacity withholding (multiple machines simultaneously draining or holding GPUs
  for one shared Task that only one machine can claim)
- runtime-duration or ETA-driven dispatch heuristics
- hidden scheduling state (such as invisible aging, skip counters, or restart-sensitive
  preference rules)
- preemption of running Attempts

Any proposed scheduling capability that cannot be decided and explained locally under these
constraints is outside the normal qexp model and requires an explicit product-level
architectural exception.

## 16. CLI Surface

The CLI surface is organized into Porcelain, Plumbing, and Admin tiers governed by
[`qexp_cli_design.md`](qexp_cli_design.md) (story-line evaluation, concept tiers, option and
target grammar, human output, and help contracts). Within Plumbing, the command rule remains:

> Create work with `run`; operate an existing object with resource then action or Everyday shortcut.

Attempt and Submission Operation remain internal objects: the daily CLI does not provide
top-level `qexp attempt ...` or `qexp submission-operation ...` resource trees. Task-scoped
Attempt facts are available through the bounded `admin attempts` and
`admin log` reads; Submission Operation facts remain exposed through Task/Group JSON,
events, and `admin check`. Control operations for Group cancellation, worker removal, and
cleanup have a bounded read-only diagnostic view through `admin operation`; this does
not make them general execution objects.

### 16.1 Submission and Project Commands

- `qexp agent init --machine NAME`
- `qexp project init [PATH]`
- `qexp project register PATH... | --from-pool`
- `qexp project list`
- `qexp project enable | disable | remove <project-id-or-root>`
- `qexp use --project PATH | --show | --clear`
- `qexp run [--file MANIFEST | [--] COMMAND...]`
- `qexp clone <TARGET> [OPTIONS] [-- NEW_COMMAND...]`
- `qexp project status`
- `qexp machine list | show NAME`
- `qexp project config show [SECTION]`
- `qexp project config set SECTION [OPTIONS]`
- `qexp project config reset SECTION`

Submission results keep their version-1 envelope (`mode`, `outcome`, `project`, `group`,
`operation`, `idempotency_key`, `task_ids`, `preview`, `error`) and existing `error.code`.
JSON mode emits that object within its one stdout value. Human mode writes one concise error
message; `--quiet` keeps stdout reserved for raw values and writes errors only to stderr.
Default output never includes a traceback or unrestricted exception message, and submission
diagnostics are not copied to application log streams.

The progress policy defaults to 30 seconds and accepts finite values greater than or equal
to 1. It applies to subsequent launches and retries, while an already-running Attempt keeps
the policy frozen at launch. A larger interval reduces progress-related local and shared
filesystem writes at the cost of freshness; it is not a visibility deadline or a quota on
arbitrary application I/O.

Per-Task environment overrides (`qexp run -e KEY=VALUE` / `--env`, leading `KEY=VALUE`, manifest
`defaults.env` and `tasks[i].env` where `null` unsets a default, `--no-inherit-env`, and
`--inherit-local-env`) are captured on the Format-7 submission payload alongside the curated 15-key
`resolve_task_env()` submit-time capture allowlist (`submitting_runtime_id`, `captured_present`,
`captured_unset`): `--no-inherit-env` (`inherit_mode="none"`) skips submitter capture so the
executing agent environment remains the base; `--inherit-local-env` (`inherit_mode="local"`) forces
applying the submitter's captured curated `TOOLCHAIN_ENV_KEYS` and `PORTABLE_ENV_KEYS` (plus
`captured_unset` except `PATH`) even across runtimes; `auto` applies toolchain+portable keys on the
same runtime and drops foreign toolchain keys on cross-runtime spillover (applying portable
`captured_present` keys only). Reserved keys (`CUDA_VISIBLE_DEVICES`,
`NVIDIA_VISIBLE_DEVICES`, `QEXP_*`, including `env` wrapper smuggling) are rejected while
`PYTHONPATH` is permitted; values and `env_keys` are omitted from submission and clone payloads. Runner launch resolves
`task_env` synchronously after launch intent (failing closed on error), resolves `argv[0]` against
the resolved child `PATH` (exiting `127` if missing), strips all inherited `QEXP_*` keys (via
`_RESERVED_ENV_PREFIX` in `execution/env.py`), and injects verified read-only `QEXP_TASK_ID`,
`QEXP_GROUP_NAME` (`""` if ungrouped), and `QEXP_ATTEMPT_NUMBER` on every launch. Python
environment variables (such as `PYTHONPATH` or `PYTHONFAULTHANDLER`) may remain in the inherited
agent base environment; `PYTHONPATH` is included in `TOOLCHAIN_ENV_KEYS` and is therefore overlaid
or unset from submitter capture only when `inherit_mode="local"` or same-runtime `inherit_mode="auto"`.

The launch-handoff policy defaults to 30 seconds and accepts finite values from 1.0 through
300.0 seconds. It applies to subsequent launch and retry Attempts and is frozen at shared launch
authorization (`authorize_launch`). The budget covers durable publication of the runner's launch intent; it
does not cover CUDA initialization, application startup, or first progress. A timeout initiates
locked compensation but does not prove that execution is absent. Existing local launch evidence
retains the reservation for recovery. Machine-agent scheduling remains available to other projects
while handoffs are pending; pending Attempts keep their reservations until confirmation or fenced
compensation.

`project config show`, `project config set`, and `project config reset` accept the `lease`, `progress`, and
`launch-handoff` sections. Unqualified `project config show` reports those sections and the Project's
notification policy independently. One malformed section makes the aggregate incomplete.
`agent config show` and `agent config set` operate on the MachineRuntime. Notifications have one
enabled switch and one complete Feishu destination per scope. `qexp notify setup` enables
the global default for the selected MachineRuntime (unless `-p/--project` or `--scope project`
selects a Project). `qexp notify show`, `set`, and `reset` default to `global` scope unless
`-p/--project` is supplied (which implicitly selects `project` scope unless `--scope global` is
explicitly passed) or `--scope project` is passed. A Project's sparse explicit fields override
global values. Destination and signing form one credential bundle. An explicit disable or invalid
Project override suppresses delivery.

`project config reset SECTION` validates the existing state and persists the default-valued policy
file (rather than deleting the file). `notify reset` writes a revisioned tombstone.
Cleanup deletes eligible private credentials later.
Configuration writes retain verified binding, locking, active-claim, and policy-specific guards;
they never rewrite policies frozen into existing Attempts.

### 16.2 Task Commands

- `qexp task list`
- `qexp show`
- `qexp show --watch [--interval <seconds>]`
- `qexp logs`
- `qexp logs [-n|--tail <lines>]`
- `qexp logs -f|--follow [-n|--tail <lines>] [--interval <seconds>]`
- `qexp wait <task-id> [--timeout <duration>]`
- `qexp retry [--supersede-attempt <attempt-id>]`
- `qexp cancel`
- `qexp task move <targets...> (--front | --back) [--dry-run]`
- `qexp task pause <targets...> [--dry-run]`
- `qexp task resume <targets...> [--dry-run]`
- `qexp task placement set <targets...> (--group-pool | --worker MACHINE...) [--dry-run]`
- `qexp task gather <TASK_ID> --worker <MACHINE> [--dry-run]`
- `qexp task ungather <TASK_ID> [--dry-run]`
- `qexp admin attempts TASK_ID [--limit N] [--cursor TOKEN]`
- `qexp admin attempts TASK_ID NUMBER`
- `qexp admin log TASK_ID [--offset N] [--bytes N] [--attempt NUMBER]`
- `qexp task dependencies show TASK_ID`
- `qexp task dependencies add TASK_ID --depends-on ID1 [--depends-on ID2]...`
- `qexp task dependencies remove TASK_ID --depends-on ID1 [--depends-on ID2]...`
- `qexp task dependencies replace TASK_ID [--depends-on TASK_ID]...`

`show --watch` supports terminal and append-mode (`TERM=dumb` or redirected stdout) continuous viewing and rejects `--format` and `--json`. `logs` and
`logs --follow` are raw application-byte streams: stdout is reserved for application bytes,
while qexp diagnostics and stream boundaries use stderr. They do not provide JSON wrapping.
Implicit Project selection is reported once on stderr before log reading or following begins;
Attempt changes, retry following, and file replacement do not repeat it.

`qexp task list --format=json` returns stable Task summary records. In addition to identity,
Fork B+ `placement`, `queue_rank`, `paused`, phase, claim, and GPU fields, each record includes `depends_on_task_ids`,
`dependency_state`, and `dependency_reasons`. The IDs are sorted; a Task with no prerequisites
has `[]`, `ready`, and `[]` respectively. `dependency_state` is `ready`, `waiting`, `blocked`,
or `invalid`; each reason is an object containing the prerequisite `task_id` and its reason.

Dependency Task IDs are resolved only within the selected Project. An edge may cross Group
boundaries or connect grouped and ungrouped Tasks. It grants no control over the prerequisite's
Group: wake, pause, cancel, placement, and Worker Set actions remain scoped to each Group's
own membership. Existing Tasks remain valid prerequisites. An upstream pause may
leave downstream work waiting, while upstream failure or cancellation blocks rather than cancels
the downstream Task. Cleanup rejects a Task while any direct dependent remains anywhere in the
Project.

Format-7 Projects always enable Project-wide Task dependencies with an active reverse dependency
projection. Missing or damaged coverage blocks cleanup and is repaired from Task truth; it does not
change dependency-gate or claim behavior. Cleanup checks coverage at preparation and again
before committing logical deletion. An interrupted cleanup with a matching permanent tombstone
resumes automatically, including repair of its own pending projections.

`task list --name NAME` uses case-sensitive exact matching inside one bounded indexed candidate
page. Names do not become mutation identifiers. An empty result with a continuation cursor means
that the inspected candidate page contained no matches; only `stop_reason: exhausted` proves the
traversal has ended. Name-aware cursors bind the exact name and cannot be reused with another
filter.

`wait` pins the current or next Attempt lifecycle when it starts and never follows a later
retry. It performs direct bounded Task, selected-Attempt, and dependency reads. Its exit codes are
0 succeeded, 1 failed/cancelled, 2 invalid input, 3 blocked, 4 timeout, 5 superseded,
6 observation failure, and 130 caught interruption. Timeout and interruption do not mutate work.

### 16.3 Group Commands

- `qexp group create`
- `qexp group list`
- `qexp group show [--progress]`
- `qexp group set NAME (--live-progress | --no-live-progress)`
- `qexp group wake`
- `qexp group pause`
- `qexp group resume`
- `qexp group cancel`
- `qexp group retry`
- `qexp group worker list | set | drain | resume | remove`

`qexp group list` pages through all published Groups in Group-name order with
no default 7-day visibility cutoff or auto-eviction. `--all` remains accepted
for full inventory. Both views support `--page-size N` (1–1000, default 50). A
live page contains `items`, `next_cursor`, `consistency` and `stop_reason`. An
exhausted index returns `exhausted` and a null cursor. A full intermediate page
returns `page_full`. A scan that reaches its candidate budget before filling the
page returns `budget_exhausted`, including when it found zero matches. Both
cursors continue after the last examined Group and bind the selected view and
filters. The human continuation command preserves explicit machine assertions
and runtime roots and is directly re-executable.

`qexp group wake NAME` verifies an existing Group, records an activity hint,
and attempts local agent activation. It preserves dispatch state and creates no Task. Unknown names fail.
`group show NAME` resolves historical Groups directly. Both commands report
`group_not_found` for a missing Group in JSON output and exit with status 1. An invalid Group name
returns `usage_error` (exit 2). For an unreadable or undecodable Group record, ordinary
`group show` returns an unverified Group view with the underlying reason, a `group_unreadable`
warning, and exit 1.

`--dispatch active|paused` selects one dispatch state, while `--worker-state
active|draining|removing` selects Groups containing at least one matching
worker. `--attention` selects Groups with paused dispatch, a non-active worker,
a pending submission commit, or an active cancellation barrier.
Filters combine by intersection. Human pages with more results print a
shell-safe continuation command.

### 16.4 Agent Commands

- `qexp agent start`
- `qexp agent run`
- `qexp agent restart`
- `qexp agent stop`
- `qexp agent status`
- `qexp agent diagnostics active [--project-id ID] [--reason CODE] [--producer NAME] [--scope TYPE] [--limit N]`
- `qexp agent diagnostics history [--project-id ID] [--cursor TOKEN] [--limit N]`
- `qexp agent diagnostics repair (--dry-run | --apply)`
- `qexp agent name [--set-to NAME]`
- `qexp agent config show`
- `qexp agent config set [--agent-mode daemon|on_demand] [--log-max-size SIZE]`
- `qexp agent config idle-job show | set`
- `qexp cpus [N]`
- `qexp gpus`
- `qexp gpus <ids> | none [--expected-revision <revision>]`
- `qexp gpus all [--expected-revision <revision>]`
- `qexp admin binding [--project PATH]`
- `qexp admin ready --project PATH`
- `qexp admin check --project PATH`
- `qexp admin repair --project PATH [--retry-intervention]`
- `qexp admin clean --project PATH`
- `qexp admin operation REFERENCE --project PATH`
- `qexp admin qualify-mount --project PATH --mode two_endpoint --role {alpha,beta} --probe-run-id ID`
- `qexp admin upgrade status [-p PATH] | advance [--enable-idle-job-activation-writers] [--enable-task-env-writers] | pause -p PATH --reason REASON | plan -p PATH --target TARGET | apply -p PATH --repair-id ID | validate -p PATH --repair-id ID | resume -p PATH` *(Format-7 static `NoActiveUpgrade` shell; explicit `-p/--project` on `admin upgrade status` inspects the target root and fails closed if missing, corrupt, or non-Format-7; `advance` rejects `-p/--project`)*

Project repair follows the durable full-audit contract in
[qexp resumable maintenance](qexp_maintenance.md). `admin repair` keeps its
whole-Project scope and 1--64 `--max-work-items` range, but the limit applies to
one ledger across the invocation. Its JSON envelope reports `shared_root`,
`complete`, `incomplete`, `healthy`, `outcome` (`completed`, `partial`, or
`blocked`), `rerun_required`, `scope`, `phase`, `phases_completed`,
`next_cursor`, `budget`, `repaired`, `repaired_count`, `blocked`,
`blocked_count`, `warnings`, `retry_intervention`, `max_work_items`, `message`,
`findings`, `findings_omitted`, `next_due_at`, and `coverage`. Exit codes are:

- `completed` + `healthy` -> exit `0` (including under `--strict` with warnings)
- `partial` -> exit `0` by default, exit `1` under `--strict`
- `blocked` -> exit `1`

Routine resident recovery is active-obligation scoped and does not inherit the
explicit full audit's retained-history traversal.

`--retry-intervention` applies only to `admin repair`: it retries eligible
`INTERVENTION` obligations except `worker_remove` by creating a successor
obligation that copies the existing phase, cursor, and payload with an
incremented generation (it does not initiate a fresh full-audit source capture).
Ordinary audit continuation uses the saved cursor. The flag never reinterprets
an untrusted legacy cursor or discards Task and Attempt truth.

`agent run` is a foreground debugging stream with no `--format` or finite startup record.
`agent start` reports the result of its bounded startup wait (`ready`, `outcome`,
`instance_id`, `pid`, `detail`, `projects`) and derives per-Project `write_eligible`
from one matching-instance `TelemetryReader` sample for all enabled Projects.
A matching blocking fault yields `false`. Otherwise missing, incomplete or stale
evidence yields `null` with an explicit reason. Only complete and fresh observations
support `true`.
`agent restart` reports process replacement (`action`, `outcome`, `instance_id`, `pid`,
`detail`) without waiting for Project convergence.

If the Agent changes during `agent status` or startup, the live lifecycle owner
(`instance_id`, `pid`, `boot_id`) is authoritative and cannot inherit PID, version,
lane, GPU probe, or health telemetry from an earlier Agent instance. `agent status`
exposes the North Star `TelemetryReader` surface (`lifecycle_state`, `process_alive`,
`instance_id`, `pid`, `boot_id`, `telemetry_coverage`, `summary_health_state`,
`progress_evidence_stale`, `sample_seq`, `lanes`, `gpu_probe`, `active_fault_count`,
`overflow_count`, `idle_summary`, `projects`, `coverage`, and `reasons`). Existing
lifecycle result fields retain their original meaning. Status `sample_seq` identifies
the observed health and fault sample, or is null without a valid matching sample.
An independent lifecycle flush never supplies this value. A matched blocking
fault remains negative evidence even when other observations are partial.

`qexp agent status --json` and `--format json` add three top-level fields:
`cli_version` (the invoking CLI's `qqtools.__version__`), `agent_version` (the
verified running Agent's startup-captured version string, or `null` when
stopped, unverified, or malformed), and `version_mismatch` (a boolean comparing
`cli_version` and `agent_version` after stripping whitespace and any leading `v`).
Comparison describes only what restarting from the invoking CLI would change;
it never infers upgrade direction or protocol incompatibility, never triggers an
automatic restart, and never leaks into `agent stop` or `agent restart` payloads.
Equal version strings do not prove identical editable source trees or
worker/training process versions.
Human `qexp agent status` (default and `--details`) leads with a concise
`qexp agent` hero line carrying the running Agent's version and status,
surfaces `Machine <name>` and GPU/Project counts in the subtitle (including
`CLI v<version>` whenever the Agent version is unavailable or stopped), and
shows a scoped `qexp agent restart` switch cue only for a verified mismatch.

The `active` and `history` commands are finite machine-local reads backed by
`TelemetryReader.read_snapshot` and support human or JSON output. `--limit` defaults to 32
(validated as a positive integer). Both commands accept `--project-id`. `active` reads the
current active fault list and supports `--reason`, `--producer`, and `--scope`. `history` reads
the bounded `history_ring` and supports `--cursor` (a nonnegative integer offset string; malformed
cursors raise a validation error). An absent, unreadable, or unavailable telemetry store returns
an empty result with `coverage` and a stable reason.

`qexp agent diagnostics repair --dry-run` previews local diagnostic reset
without mutating state. Explicit `--apply` requires the nonblocking Rank 10
`scheduler.lock` (failing when a live agent holds the lock) and removes the
local telemetry sample. This clears active faults, fault history and lane observations.
The lifecycle record stays intact. Missing samples report no verified health until
the agent publishes again. Machine `doctor --fix` uses the same reset. Both modes
support human and JSON output and touch only machine-local scheduling diagnostics.

Canonical Everyday, Management, and Admin commands—including `qexp doctor`,
`qexp ps`, `qexp queue`, `qexp show`, `qexp retry`, and `qexp cancel`—follow
the resource-first surface described in [`qexp_cli_design.md`](qexp_cli_design.md).

## 17. Acceptance Checklist

- [ ] Shared mode requires explicit machine identity.
- [ ] A machine is defined as an independently scheduled GPU resource pool, not a physical
      server entity; one physical server may expose multiple non-overlapping machines.
- [ ] One project uses one shared `.qexp` control plane.
- [ ] MachineRuntime owns only machine-local resources; every project retains authority for its
      own queue and execution truth.
- [ ] Machine-agent project bindings use stable project identity, canonical roots, and explicit
      enabled/draining/disabled lifecycle semantics.
- [ ] Live registry enablement is authoritative, inventory is a repairable mirror,
      and enable/disable reports committed, partial, rejected-before-commit, and
      unknown publication outcomes without guessing rollback.
- [ ] The default and environment-overridden machine runtime root produce one global scheduler
      lock for every registered Project.
- [ ] Machine-managed local execution records use stable project-ID composite identity and one
      unified reservation set.
- [ ] Within each primary/borrow admission layer, cross-project dispatch is deterministic
      stable-ID round-robin and a blocked project does not prevent scanning later bindings.
- [ ] Unresolved enabled primary demand blocks later borrow only in its resource
      lane; explicit disable removes later claim/demand eligibility without
      cancelling or releasing existing execution authority.
- [ ] Pre-Format-7 roots fail closed before mutation and are replaced via drained L3 cutover
      (stop, drain, snapshot, and fresh Format-7 initialization; see
      [qexp_upgrade_guide.md](qexp_upgrade_guide.md#format-7-clean-break-cutover-owner-approved-l3)).
- [ ] Machine runtime loss cannot assert process termination or cause automatic retry.
- [ ] Elapsed time never revokes a launch-authorized Attempt, authorizes a signal, or releases its
      reservation; returning supervision retains the same Attempt and fencing token.
- [ ] Agent stop/crash leaves an authorized runner and guardian process group alive;
  restart reconciles the same Attempt and never launches a successor.
- [ ] Offline runner exit evidence records Task and Attempt identity and converges on restart
  within the declared 15-second healthy-host budget; mismatched evidence is retained and diagnosed.
- [ ] Terminal evidence is retained until claim archival and reservation accounting are durable,
  while verified absent local capacity may be released independently of shared finalization.
- [ ] Single Task submission remains YAML-free.
- [ ] New submissions create no public Batch identity.
- [ ] Pre-Format-7 or unsupported Project schema fails closed and is not read or mutated by ordinary commands.
- [ ] Multiple machine-local submissions can populate one Group.
- [ ] Fresh Format-7 Projects initialize flat `schema/version.json` (`format: 7`), `scheduling/rank-authority/`, and CoW `indexes/ready/` directly without legacy activation markers or migration bridges.
- [ ] Ungrouped submissions default to `placement = {mode: "machines", machines: [<verified_submitting_machine>]}` and grouped submissions default to `placement = {mode: "group", machines: []}`.
- [ ] `qexp run [--front] [--group G] [--workers g1,g2] [--worker g1 ...]`, `qexp clone`, and
      `qexp run -f manifest.yaml [--front]` allocate monotonic `queue_rank` blocks using Fork B+
      `placement: {mode: group | machines, machines: [...]}`, and `qexp task move|pause|resume|placement set`
      mutate unclaimed queued Tasks in place without altering Task ID or breaking Invariants 1–3.
- [ ] Unclaimed standalone Tasks pinned to non-current machine(s) require valid current-generation Project machine records and remain claimable only by those machine(s).
- [ ] First-Fit candidate selection (Invariant 1) allows narrower fitting queued Tasks to bypass un-gathered wide head-of-line Tasks (`width > free_capacity`), and Invariant 2 (`primary_demand`) withholds `borrow` capacity only for runnable Primary Tasks or explicitly `Gather`ed Primary Tasks (`group_gpu_limit`, `waiting_gpus`, `active_gather_target`). Pending Gather alone leaves the [Idle Job](#machine-idle-job) delay unchanged.
- [ ] `qexp task gather` / `ungather` enforce Project-scoped single-Machine non-preemptive Gather semantics (`G-01`..`G-18`): durable `placement` and `queue_rank` preserved, `U - w >= W` and `A + w + W <= L` admission barriers, external VRAM suspension, CPU lane independence, and authority-first + fenced maintenance auto-release.
- [ ] `--group` overrides manifest `group.name`; omission of both produces an ungrouped standalone submission.
- [ ] Submission never implicitly adds its origin machine to an existing Group's Worker Set
      (newly created Groups without explicit worker declarations default to the verified submitting
      machine); `qexp run --workers`
      rejects mismatched Worker Sets on existing Groups and rejects `--workers` on ungrouped Tasks,
      while `qexp clone --workers` explicitly appends declared active/new workers to an existing
      Group without removing or replacing existing members (and rejects listed `draining`/`removing`
      workers).
- [ ] `group create --workers` uses an exact explicit Worker Set and defaults to `{current}` only
      when the option is omitted.
- [ ] Both submission input modes may transactionally create a missing named Group without exposing
      uncommitted Group or Worker truth.
- [ ] Existing Task and Group operations use resource-first command namespaces; `show` is the
  structured single-resource observation verb, `logs` is the specialized application-log byte
  stream, and there is no parallel `inspect` spelling.
- [ ] The read-only top-level watch and log viewers exit cleanly on terminal state by default
      and support `--follow-retries` to wait for later retries.
- [ ] Attempt and Submission Operation remain diagnostic internals without top-level daily CLI
      resource trees; bounded Task-scoped Attempt reads expose the supported inspection surface.
- [ ] Every CLI leaf is classified as finite, raw, continuous, or compatibility diagnostic;
      raw and continuous leaves reject structured format selection before domain work begins.
- [ ] Finite JSON and human output use the same canonical result and preserve the same exit code.
- [ ] Idle eligible agents pull fitting queued Tasks from the CoW Ready index (`indexes/ready/`) through a globally exclusive claim.
- [ ] Agents do not pre-claim more work than they can promptly execute.
- [ ] Worker Set expansion and drain work during active execution.
- [ ] Worker removal cannot strand queued Tasks (`post_transition_eligibility` over durable base placement).
- [ ] Pause (both Group dispatch pause and single-Task queued pause) and cancellation linearize against the final launch gate.
- [ ] Every failed claim or launch path releases provisional GPU capacity idempotently.
- [ ] Bulk submission exposes and enforces an explicit idempotency-key contract.
- [ ] Cross-machine retry with the same key reuses the first operation's resolved
  submission context instead of reinterpreting `current`.
- [ ] Running work is never migrated by clearing its claim.
- [ ] Retry keeps Task count and `queue_rank` unchanged and materializes the next Attempt when a claim wins.
- [ ] Open settled Groups may accept later control experiments.
- [ ] Heartbeat loss alone never authorizes silent duplicate execution.
- [ ] Orphan recovery CAS is retired in Format-7 (see
      [qexp_upgrade_guide.md](qexp_upgrade_guide.md#format-7-clean-break-cutover-owner-approved-l3));
      durable launch-authorized Attempts do not expire and resume supervision without token rotation.
- [ ] Grouped recovery respects Worker Set drain/removal and applicable termination intent;
  pause alone does not block the same Attempt from recovering.
- [ ] Terminating Group cancellation preserves pending-machine acknowledgements across CLI
  restart.
- [ ] Remote process operations are performed only by the owning agent.
- [ ] qexp records scheduling facts, not training semantics.
- [ ] Application progress remains Attempt-scoped and advisory; its project reporting policy
  is frozen per launch and never changes execution authority or running Attempts.
- [ ] Product and runtime specs identify unimplemented target behavior explicitly.

## 18. Explicit Non-Goals

- remote SSH or remote agent wake-up
- preserving one bulk-submission invocation as a public grouping
- source snapshots or Git revision enforcement
- protection against source edits while Tasks wait
- training epoch, step, loss, metric, or progress inference
- scientific result aggregation
- artifact and checkpoint management
- physical GPU utilization scheduling outside qexp reservations
- automatic failover after ambiguous machine loss
- arbitrary workflow DAGs
- Slurm-style partitions, priorities, quotas, reservations, or preemption
- global multi-machine dispatch planning, distributed capacity withholding, or macro campaign optimization
- mandatory cross-server log streaming
- hostile multi-tenant authorization and isolation
- backward compatibility or migration for Batch-era `.qexp` data

## Indexed Task history pages

`qexp task list --page-size N [--cursor TOKEN] [--order {task-id,latest}]` opts into live
pagination (default order `task-id`; `--order latest` orders newest first). `N` is 1–1000;
a cursor without a page size uses 50. `--page-size` and `--limit` are mutually exclusive
and cannot be combined (non-paginated `--limit` accepts 1–1000). Existing invocations retain
their output, default limit, and filter semantics.

The Python entry point is the module-level function `list_tasks_page(facade, *, shared_root=None,
phase=None, group=None, name=None, paused=None, lane=None, order="task-id", page_size=50,
cursor=None, candidate_limit=None, budget=None)` in `app/queries/tasks.py`, taking a `QueryFacade`
and backed by `ObservationQueryStore.list_tasks` over 6-view CoW observation shards (`obs:00..0f`).
Continuations must supply the same filters; empty filters mean unfiltered.
Page size may change between requests.

The returned `TaskPageView` contains `items`, `next_cursor`, `has_more`,
`total_matched`, `scanned_count`, `stop_reason`, `coverage`, `reason`, and `meta`.
Raw observation rows do not contain complete dependency fields; JSON enrichment is performed
separately. Multi-page residual-filtered continuations keep `total_matched = None` (never
synthesizing a running sum across live pages). Follow a non-null cursor even after an empty page.
A full final page may require another request to discover the end.

Each candidate is checked against current Task truth. A valid cursor chain returns
a Task ID at most once; inserts or filter changes behind the cursor can be missed.
Pages and dependency reads are not snapshots. Restarting traversal can repeat IDs;
clients requiring restart deduplication retain previously observed IDs. Rebuilding
the projection expires cursors; ordinary Task mutations preserve its generation.

Invalid, expired, or unavailable cursors or projections may return an empty `TaskPageView` with
nonverified `coverage` and explicit `reason` (with default CLI exit 0). Use
`qexp --project PATH admin check` to inspect the Project and `qexp --project PATH admin repair` to
rebuild CoW projections from Task truth.

The bounded path never falls back to scanning historical Tasks. Task-scoped Attempt
listing is bounded; `admin attempts TASK N` resolves and pages archived Attempt
references (`attempts/<task-id>/<number>.<tx_h>.json`), while `admin log` bounds
each byte range. Complete Task/dependency records can be large; index budgets do not
promise a fixed latency independent of dependency fan-out or blocking storage I/O.

## Dashboard observation

`build_ps_summary(facade, *, shared_root=None, group=None, total_limit=50, active_limit=50,
recent_failed_limit=5, recent_terminal_limit=5, recent_failed_since=<default 24h>, now_utc=None,
budget=None)` returns a `PsSummaryView` backed by `ObservationQueryStore.dashboard_summary` with
exact phase counts (`phase_counts`), `paused_queued_count`, `total_tasks`, `active_sample`,
`recent_failed_sample`, `recent_terminal_sample`, `sampled_tasks`, `coverage`, `reason`, and
`meta`. Active samples are drawn round-robin across phase and Group buckets. Failed samples are
sampled separately ordered by latest transition. When active Tasks exist, `recent_terminal_sample`
contains `cancelled` and `succeeded` Tasks ordered by latest transition; when idle
(`active_count == 0`), it merges failed Tasks as well. Equal timestamps sort by ascending Task ID.

When `recent_failed_since` is omitted, it defaults to the last 24 hours relative to `now_utc`
(or current UTC time). Passing explicit `recent_failed_since=None` leaves failed samples
unfiltered by age so callers such as Group settlement notifications continue to observe multi-day
failures. When a `recent_failed_since` UTC string is active, failed samples are filtered against
`phase_changed_at` and `coverage`/truncation accounting excludes age-filtered failures from
falsely reporting `budget_exhausted`.

Sample membership and phase belong to the count revision. Resource requests,
names, progress and exit details reflect the available live evidence. In `ps --json`,
`depends_on_task_ids` is null when Task truth is unreadable and an empty list when a
readable Task has no dependencies. An unavailable projection fails closed with
non-verified `coverage` and an explicit reason; an empty active Project reports six
exact zero counts.

`ps` and `ps --watch` pass a 24-hour `recent_failed_since` window (`now - 24h`): when
active Tasks exist, they show active Tasks followed by at most five failed Tasks from
the last 24 hours, reconciling the `Failed` section heading count with the dimmed
settled footer count whenever older historical failures exist (and omitting the `Failed`
section while retaining the historical failed count in the footer when zero recent
failures exist). An idle Project (`active_count == 0`) still shows its unified
merged five newest terminal Tasks across phases regardless of age, while
suppressing `qexp why` and `qexp retry` follow-up hints for failed Tasks older
than 24 hours. Exact counts include
Tasks outside the display budget or recency window (`ps --json` preserves
`phase_counts["failed"]` as the exact total historical failed count, with any recency metadata
added strictly as optional additive L1 fields). Inexact counts display the observation
coverage state.

## Task list presentations and scoped progress

`task list --view default|progress|placement|overall` and `--fields FIELD,...`
select human presentation only. They are mutually exclusive and invalid with
JSON. Parsing rejects empty, duplicate and unknown fields before Project reads.
Custom fields always put `task` first. Default and no-option tables and JSON
retain their existing output. Presentation does not affect cursor identity.

The ordered presets are:

- progress: `task,state,overall-progress,activity,report-age,location`
- placement: `task,state,requested-gpus,placement,queue-rank,paused,location`
- overall: `task,state,overall-progress,location`

The canonical `task list` field registry contains 25 fields: `task`, `state`,
`phase`, `name`, `group`, `resources`, `requested-gpus`, `placement`,
`queue-rank`, `rank`, `location`, `claimed-machine`, `paused`, `updated`,
`dependency`, `dependencies`, `progress`, `activity`, `report-age`,
`overall-progress`, `overall`, `metrics`, `eta`, `reason`, and `note`
(legacy `home` and `queue` fields are removed in `1.5.0`). Pagination
continuation commands are directly re-executable.
Task identity is `name (task_id)` or the complete ID. Location comes only from
the selected identity-checked Attempt, never claim or historical inference.
Terminal placement is absent.
Only requested dependencies are collected; enriched queries require a positive
limit at most 1000 or bounded pagination.

New human output measures display cells, preserves selected field order, and
uses wrapping or labeled blocks on narrow terminals. IDs, counters, units,
labels and placement are never shortened. Names are dynamically bounded between
24 and 36 cells, messages/reasons to 48 (Activity does not truncate), with an
ellipsis. Redirected output is deterministic. *(Future presentation target:
numbered reason legends linking unavailable observations to a Project-aware
read-only `show TASK_ID --details` action.)* Blocked/failed Task reasons remain
visible.

Activity reports remain arbitrary stage text with optional counters and message.
Overall is explicitly declared completed work, never inferred from activity.
Counters show nearest whole percentage first, comma-grouped numbers, and
`<100%` when rounding incomplete work would reach 100. Unknown/zero totals
have no percentage. Report age for Push reports is time since agent acceptance (excluding
producer wall clock), not a heartbeat; Pull-derived observations use the application log timestamp,
falling back to log-file modification time. Future times show Clock difference. No report and
unavailable evidence differ.
Frozen disabled policy yields Not enabled for Overall (and gates off `qpipeline`
Push SDK writes so default runs stay zero-overhead); a report lacking overall
yields Not provided. Unknown policy never implies disabled. For active
`running` Tasks whose current Attempt has `no_report`, readers enforce
**Accepted Push > On-Demand Pull > No report yet** precedence using a bounded
(`<= 64 KiB` tail, symlink-safe `O_NOFOLLOW`) on-demand log-tail parser over
ordered `qpipeline` rank-0 non-TTY and `tqdm` outputs without ever merging
Push and Pull or pulling terminal/queued/unavailable Tasks; `show --details`
and `show -w --details` display `Progress source: push` or `Progress source: log`.

`qqtools.qexp.progress.Counter` is an immutable (frozen) dataclass accepting positional or keyword
arguments: required `current`, optional `total=None`, optional `unit="steps"`, and optional
`label=None`. `update(..., overall=None)`
replaces the complete report, retaining existing activity arguments and bool
acceptance semantics while coalescing throttled in-window intermediate calls via an initial
unlocked `time.monotonic()` timing check followed by a non-blocking `lock.acquire(blocking=False)`
before updating the coalescing slot (contended calls return `False` without blocking; first ticks
flush immediately and `stage` changes or `current == total` bypass coalescing).
Before storing in the coalescing slot, the fast path still normalizes and
validates activity and `Counter` fields and snapshots up to `MAX_METRICS`
dictionary entries (including scalar snapshotting for mutable duck-typed
values). Counts are exact nonnegative int64; current
cannot exceed
total. Unit is nonempty at most 32 UTF-8 bytes; optional nonempty label is at
most 64 bytes. Invalid arguments return False without channel writes.
`validate_update` accepts the same arguments and returns field-qualified errors
in signature order without I/O or runtime configuration. Metric omission is
valid input. Empty errors do not prove publication.

Wire `protocol_version = 3` separates overall and activity scopes. Human finite/show/watch viewers
read the Push channel (with on-demand log-tail Pull fallback when absent).
JSON `show` exposes the single `progress: ProgressView` envelope with `protocol_version`,
`source`, `observation_state`, `overall`, `activity`, `metrics`, and `completeness`.
Progress payloads enforce a strict 8 KiB (`MAX_PAYLOAD_V3_BYTES = 8192`) mailbox read/write
ceiling with mandatory advancing `local_seq` and a 16 KiB (`16384`) shared snapshot ceiling;
agent-side mailbox observation records `observed_at`.

qPipeline reports committed training steps as overall labeled Training, retaining
them during evaluation using its valid start fact or last committed training
step in the same run. Invalid/missing limits mean unknown total; standalone
evaluation without a training fact remains activity-only.

## Machine Idle Job

A MachineRuntime can opt into one Idle Job command in daemon mode, including
before any Project is registered. The command is machine work: it creates no Task
or Attempt, and does not contribute to experiment counts or completion rates.
On-demand agents reject enablement, and an enabled Idle Job prevents changing
the agent to on-demand mode until it is disabled. Daemon residency remains
independent of this feature.

The configuration key is `idle_job`; the CLI is
`qexp agent config idle-job show|set`. Use `set --disable` to keep the saved command and disable execution. The command accepts quoted argument
strings without shell expansion. GPU selection belongs exclusively to `gpu_ids`;
detectable command assignments of `CUDA_VISIBLE_DEVICES` are rejected. The default
selector `[-1]` resolves to the last sorted GPU admitted by current machine policy
and successful discovery. Selectors must be either `[-1]` or unique nonnegative
integers (duplicates are rejected with `duplicate_gpu_ids`); invalid IDs,
empty inventory, and unavailable discovery fail closed.

Format-7 Projects use the current local admission model directly; see
[qexp_upgrade_guide.md](qexp_upgrade_guide.md#format-7-clean-break-cutover-owner-approved-l3) for
retired-format notes.

The idle delay (default 60 seconds) starts when ordinary CPU and GPU dispatch
observes no training candidate offered for a local claim, pending claim or
launch, or provisional or active training occupancy. A borrow candidate counts
only with a grant. Quiet cycles can include background maintenance, pending
Project I/O, and paused, disabled, ineligible, dormant or undiscovered work.
Idle Job performs no additional Project checks. Failed dispatch or unavailable
local occupancy evidence resets the delay and requires cleanup.

A remote submission can commit after observation and before command startup.
Idle Job may start or continue until dispatch observes work or local admission
intervenes. There is no fixed deadline from remote submission to preemption.
Eligible GPU or CPU work stops the entire instance, including when it requests
other GPUs. Training admission waits for confirmed process cleanup. Idle Job
occupancy must not hide eligible training from this preemption decision.

The agent first durably prepares a single instance, then rechecks idleness and
grants one expiring launch permission. During preparation, status shows
`waiting` with reason `preparing`. Slow local ownership writes leave other
machines free to submit training to the participating Projects. A training
admission that revokes the instance before its final GO prevents the command
from starting. Recovery reconciles the exact owner and requires fresh
authorization for a new instance.

Changing command or GPU configuration, removing a selected GPU from policy,
disabling Idle Job, and stopping the agent reclaim the current instance before
replacement. Cleanup first requests graceful termination (default 10 seconds),
then forces termination. Unconfirmed cleanup remains blocking. Process start
identity prevents signalling a reused numeric PID. Commands must remain within
their inherited process group; detached workloads and external training are
outside the first version's coordination contract.

The persisted Idle Job status envelope records states `disabled`, `waiting`,
`running`, `stopping`, `backoff`, and `blocked` along with configured and resolved
GPUs, process identity, start time, last exit reason, next retry, separate log
path, last observed idle interval, most recent reset (check, elapsed seconds before
reset, and UTC reset time for the lifetime of that supervisor), and optional
`demand_detail` (`idle_job_demand_detail`) for `unknown_demand`.

Public machine status CLI/JSON returns a reduced read-only projection instead of
the full persisted envelope: `idle_summary` (`configured_enabled`,
`capability_status`, `training_admission_impact`, `lease_phase`,
`resolved_gpu_ids`, `blocking_reasons`, `advisory_state`, `detail`, `reason`) and
`capabilities.idle_job` (`disabled`, `healthy`, `degraded`, `blocked`, `unknown`)
with bounded `detail` and `training_admission_impact: "may_block"` when
unresolved ownership or cleanup uncertainty can block GPU or CPU training
admission. `qexp status` and `qexp doctor` expose this `capabilities.idle_job`
projection as well. Agent startup readiness publishes `ACTIVE` before runtime assembly and does
not guarantee that Idle Job supervision is initialized, wait for the idle delay, or guarantee a
successful command launch.
Unexpected exits use a 5-second exponential backoff base capped at 300 seconds;
successful completion clears the failure count. Normal exits also wait before
relaunch, and every retry rechecks training demand.

In the persisted envelope, optional `demand_detail` (`idle_job_demand_detail`)
for `unknown_demand` describes uncertainty with a total count and up to three
sampled Projects when present. Current agents do not attribute dispatch
uncertainty to individual Projects, and more specific supervisor outcomes
supersede this diagnostic. `idle_delay` means the configured delay is running
after a quiet local observation.

A demand observation is live only for the verified current agent instance and an
age of zero through 60 seconds. Retained old, future-dated, stopped-agent, or
unverified observations display as last observed without a duration. The optional
`since` interval is reset by changed blockers, intervening known demand, and
restart, and is null when scope continuity cannot be established cheaply.
Malformed optional evidence leaves base status readable. Status and heartbeat
reads never refresh demand observations or write diagnostic state.

See [Idle Job operation](../../guides/qexp-idle-job.md) for configuration examples,
interpreter/environment rules, shutdown, and troubleshooting.

## Project scheduling readiness and retired binding recovery

Previously committed queued Tasks and applicable implicit Group-pool submissions remain queued
when matching Machines have retired Project registrations. Under frozen O1, new explicit
machine-targeted submissions targeting a `retired`, `superseded`, or missing remote Machine
registration are rejected during preview and submission with `unregistered_target_machine` (the
local self-submission exception permits only a missing local self-registration with an enabled
local binding). Machine details distinguish Project readiness from heartbeat and resource
availability; current Task explanation paths do not emit per-candidate capacity, evidence-freshness,
or responsible-administrator diagnostics.

On the affected host the original MachineRuntime administrator previews the exact binding with
`qexp admin rebind`. Explicit rebind authorization replaces only a proven retired registration
generation. Running work, reservations, unresolved evidence, ownership conflicts or changed
configuration block the transition. Recovery preserves the effective machine name, Project ID,
and runtime identity. The successor starts disabled. Rebind advances through
`prepared -> awaiting_precheck -> awaiting_confirmation -> confirmed` (a failed precheck remains
in `awaiting_precheck`). The precheck reads shared registration evidence and records
`precheck_passed`/`failure_reasons` (`status`: `"completed"` or `"failed"`).
Enablement confirmation publishes and verifies the shared successor registration before enabling
the local binding, returning `action`, `operation_id`, and `status` (`"confirmed"` or `"busy"`),
separate from ordinary `agent status`/`agent start`. Ordinary enable reports the pending recovery
and its continuation. Only the normal agent can verify intake, even on an empty queue.
Existing queued Tasks retain their identifiers and scheduling policy.

See the [operator recovery procedure](../../guides/qexp-project-recovery.md) for the preview,
rebind, resume, confirmation and agent startup commands.

## Single canonical CLI surface, local submission pointer, and Task-scoped Attempt diagnostics

Surface rules, target/option grammar, and human-output contracts
are governed by [`qexp_cli_design.md`](qexp_cli_design.md).

`qexp` exposes one canonical command tree organized into Everyday commands (`ps`, `queue`, `history`, `run`, `clone`, `show`, `why`, `logs`, `cancel`, `retry`, `wait`, `gpus`, `cpus`, `notify`, `use`, `completion`, `up`, `down`, `status`, `doctor`), Management resources (`project`, `agent`, `task`, `group`, `machine`), and single-word `admin` diagnostics/recovery commands (`qualify-mount`, `check`, `repair`, `clean`, `binding`, `ready`, `operation`, `log`, `attempts`, `retire`, `rebind`, `unstick`, `upgrade`). Bare `qexp` prints grouped help split across Everyday, Management, and Admin & Recovery commands without side effects. Common aliases are command-local: `--json` is equivalent to `--format json`, `-p` aliases `--project`, `-q` aliases `--quiet` where submission or `retry` supports quiet IDs, `-y` aliases `--yes` on confirming mutations and initialization, and `-w` aliases `--watch` on `ps`, `queue`, and `show`. Raw/continuous commands (`logs`, `show --watch`, `ps --watch`, `queue --watch`, `agent run`) reject both `--format` and `--json` before performing domain work, while redirected log output preserves application bytes verbatim including non-UTF-8 sequences.

After a freshly committed `run` or `clone` (never on `--dry-run`, failed
submissions, or idempotent key replays), `qexp` serializes and atomically records
a machine-local `@last` pointer keyed by `(MachineRuntime, project_id)` to the
committed `task_id` (the last Task in input order for manifest batches). A local
pointer write error warns on stderr without failing or un-committing the
submission; resolving a missing or cleaned `@last` Task fails with
`target_unavailable` (exit 1).

`qexp clone <TARGET>` follows mutating single-target resolution (full Task ID,
proven-unique prefix, or `@last`, rejecting names, globs, and phase handles
with exit 2), fails closed on uncommitted or cleanup-blocked tasks or missing/corrupt
`SubmissionOperation` metadata (exit 1), inherits task-level `spec`, `name`,
`group`, Fork B+ `placement`, `live_progress`, and task-layer `env`/`inherit_mode` while
resampling submit-side runtime capture and omitting source `depends_on_task_ids`
by default, supports GPU↔CPU lane switching via `--gpus` / `--cpus` / `--cpu`,
sanitizes inherited placement on `--no-group` / `--worker` / `--group` changes,
appends missing active/new workers to an existing Group under `--workers` without
removing or replacing existing members (rejecting listed `draining`/`removing`
workers, whereas `qexp run --workers` keeps exact-match semantics), and emits `OutputKind.SUBMISSION` (`schema_version: 1`, `mode: "command"`) with
environment values and keys (`env_keys`) omitted.

Task-scoped Attempt inspection (`qexp admin attempts TASK_ID`, `qexp admin attempts
TASK_ID NUMBER`) performs bounded numeric paging over archived Attempt references
(`<shared-root>/attempts/<task-id>/<number>.<tx_h>.json`). Bounded log-range reads
(`qexp admin log`), read-only local reservation inspection
(`qexp agent reservations`), explicit-Project Ready index inspection
(`qexp admin ready --project PATH`), binding convergence inspection
(`qexp admin binding`), and in-place unclaimed Task queue controls
(`qexp task move`, `qexp task pause`, `qexp task resume`, `qexp task placement set`)
expose stable finite JSON contracts.

The flat `logs` command, `admin log`, and the log tail in `why` read regular
files within the selected Project’s shared `logs/` directory. They reject symlink
references.

Copyable human Task references use the full ID. Non-copyable GPU slot labels may show an
ellipsis and suffix. Follow-up hints contain at most two distinct actions chosen for the current
view and Task state. They omit the Project locator only when ordinary selection would resolve
the same Project from the same directory and environment.

Passing `--details` on finite human observations (`show`, `ps`, `queue`, `why`, `status`, `doctor`, `project status`, `agent status`,
`project config show`) and resource shortcuts (`gpus`, `cpus`, including edits) adds
diagnostic evidence and copyable follow-up commands while emitting
identical finite JSON to non-`--details` calls. Target resolution distinguishes
read-only lookups (interactive TTY numbered picker for `logs`, `show`, `why`,
`wait`) from mutations (`clone`, `cancel`, `retry`, `task move`, `task pause`, `task resume`, `task placement set`, which accept exact full ID, `@last`,
or a proven-unique ID prefix; phase handles are available for bulk selections)
and rejects names, substrings, globs, or incomplete/ambiguous lookups with exit 2,
even on TTY.
Guarded mutations freeze full IDs, Task revisions, and Attempt identities before confirmation,
recheck them under authority locks, report `BatchMutationResult` (`items` with per-target
`status`, plus `requested_count`, `applied_count`, `skipped_count`, `failed_count`, and
`conflict_count`), and exit 1 when any target is skipped, conflicted, or failed (or 6 on observation failure).
Multi-target `wait` snapshots Tasks or Group members at start under one shared deadline and
aggregates exit codes by precedence `130 > 2 > 6 > 5 > 4 > 3 > 1 > 0`.

For guarded Retry, an `applied` item means the next generation was committed to the Task cell.
Projection updates (`indexes/ready/`) are fenced before commit and published afterward; if
projection publication fails after commit, the authoritative Task truth remains committed and
coverage reports pending projection work until published or repaired. Quiet output still prints
the IDs of `applied` items. An uncertain Task write does not qualify for this result. Inspect
current state before repeating a failed command.

A phase-filtered cancellation omits a Task that leaves the selected phase
before freezing; after freezing, revision or phase drift produces
`status="conflict"` with `concurrent_state_drift`. If the initial batch
observation fails, the command returns exit 6 with an `error` object and empty
`items` (`items: []`). If observation fails during execution, the result retains
earlier outcomes and identifies the affected Task in `items` with a failure
status.

Bounded observation queries (`ps`, `qexp wait --group NAME`) fail closed with unverified coverage (or exit 6
for `qexp wait --group NAME`) when required projections are unbuilt or degraded; they do not fall back to
unbounded directory scans.

### Local binding drain and Format-7 cutover

`qexp project drain PATH [--wait] [--timeout DURATION]` services terminal cleanup on a local
binding. `--timeout` accepts nonnegative duration syntax (e.g. `30s`, `5m`, `1.5s`; default `30s`
when `--wait` is set). The CLI requires local admission to be disabled first (`require_disabled=True`; internal
callers of `drain_project` default to disabling admission when needed). A completed drain exits
0; a `partial` (including unavailable shared verification) or `timed_out` drain exits 2; enabled
admission and other command errors exit 1. `DrainResult` returns `outcome`, `project`,
`drained_attempts`, `remaining_attempts`, `stopped_task_ids`, `warnings`, and `details`.

Pre-Format-7 migration commands (`qexp admin migrate`, `QQTOOLS-COMPAT-0029`) are retired. See the
[Format-7 upgrade guide](qexp_upgrade_guide.md#format-7-clean-break-cutover-owner-approved-l3).
