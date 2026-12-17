---
doc_type: spec
status: active
updated_at: 2026-12-16
archived_at:
---

# qexp Product Spec

## Project format in 1.5.0 (`ranked-queue-v1`)

New Projects use Project format 7 with `required_capabilities: ["task-events-v2", "ranked-queue-v1"]`,
`<project>/.qexp/scheduling/rank-authority.json`, and the `<project>/.qexp/ready_v3/` First-Fit
bucket index initialized in `active` state (with no legacy `.qexp/indexes/ready/` or
`.qexp/operations/availability/` scaffolding). Opening an unsupported or un-activated `cursor_v1`
Project fails closed before mutation. Existing 1.4.7 Projects require the
[coordinated observation upgrade](qexp_upgrade_guide.md#coordinated-observation-upgrade-from-147-to-148)
before ordinary access. Stop agents across the fleet, keep training running and
advance all registered Projects on each machine with
`qexp admin upgrade advance --enable-task-events-v2`. Restart agents after all
machines complete the cutover. Old writers fail the capability check. Background
repair rebuilds indexed observations from committed Tasks. Queries may report an
unavailable or building index during recovery. The earlier ranked queue activation
remains peer-gated after the observation upgrade. The retired `1.4.0` offline Task ID
converter (`qexp admin migrate`) is removed in `1.5.0`. Task, Group, and Attempt metadata keeps
record schema 6. Shared registrations use version 1 with a boolean `recovery_prepared`. Enrollment
publishes a new eligible registration as unprepared until the local rollback journal has been retired
durably. A Project can be inspected or accept unactivated submissions before this machine registers.

Historical terminal (`succeeded`, `failed`, `cancelled`) `cursor_v1` Task records remain directly
readable on disk without an offline rewrite, normalizing in memory to Fork B+ `placement` with
`scheduling = None`. Terminal Attempts with no execution authority store a null authority mode,
preserving their attribution, outcome, and retry restrictions.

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

qexp 1.4.0 allowed a binding to keep a name after the runtime was renamed. Such a binding is
reported as `name_mismatch` by `qexp project list`, `qexp admin binding`, `qexp agent status`
and `qexp ps`, with both names and two mutually exclusive repair options. Restore the registered
name with `qexp agent name --set-to NAME` if every local binding uses it. To keep the current name,
disable, drain, and remove the affected Project, then register it again. Until then the agent
keeps supervising its running Attempts and renewing the registration, but admits no new Tasks
for that binding. Project write commands,
`project enable` and `admin rebind` fail with the same guidance; `project disable` and
`project remove` stay available.

### Explicit remote target workers

`--worker NAME` (repeatable) and YAML `placement: {mode: "machines", machines: [...]}` select any
machine with a current Project machine record (and active Group Worker membership when grouped).
When every named target machine differs from the submitting machine and its shared registration is
missing, expired, superseded, or retired, `--dry-run` reports it in `preview.evidence_gaps` and a
committed submission warns with actionable remediation to restore scheduling or retarget placement.
The submission JSON keeps `schema_version` 1.

## One-time registration protocol downtime exception

For the registration protocol upgrade from qqtools 1.3.27 only, the owner approved
a coordinated downtime deployment on 2026-11-02. Before upgrading, the operator
stops training and **all** old qexp processes across participating machines,
including agents, independent CLI/recovery commands, and residual Project I/O
workers. No old process may restart during the upgrade or write converted state
afterward. Upgrade all packages before starting any new agent. Agents can then
start at different times and automatically convert discoverable registered roots.
No per-Project conversion or activation command is required; `qexp admin upgrade
status` is optional inspection.

This is an explicit deployment precondition, not a remote-process detection
guarantee. Source registration rollback does not honor a new protocol marker;
stopping only agents or replacing package files cannot exclude old writers.
The exception does not change other rolling-upgrade promises. Durable unfinished effects remain recovery
obligations even when their processes have exited. Unavailable roots retry when
accessible; unknown or damaged state blocks conversion without resetting it.
Each newly started machine prepares its own local registration journal before
shared mutations; a shared activation cannot certify another machine's journal.
New Projects use the target protocol directly. Delivery requires released-source
fixtures, crash/retry tests, and actual stop/upgrade/start verification; this
contract alone is not evidence that those checks have passed.

## Retiring an expired peer registration

On a current-format Project, an operator on another registered machine can preview retirement
with `qexp admin retire PATH --machine NAME --plan`. Inspect the generation, lease expiry,
and unresolved work. Resolve active claims and non-terminal Attempts before running
`qexp admin retire PATH --machine NAME --apply PLAN_ID`. A changed registration, competing
reservation, or changed ownership evidence requires a fresh preview. Historical Tasks, Attempts,
logs and machine metadata stay accessible. Once a peer registration is `retired` (or `superseded`
after a logical machine rename), terminal Task cleanup automatically waives that peer's local
acknowledgement inside `acknowledgements[NAME]` (L1-compatible) without waiting for its offline
agent. On return, the retired machine must run `qexp project register PATH` to acquire a fresh
generation. If it re-enrolls reusing its old `runtime_root` (`--adopt-existing`), stale local
reservations and responsibility-ledger evidence self-heal against missing Task truth and completed
cleanup tombstones; any residual `<runtime_root>/logs/<task_id>-*.log` or `<runtime_root>/progress*`
files for Tasks already archived to completed cleanup tombstones remain inert local orphans and do
not block enrollment or execution. Local removal uses `qexp project remove`.

## Record schema 6 clock capability and local-safe execution

This section supersedes prior statements that every qexp path needs chrony. Qualified clock
capability permits `bounded_lease`; without it, machines that satisfy Task `placement`
(`mode: "group"` or `mode: "machines"`) and Group Worker Set rules may win `holder_bound` claims.
Locks, CAS, fencing, process identity, and local GPU reservations still serialize initial execution,
while time-based cross-machine takeover is deliberately disabled.

Machine-pinned Tasks (`placement: {mode: "machines", machines: [m1]}`) are claimable only by `m1`.
Multi-machine (`placement.machines: [m1, m2, ...]`) and group-pool (`placement: {mode: "group", machines: []}`)
Tasks allow eligible active workers to compete in ranked First-Fit order, and the winning machine's
clock capability decides authority mode. Retarget unclaimed queued Tasks in place with
`qexp task placement set TASK_ID --group-pool` or `qexp task placement set TASK_ID --worker MACHINE...`.
Doctor and agent status show provider, full/local-safe capability, authority mode, and exact blocked reasons.

## Historical termination diagnostics

Cleanup and retry authority are separate decisions. Exact terminal convergence
may settle process, claim, and reservation obligations while the historical cause
remains unknown. Current writers never terminate launch-authorized work because a
lease deadline elapsed. Retained agent terminations do not contain immutable
cancellation history and are ineligible for same-Task retry.

`qexp retry TASK_ID --project PATH --format json` rejects cancelled Tasks
without rewriting Task or Attempt history or allocating a successor. Its finite
error names the Task and blocking Attempt and includes a `show` next action
(and adds `qexp clone <task_id>` remediation only when `reason` is
`retry_not_eligible` or `unsupported_evidence`, never when unresolved
recovery/cleanup or conflicting evidence blocks cloning).
`unsupported_evidence` identifies retained agent termination with missing historical
intent proof; `retry_not_eligible` identifies other cancelled execution;
`termination_recovery_pending` identifies unresolved ownership or missing terminal
Attempt evidence; `termination_evidence_conflict` identifies contradictory or
unreadable records. Human output reports the same reason and next action.

Exit code, heartbeat age, missing cancellation fields, and manually inserted
receipts never grant retry authority. Missing cause history alone does not block
safe cleanup or admission of unrelated work. Ordinary failed/orphaned retry and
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
  compensation, and repair protocols once rewritten for the new schema
- the scheduling pitch records rationale and delivery tracking but is not a competing
  normative contract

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

- For 1.4.0 the owner retired direct rolling upgrades from earlier releases on
  2026-12-04. Existing Projects and machines must complete the released 1.3.35
  procedures before the package switch. Close or finish historical migration work
  on the bridge. New installations start directly with the current format.

- Machine-rolling upgrade observation: `qexp admin upgrade status` observes locally
  registered Projects and `qexp admin upgrade advance` attempts bounded shared
  Project work. Optional progress is observational and never a prerequisite for
  activation, compatible admission, or running-workload continuity. A slice can
  inventory one entry, advance part of a large source, or change a stage; it does
  not promise one completed record.

- Agent lifecycle independence: submit and launch a Task, stop or crash only the machine agent,
  allow the real runner to finish, then start the agent and observe the original Task/Attempt
  terminal outcome without manual repair or a successor launch.

- New project activation: `qexp agent init --machine NAME -> qexp project init -> qexp project register -> qexp agent start`
  (Owner-approved surface simplification for `v1.4.3`: replaces top-level `qexp init` with `qexp agent init`.)
- New project submission and observation:
  `qexp agent init --machine NAME -> qexp project init -> qexp project register -> qexp run -- <command> -> qexp ps / qexp show @last / qexp logs @last`
  (Owner-approved surface simplification for `v1.4.3`: replaces `qexp init` -> `qexp agent init` and `qexp submit` -> `qexp run`; `qexp run` accepts `-- COMMAND...` or direct `qexp run python ...` / `qexp run -f MANIFEST`; see [`qexp_cli_design.md`](qexp_cli_design.md) §2.4)
- Legacy Project migration uses the released 1.3.35 bridge: run
  `qexp admin migrate agent --project PATH --machine NAME` there, verify the
  binding and original Attempt outcome, then upgrade to 1.4.0. The owner
  approved retiring this entry point from 1.4.0 on 2026-12-04.

`agent init --machine NAME` initializes or deliberately replaces only the local MachineRuntime identity
and global agent configuration. `project init [PATH]` creates shared Project truth, and `project
register PATH...` enrolls existing Projects in the current runtime. None of these commands starts
the agent. `agent start` waits for current-generation readiness; it never initializes or
enrolls a Project. After MachineRuntime initialization, daemon mode permits startup without
enabled, registered Projects. On-demand mode still requires at least one enabled, registered
Project. Machine-only daemon startup is independent of optional idle work.

The owner-approved compatibility decision of 2026-11-03 relaxes the protected activation
workflow's registration prerequisite for daemon startup only. Machine-only readiness requires
current singleton ownership and completed machine-local ownership/recovery reconciliation.
Unknown registry or ownership evidence cannot establish an empty, ready machine. Existing
Project readiness checks remain required whenever enabled Projects are present.

Unless `--no-activate` is supplied, `run` activates the local agent for an existing binding
and submitted work eventually converges through its normal scheduling lifecycle. `--no-activate`
is an explicit non-activation exception, not an additional prerequisite for the main workflow.

On 1.3.35, `admin migrate agent` handles only a project carrying legacy metadata. It verifies and stops the old
agent, imports that project's local evidence, and enables its binding. If a prior registration from
another machine runtime remains, migration may replace it only after that registration's shared
write eligibility expires; local PID or runtime-path observations cannot shorten this interval. A
failed migration must not mark the project migrated or release or overwrite resources belonging to
another project.

For the 1.3.35 historical bridge, importing a drained schema-6 Project which
still needs the 1.3.15 capabilities establishes the machine binding and defers
agent startup. Run the participant-attested activation on that binding. The
read-only check can report blockers without replaying local registration work.
Normal enrollment continues to require a supported active Project.

## Machine setup, Project enrollment, and image reuse

One local MachineRuntime owns one random runtime ID, one global `agent.name`, one global
residency policy, one Project inventory, and one resource authority. Every Project binding uses
`agent.name` (see [One machine name per MachineRuntime](#one-machine-name-per-machineruntime)).
Names are administrative assertions rather than host attestations.

`qexp agent init --machine NAME [--agent-mode daemon|on_demand]` always means fresh machine setup. The
first invocation creates an identity without prompting. Replacing an existing identity, including
with the same name, requires interactive confirmation or `--yes`, creates a new runtime ID, keeps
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
machine root is used. The result reports the selected path and source, inspected
evidence, passed and blocked checks, and one next action. JSON output uses
`--format=json`. A verified identity is `healthy` with exit status 0. Fresh,
damaged, inconsistent, pending-replacement, or host-unverified state is `blocked`
with exit status 1; an inspection failure is `failed` with exit status 1.
`healthy` covers identity, current-generation, binding, and host-continuity checks
only. It does not certify Agent configuration or readiness. The diagnosis makes
no filesystem changes. Automatic identity restoration is unavailable. Project
metadata maintenance remains `qexp --project PATH admin repair`.

If diagnosis reports `host_continuity_unverified`, preserve the runtime and seek
machine-level evidence of its original host; matching IDs and paths alone do not
authorize repair. `host_mismatch` requires investigation on the original host.
For `replacement_pending`, resume the recorded `qexp agent init --machine NAME`
transaction with its original target and policy. Neither result authorizes
copying an archived identity into the current generation or replacing identity
to make the diagnostic pass.

`--detach-old-runtime` is an explicit recovery-responsibility exception for a copied environment.
It permits unresolved evidence to be preserved in an isolated archive when local execution is
known not to be live. It does not finalize work, release resources, adopt ownership, or prove that
another recovery environment exists. The warning and structured result identify the old and new
runtime IDs, archive, and unresolved obligations. A new runtime never consumes the archive.

`qexp project init [PATH]` creates only shared Project truth and preserves a valid existing Project.
`qexp project register PATH...` and `qexp project register --from-pool` enroll existing Projects
without creating them or starting an agent, always under `agent.name`. The saved inventory
(version 2) is distinct from effective bindings and records stable Project ID, canonical path and
enablement. A missing mount, name mismatch or registration conflict is an entry-specific failure
and does not roll back successful entries.

`qexp project register PATH --adopt-existing` explicitly takes over one registration for this
machine's name that has no active write eligibility. It never replaces an actively eligible
registration. The flag cannot be combined with `--from-pool` or multiple Project paths. Ordinary
registration keeps the existing ownership guard.

`project list` reports inventory-only, registered, disabled, name-mismatch and conflicting entries. `project
remove ID_OR_PATH` removes an inventory-only entry without mounting or reading the Project. A
current binding retains its existing disable, recovery, reservation, and process-safety checks.
Removal and pool enrollment serialize so a stale selection cannot recreate a removed entry.

For an existing live binding, the registry's `enabled` value is the effective
operator decision. The inventory value is a repairable mirror; it remains reusable
intent only while no live binding exists. Registry and inventory revisions are
independent clocks. `project list` preserves its existing `enabled` field as the
stored inventory value and adds `effective_enabled`, `inventory_enabled`,
`inventory_converged`, `registry_revision`, and `inventory_revision`. An
inventory-only entry has `effective_enabled=null`. Human output labels the
registry value as effective and warns on divergence. An unreadable registry is
an operational failure and never falls back to inventory enablement.

`qexp agent name` reads `agent.name`; `qexp agent name --set-to NAME` and `qexp agent config set
--name NAME` update the same locked global value without changing the runtime ID. Either command
fails while a local binding uses another name. The default residency for a new
runtime is `daemon`; `on_demand` is explicit. Legacy per-binding modes migrate once: any enabled
daemon binding selects daemon, otherwise enabled bindings select on-demand; stored bindings are the
fallback and an empty inventory selects daemon.

The running agent may make an idle registered binding dormant after every service
lane proves quiescence against the same durable Project activation checkpoint.
Dormancy only evicts hot machine-local service context. New shared work advances
the checkpoint and is found by a fair cold poll with a budget of four dormant
bindings per scheduler cycle. After the observation interval (five seconds for daemons, 60 seconds for on-demand agents), the fallback revisit envelope is
`ceil(dormant_bindings / 4)` cycles plus filesystem latency. A stopped agent is
not remotely awakened. New borrow claims remain blocked whenever an enabled
binding is omitted from primary-demand inspection. See the
[binding working-set contract](qexp_working_set.md).

Activation delivery is per registration generation. Each consumer advances a
contiguous shared cursor only after all local service lanes have persisted their
handoff. The Project periodically compacts at most 256 activation events into a
durable authoritative-index reconstruction snapshot. Offline and newly
registered consumers below that floor must reconcile the snapshot coverage and
replay the retained suffix before dormancy. Removing a binding retires only its
exact consumer generation through a crash-recoverable machine-local intent. The
command commits registry removal without waiting on the shared Project root; the
agent later performs retirement as bounded isolated Project I/O. A re-registration
while that intent is pending always allocates a fresh generation, so delayed
retirement cannot retire the replacement consumer.

`agent start` is detached and idempotent. Its positive `--timeout` defaults to 30 seconds. Success
requires a fresh response from the current runtime generation, acknowledgement of the requested
policy revision, and authority validation plus an initial scheduler reconciliation for every
enabled inventory entry captured by the invocation. Disabled entries are intentionally inactive;
an enabled inventory-only or conflicting entry prevents readiness. Timeout is non-destructive and
reports every selected Project's reason. `agent run` remains foreground; stop and restart preserve
runner and recovery independence.

Recommended reading order:

- Sections 3-5 explain product position, deployment reality, and goals.
- Sections 6-10 define the durable product model and scheduling contract.
- Section 11 grounds the contract in representative workflows and failure cases.
- Sections 12-16 define commands, observation, and operating boundaries.
- Section 17 is the release acceptance gate.

## Breaking Schema Cutover

The Group/Task/Attempt model intentionally does not provide backward compatibility for
Batch-era control data.

Rules:

- Batch-era control data is not migrated
- the new implementation does not provide legacy readers or compatibility commands
- unsupported schemas fail before any agent or mutating command starts
- the implementation should fail fast on an unsupported schema instead of partially
  interpreting old truth
- the released 1.3.35 bridge upgrades a drained schema-5 root using `qexp admin migrate schema --project PATH --to-schema 6`; it must have
  no active claim or running Attempt, and no mixed-schema runtime is supported

Loss of Batch-era qexp scheduling metadata is a known and accepted product risk. The schema-5
to schema-6 migration is a one-way control-root upgrade, not Batch-era compatibility, export,
or a legacy reader.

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
- idle eligible agents pull fitting queued Tasks from `ready_v3` in ranked First-Fit order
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
- a permanent background service by default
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

After a long period without qexp submissions, agents are likely to have exited. qexp does
not promise remote wake-up. The user therefore needs to SSH into each intended machine and
start or wake its agent.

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

In `ranked-queue-v1` (Fork B+):

1. Task **eligibility** (`placement: {mode: "group" | "machines", machines: [...]}`) is orthogonal to
   **logical queue order** (`scheduling.queue_rank`, total order `(queue_rank, task_id)`).
2. Candidate dispatch uses **First-Fit** across `(queue_rank, task_id)` (Invariant 1): a wide
   head-of-line Task that does not fit currently unreserved GPUs does not block narrower fitting
   Tasks behind it unless an explicit `Gather` overlay is active.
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
automatic retry. Historical `orphaned` records from supported older sources remain readable and
recoverable.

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

Attempt phases are:

```text
claimed | starting | running | succeeded | failed | cancelled | orphaned
```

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
Both command and file modes of `submit` use it so single and bulk creation share one atomic
runtime path.

It is not a public management object. Users do not pause, cancel, retry, or monitor work by
submission-operation ID.

It persists both:

- a canonical raw-request digest over normalized semantic manifest content and
  submission-affecting CLI arguments
- an immutable resolved-context digest covering the original submitting machine, resolved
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

Each agent startup attempt has one instance ID shared by its launcher, lifecycle status, diagnostic
record, and private log directory. Detached stdout/stderr, including interpreter startup and fatal
diagnostics, go to `/tmp/qqtools-qexp-<uid>/<runtime-key>/<instance-id>/agent.log`. The runtime key
binds the canonical MachineRuntime root and runtime ID. Directories and files are owner-only and
must reject symlink, wrong-owner, and non-regular-file substitution. Foreground `agent run` keeps
its terminal streams and records only managed lifecycle diagnostics in the instance log.

The machine-global `agent.log_max_bytes` setting defaults to 10 MiB and accepts an integer byte
count or an integer with `KiB`, `MiB`, or `GiB`, inclusively bounded from 64 KiB through 1 GiB.
`qexp agent config set --log-max-size SIZE` changes the next instance; it does not restart a running
agent, and an idempotent `agent start` keeps the running instance's effective value. Rotation checks
at most once per second and renames the active file to a unique `_agent_<UTC>_<sequence>.log` before
rebinding stdout/stderr to a new `agent.log`. The threshold is a trigger, not a strict cap; arbitrary
native output can overshoot it. qexp does not delete rotated archives or old instance directories,
and `/tmp` cleanup or reboot may remove them.

`qexp agent status` exposes one bounded optional `diagnostics` object in both human and JSON output:
configured and effective rotation sizes, instance ID, log path and current path availability,
capture mode and health, and the last admitted exit summary with its evidence source. Status checks
path metadata but never opens or scans log contents. Missing terminal evidence is
`abnormal_exit_unknown`; qexp does not infer OOM, signal, exit code, or exit time from a vanished PID
or stale heartbeat. Startup failure text identifies the attempted private log path when available.

SIGTERM, SIGINT, and SIGHUP request orderly agent shutdown in both detached and foreground modes.
The exit summary records `stopped_by_signal` and the handled signal number; the private log also
records that number. SIGHUP is neither ignored nor a configuration-reload request. Shutdown retains
running Attempt ownership and does not terminate training processes.

Diagnostic capture and persistence are best effort. Failure is visible as degraded or unavailable
coverage but never grants scheduler authority, changes Attempt or reservation ownership, signals a
runner, or changes readiness and command exit-code semantics. Agent stop, crash, and restart retain
the protected lifecycle-independence workflow.

#### Blocking Project I/O isolation

The machine agent isolates shared Project filesystem work in single-request subprocesses. Within
the supported two-hung-worker envelope, a blocked Project must not block the controller, retain a
transient machine-wide lock across shared I/O, or starve eligible responsive peers. With a finite
eligible roster and returning healthy operations, primary scheduling, supervision, and background
work receive fair service opportunities. Successful completion additionally requires a finite
transaction chain and sufficiently stable shared revisions. The MachineRuntime filesystem and
process table must remain responsive, at least two logical CPUs must remain available, and peers
must be resident or discovered through the existing durable activation contract.

There is no fixed service-completion bound independent of healthy workload, recovery size, or
request count. Registration is not capped to manufacture such a bound. Local process safety and
lease-safe-deadline actions continue independently of worker availability; queued renewal is not
proof of renewed authority, and fairness does not guarantee every lease survives overload.

The mandatory latency qualification is a real-agent scenario with two blocked bindings and one
eligible, already recovered healthy binding B. B has one primary candidate, sufficient local
capacity, and one running Attempt due for renewal. B may already have one responsive background
request in flight at the measurement start. Each complete B worker invocation, including interpreter
startup, Project-lock waits, mutation, applicable notification work, result publication, and exit,
returns within two seconds. From the instant both foreground services are eligible and due, exact
primary claim/admission and application of the running Attempt's renewal result must both complete
within 15 seconds at the default five-second loop interval. At other intervals the qualification
bound is three intervals with a 15-second floor. Queuing a request does not count as completion;
training launch is verified separately. This is a qualification workload, not a universal latency
guarantee. Cold startup, activation, cancellation, terminal recovery, and many-Project operation
retain their functional and isolation requirements and require separate measured validation.

This distinction was explicitly approved on 2026-09-29, replacing the feature's earlier
load-independent 15-second wording. It does not relax readiness, claim exclusivity, capacity
accounting, cancellation grace, running-workload continuity, or recovery safety. Acceptance still
requires real-agent qualification; a specification update is not passing validation evidence.

The supported envelope is at most two simultaneously non-returning Project I/O workers per
MachineRuntime. The fixed worker capacity is four, with at most one live request for one exact
`(runtime_id, project_id, registration_generation)` binding. A third or fourth overdue worker makes
the envelope exceeded; a fifth worker is never created. At that point qexp preserves fencing,
process evidence, and conservative resource accounting, but no longer promises peer progress
through available worker capacity. Ordinary healthy-work queueing does not by itself mean that
the hung-worker envelope is exceeded. A request becomes overdue after ten seconds; overdue is a
diagnostic state, not proof of cancellation, process exit, or an uncommitted shared mutation.

The controller retains machine-local policy and capacity authority. It prepares a typed request,
releases every transient machine-local critical-section lock, and starts a fresh-interpreter worker.
The agent retains its lifetime machine-ownership lock, but the controller never synchronously waits
for a worker under that ownership and the worker never acquires it. The worker may use the existing
Project transactions and Project locks required by that one operation, but it cannot allocate or
release local GPU/CPU capacity or enqueue successor work. Claiming therefore uses a split protocol:
isolated observation, a controller-owned provisional resource offer, an isolated fenced shared
claim/Attempt mutation, then exact result or durable-evidence reconciliation. Timeout, missing
output, worker exit, stale output, stop, or restart never releases an ambiguous offer by itself.

Project-visible stop snapshots use the same isolated worker boundary. Agent cleanup never falls
back to controller-side Project writes or an unbounded thread-pool join. After ordinary workers
are fenced, a short stop-publication epoch uses only remaining executor slots; a blocked binding
may make that cleanup step fail, but it cannot prevent responsive peers from receiving their final
snapshot or prevent machine-local stopped status and diagnostics from being attempted.

Application-progress projection remains a background service, but its already-captured observation
and matching publication form one bounded two-request continuation. After those two opportunities,
that binding must serve a different background family before progress can receive the continuation
preference again. Initial progress therefore does not wait behind an entire repeating maintenance
rotation, while a continuously updating producer cannot starve recovery or maintenance.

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
It cannot overwrite a successor registration or revive an orphaned Attempt;
Attempt recovery remains a separate fenced operation.
An interrupted registration CLI transaction is also recovered automatically. The
isolated worker restores its durable snapshot under machine-local registration and
migration exclusion, then forces a fresh registry turn before recovery enrollment
continues. Operators must not delete a pending or malformed registration journal:
possible partial effects remain fail-closed and replay from that journal.

`qexp agent status --format json` may include a bounded `project_io_isolation` object with protocol
and executor epoch, capacity and free-slot counts, active/overdue/exit-unverified counts, any
retained unreaped-worker count, the supported hang limit, `healthy | degraded | exceeded | unknown`
envelope state, oldest overdue time, and at most four blocking Project IDs. The envelope describes
health, worker and slot counts describe activity, and neither signal alone establishes whether the
executor is quiescent. `healthy` requires an active verified epoch with no overdue,
exit-unverified, unreaped, or protocol-invalid evidence; prepared, responsive active, and
completed-but-unconsumed requests remain healthy activity. `degraded` covers an inactive epoch, one
or two overdue requests, or verified stop-targeted workers that remain unreaped. More than two
overdue requests are `exceeded`. Unverifiable executor, reconciliation, or process-identity
evidence is `unknown` and takes precedence over the other classifications.

`blocking_project_ids` contains only Projects safely associated with the condition that makes
health non-healthy. Ordinary in-flight work is never labelled blocking, and a full executor whose
four workers remain within the ten-second allowance is busy but healthy. Human status places only
`degraded`, `exceeded`, and `unknown` beneath `Attention required`; healthy occupied capacity may
appear separately as `Project I/O activity` with state `in progress`. Stable diagnostic reasons are
`project_io_overdue`, `project_io_capacity_saturated`, `project_io_envelope_exceeded`,
`project_io_result_stale`, `project_io_worker_exit_unverified`, and
`project_io_protocol_invalid`.

Readiness keeps its existing meaning. An overdue Project captured by one `agent start` invocation
remains not ready, so that invocation still times out and exits nonzero. If the detached process
started, the agent remains active, reports the blocking Project/request, and continues serving
healthy peers. Quiescence is evaluated independently from the health envelope. Prepared requests,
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
- **reserved GPUs**: IDs held by active or unexpired provisional qexp reservations; and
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

`submit --file` is the manifest input mode. It means:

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

The Project working set records daily visibility. Group creation, committed append,
Task state changes, Group or Worker controls, and explicit wake refresh activity.
After seven days of inactivity, an eligible agent can remove a settled Group from
the working set once coverage is complete and all obligations are resolved.
With agents offline the Group stays visible until an agent processes its deadline.
Showing or listing Groups leaves this deadline alone.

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

## 9. Fork B+ Ranked Placement and Queue Controls (`ranked-queue-v1`)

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
  - `mode == "machines"` requires a non-empty sorted unique list of machine names; when grouped, every listed machine must belong to the Group's planned active Worker Set; when ungrouped, each listed machine must have a valid current-generation Project machine record
- omitted `placement` defaults to `{"mode": "group", "machines": []}` for grouped submissions and `{"mode": "machines", "machines": [<submitting_machine>]}` for ungrouped submissions
- `"current"` inside `placement.machines` resolves to the verified submitting machine
- `tasks[i].placement` overrides `defaults.placement` (and may specify `machines: [...]` alone when `defaults.placement.mode == "machines"`)
- CLI repeatable `--worker MACHINE` overrides Task placement to `{"mode": "machines", "machines": sorted(unique(workers))}` across single-command, `clone`, and `-f` manifest modes
- removed legacy `cursor_v1` placement keys (`home_machine`, `sharing`, `sharing_mode`, `fallback_machines`, `offer_after_seconds`) and CLI flags (`--home-machine`, `--sharing`, `--offer-after`, `--fallback-machines`, `--fallback-group`) are rejected before Project mutation
- historical terminal (`succeeded`, `failed`, `cancelled`) `cursor_v1` Task records on upgraded Projects remain directly readable without an offline rewrite, normalizing in memory to Fork B+ `placement` with `scheduling = None`

Effective dispatch eligibility (`effective_dispatch_eligibility(task, group, machine)`) is the intersection of:

- `task.state.projection == "queued"`, `not task.is_paused`, no cancellation request, and `active_claim is None`
- when grouped: Group `dispatch_state == "active"`, `machine` is an `active` Group Worker, and `requested_gpus` fits any finite `gpu_limit_gpus`
- `base_placement(task).allows_machine(machine)` (`True` for `mode == "group"`, or `machine in placement.machines`)
- no active temporary `Gather` overlay (`scheduling.gather`) targeting a different machine

### 9.2 Monotonic `queue_rank`, First-Fit, and Single-Task Pause

Every live ranked Task carries `scheduling: {queue_rank: int, paused: bool, paused_at: str | null, gather: {gather_id: str, target_machine: str, generation: int} | null}`:

- **Logical queue order:** `scheduling/rank-authority.json` allocates monotonic signed integer `queue_rank` blocks atomically at submission commit (`max_rank + 1 .. max_rank + k` by default, or `min_rank - k .. min_rank - 1` with `--front` preserving intra-batch input order). Total candidate ordering is `(queue_rank, task_id)`.
- **First-Fit candidate selection (Invariant 1):** Candidate selection traverses eligible `(owner_key, eligibility_key, lane, width)` buckets in `ready_v3` across populated widths `1 .. free_capacity` and picks the minimum `(queue_rank, task_id)` whose dependency gate is `ready`. Wide head-of-line Tasks (`width > free_capacity`) do not block narrower fitting Tasks behind them unless an explicit `Gather` overlay is active.
- **Single-Task pause:** `scheduling.paused = True` (with `paused_at` UTC timestamp and `state.reason = "task_paused"`) applies strictly to unclaimed `queued` Tasks—never to claimed, starting, running, or terminal Tasks. A paused Task is retired from `ready_v3` while keeping its `queue_rank`; resuming clears `paused`/`paused_at` and re-publishes the Task at its original `queue_rank`.

### 9.3 In-Place Unclaimed Queue Controls

Post-submission queue controls mutate only committed, unclaimed `queued` Tasks in place without changing Task ID, Attempt history, or dependency edges (and never migrate or stop a running Attempt):

- `qexp task move <targets...> --front [--dry-run]` allocates a contiguous front rank block (`min_rank - k .. min_rank - 1`). Explicit Task targets preserve their explicit argument order in the allocated block, whereas `@queued` bulk selection sorts matched Tasks by existing `(queue_rank, task_id)` order first.
- `qexp task move <targets...> --back [--dry-run]` allocates a contiguous back rank block (`max_rank + 1 .. max_rank + k`), preserving explicit argument order for explicit targets and `(queue_rank, task_id)` order for `@queued`.
- `qexp task pause <targets...> [--dry-run]` marks unclaimed queued Tasks paused and retires their `ready_v3` entries.
- `qexp task resume <targets...> [--dry-run]` clears single-Task pause and restores `ready_v3` membership at the unchanged `queue_rank`.
- `qexp task placement set <targets...> (--group-pool | --worker MACHINE...) [--dry-run]` updates `placement` in place while preserving `queue_rank` and `paused`, moving `ready_v3` bucket membership atomically when indexable (`--group-pool` requires grouped Tasks).
- `qexp task gather <TASK_ID> --worker <MACHINE> [--dry-run]` and `qexp task ungather <TASK_ID> [--dry-run]` attach or release a Project-scoped single-Machine Gather overlay without modifying durable `placement` or `queue_rank` (§9.3.1).

All four queue-rank/placement controls support `@queued` bulk selection (filtered to unclaimed queued Tasks), `--dry-run` preview, and `--format json` (`OutputKind.TASK_QUEUE_CONTROL`). `task gather` and `task ungather` use single-target write resolution (`mode="write"`: exact ID, proven-unique prefix, or `@last`; no names, globs, or `@queued`).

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
- **G-06:** Target GPU claim for an actively gathered Task requires exact `active_gather_target` evidence (`gather_id`, `gather_generation`); ordinary `ready_v3_bucket_entry` evidence cannot bypass it.
- **G-07:** Competing GPU claims on `(Project, Machine)` revalidate the active Gather slot under authoritative locks so a pre-observed competitor cannot bypass a newly armed Gather.
- **G-08:** Existing running Attempts and valid execution authority remain untouched (strictly non-preemptive).
- **G-09:** GPU Gather never constrains CPU-only (`requested_gpus == 0`) scheduling.
- **G-10:** Machine-wide capacity counts active and valid provisional reservations across all Projects without double-counting the current provisional offer.
- **G-11:** Group GPU limits remain strictly per-Worker `(Project, Group, Machine)`.
- **G-12:** Other Projects' `primary` work remains eligible under ordinary scheduling.
- **G-13:** On the target Machine a pending Gather can block `borrow` (`waiting_for_aggregation`) and keep quiescence `active`. Gather alone never suppresses Idle Job. Ordinary dispatch must observe local training work.
- **G-14:** Read-only paths (`observe`, `primary_demand`, `quiescence`, `queue`, `why`, `--dry-run`) never create, release, repair, or reconcile Gather state; recovery runs only through fenced mutation/maintenance paths.
- **G-15:** Release always clears authoritative `task.scheduling.gather` first, then conditionally unlinks the matching Machine lookup (`gather_id`, `generation`, `task_id`).
- **G-16:** Delayed cleanup/recovery cannot unlink or overwrite a newer Gather generation (ABA-safe via unique `gather_id` + monotonic slot `generation`).
- **G-17:** Unknown/unreadable capacity, Group usage, or registration evidence cannot fabricate `no_primary_demand`, permanent infeasibility, or a safe Gather recommendation.
- **G-18:** Interrupted Gather mutations and offline/retired target Gather slots converge via bounded, fenced maintenance independent of target Machine dispatch capacity.

**Set-subtraction capacity arithmetic & admission barrier on target Machine `g1`:**
Over exact GPU ID sets on `g1` (set subtraction avoids double-counting):
- $V$: policy-visible GPU IDs; $D$: `draining_gpu_ids`; $R$: GPU IDs occupied by active + valid unexpired provisional reservations across **all** Projects (deducting the current provisional offer when already accounted for); $B$: GPU IDs excluded by fresh `skip-busy` `external_vram` evidence (empty under `ignore` or preference-only policies).
- $C = |V - D|$ (structural GPU ceiling), $C_{\text{ext}} = |V - D - B|$ (usable ceiling after `skip-busy` external VRAM), $U = |V - D - R - B|$ (currently usable unreserved GPUs).
- $W$: Gather target `T`'s `requested_gpus` ($W \ge 1$); $L$: target Group Worker's finite `gpu_limit_gpus` on `(Project, Group, g1)` (or $\infty$ if unlimited / standalone); $A$: current active + provisional GPU usage by that Group on `(Project, Group, g1)`.

| Target Gather state | Gather target `T` | Other GPU Task `S` (width $w$) in same Project | GPU `borrow` on `g1` | Scheduler `quiescence` | CPU lane |
| --- | --- | --- | --- | --- | --- |
| **Permanently infeasible** ($C < W$ or $W > L$, or `T` paused/not queued/not ready, Group paused, worker draining/removing/borrow, or target excluded by placement) | Ineligible; emit maintenance hint for fenced auto-release (`gather_released_infeasible`) | Ordinary First-Fit after release | Ordinary demand | Ordinary activity | Unchanged |
| **Unresolved evidence** (unknown visibility, unknown Group usage, unreadable authority/slot) | Conservative unresolved | Conservative blocked/unresolved for affected Project | Deny (`unresolved`) | `pending` | Unchanged |
| **External VRAM suspended** ($C \ge W$ and $C_{\text{ext}} < W$ under fresh `skip-busy`) | Preserve overlay, suspend barrier | Ordinary First-Fit for fitting $w \le U$ | Ordinary primary-demand rules | Ordinary activity | Unchanged |
| **Local Worker quota draining** ($W \le L$ and $A + W > L$, $C_{\text{ext}} \ge W$) | Preserve overlay, wait for local Group usage $A$ to drain | Block same-Group GPU Tasks; allow other-Group GPU Task `S` only if $U - w \ge W$ | Block (`waiting_for_aggregation`) | `active` | Unchanged |
| **Accumulating** ($A + W \le L$, $C_{\text{ext}} \ge W$, $U < W$) | Accumulate | Block all positive-width competing GPU Tasks ($U - w < W$) | Block (`waiting_for_aggregation`) | `active` | Unchanged |
| **Runnable** ($A + W \le L$, $C_{\text{ext}} \ge W$, $U \ge W$) | **Target-first** via `active_gather_target` claim evidence | Surplus GPU Task `S` permitted only if $U - w \ge W$ **and** (if same Group) $A + w + W \le L$ | Block (`runnable_now`) while target demand exists | `active` | Unchanged |

**Automatic release:** Gather is automatically released authority-first when `T` is claimed (`running`), cancelled, terminal, paused, or retargeted away from `g1` via `task placement set`; when Group/Worker/dependency mutations (`group pause|cancel`, `group worker drain|remove|set --role borrow|--gpu-limit-gpus < W`, `task dependencies add|replace` making `T` unready) invalidate eligibility; or when fenced maintenance observes permanent structural infeasibility (`gather_released_infeasible`) or confirmed target offline/retired/expired registration (`gather_released_target_offline`). On release, `T` immediately resumes its original durable `placement` and `queue_rank`.

### 9.4 Claims

A claim is created only when an agent can promptly execute the Task.

Agents must not pre-claim a large queue merely to reserve future work.

A pre-launch claim may be released through a revisioned audited transition. A running
Attempt cannot be migrated by clearing its claim. It must terminate first; later execution
uses a new Attempt.

Claim acquisition uses a TTL-bound provisional local GPU reservation keyed by an
acquisition ID. The reservation is attached to the authoritative Attempt only after claim
and Attempt creation succeed.

Every failure path must compensate idempotently:

- claim loss releases the provisional reservation
- Attempt creation failure releases the claim and reservation
- a lost launch gate cancels the pre-launch Attempt and releases both resources
- local process creation failure marks the Attempt failed and releases both resources
- terminal process reconciliation closes the claim and releases the reservation

The global agent and `doctor` reconcile
reservations against current claims, Attempt state, and local process identity. A machine agent
does this separately for each supervised project and may reconcile only reservations carrying
that project's stable ID. They may delete an expired unattached reservation only after proving
no matching process exists. Ambiguous process ownership becomes blocked recovery work instead of
being treated as free capacity.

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
**Invariant 2** (`primary_demand`), only currently fitting (`runnable_now`) Primary Tasks—and, when
enabled, explicitly `Gather`ed Primary Tasks—block `borrow` on the affected lane. GPU Gather leaves CPU scheduling unchanged.
Un-gathered wide Primary Tasks that do not fit currently unreserved capacity never withhold
capacity from fitting `primary` or `borrow` work, while recording `min_aggregation_needed` so cached
`ready_v3` emptiness witnesses invalidate as soon as free capacity reaches that width. Existing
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

With Project I/O isolation, borrow eligibility comes from independent bounded
`ready_v3` primary scans (`probe_ranked_primary_demand`), not dispatch exhaustion. All enabled
bindings must complete the same scan and emptiness-witness verification round. Missing or changed
evidence denies borrowing without stopping healthy primary work. Un-gathered wide Primary Tasks do
not block borrow (Invariant 2) and instead record `min_aggregation_needed` for witness invalidation;
a request exceeding machine capacity does not count as demand. A proof permits one new local
reservation in the current controller turn and is discarded after restart or prerequisite changes.
CPU and GPU borrow reservations retain their actual admission role for later inspection. Creating
that provisional machine-local reservation is separate from selecting its shared claim request. A
missed request grant neither extends the proof nor forces a full rescan for an already-created exact
offer. Shared claim validation and existing provisional-offer recovery still determine whether it
becomes an Attempt; no training starts merely because an offer was allocated.

`gpu_limit_gpus` is `null` or a positive integer for both Worker roles. `null` removes only the
Group-level GPU limit; visible free qexp GPUs, placement, primary demand, and machine-wide
reservations still apply. A finite limit is checked by GPU count, not Task count. Lowering a
limit below current usage reports `over_limit` and blocks later admission without terminating
work. All writes and outputs use `gpu_limit_gpus`. A borrow Worker is persisted as
`scheduling_role: borrow, state: active`; `draining` and `removing` remain non-claimable.

An enabled local project binding is required on every target machine. `qexp project register`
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

After a rolling upgrade activates Group isolation, an unfinished removal created
by an older release can report `blocked` with `legacy_worker_incarnation_unknown`.
It cannot safely identify a worker that may have been reactivated since the
request. Its Tasks, processes and resources remain untouched. If removal is still
wanted, run `qexp group worker remove <group> <machine>` again, including
`--all` only when termination is intended. New removal operations
recover automatically after interruption and cannot follow a reactivated worker.
The upgrade itself is automatic and preserves running training; it requires no
per-project activation command.

Adding a machine:

- makes it eligible for compatible queued Group Tasks (`placement.mode == "group"` or later retargeted Tasks)
- does not modify running or terminal Attempts
- does not remotely start the agent

Role and GPU-limit changes are Group-lock-linearized. They affect later claims and invalidate
`ready_v3` emptiness witnesses via `groups_digest`, without revoking an already created claim.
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

Removal can remain `converging` while background membership confirmation catches
up. The CLI starts local background advancement after saving the request. It then
reports blocking Task IDs or completes when current membership and changes have
been checked; `--all` does not bypass this confirmation.

Forced removal:

- publishes local termination intent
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
- remaining Tasks stay unclaimed in `ready_v3`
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

Schema-6 treats an individual renewal I/O failure as a visible `suspect` condition, not as
an immediate task failure. The running process and its GPUs remain reserved while qexp
retries supervision without imposing an execution deadline. Users can inspect diagnostics and any pending
termination reconciliation through `qexp admin check --project PATH`.

The shared default lease policy remains available for revocable pre-launch coordination and
supported legacy records. At the launch authorization commit, execution ownership becomes
`holder_bound`; it has no active lease or renewal deadline. A holder that loses shared storage
retains the process and reservation in `isolated` state until shared authority is available again.
Quarantine remains disabled.

qexp must not automatically start a replacement. For legacy records already made `orphaned`, the
ordinary `qexp retry <task-id>` contract remains available without an additional flag. For a
current durable `starting` or `running` Attempt, the explicit operator escape hatch is:

```bash
qexp retry <task-id> --supersede-attempt <attempt-id>
```

It abandons only the named Attempt's qexp ownership and warns that its process may still run and
write external outputs. It does not signal that process or claim it stopped. The old reservation
remains held until its owning machine proves exact process and wrapper absence; a successor must
use independent available capacity. Group retry never performs this operation.

A live process may recover the same Attempt only through a recovery CAS requiring:

- the Task is still `blocked`
- the current Attempt is the same `orphaned` Attempt
- no successor Attempt or newer token exists
- the agent presents the expired token recorded for that Attempt

Grouped recovery also respects current Group control:

- pause allows recovery because the Attempt was already running
- claimable workers may recover
- a draining worker may recover only the same Attempt when launch authorization predates
  the drain request
- removing or removed workers cannot recover execution authority
- applicable Group or Task termination intent rejects recovery and follows its explicit stop
  semantics; loss of authority alone never signals the old process

This recovery CAS is retained for historical `orphaned` records. Ordinary durable-owner restart
keeps the original Attempt and fencing token and reconciles it directly; elapsed time alone never
makes the process obsolete or authorizes termination.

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
qexp run -f runs.yaml
qexp run -f runs.yaml --group qm9-study --front
```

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
- single-Task command submission must not require YAML
- mode-specific options are rejected before activation or publication
- Group is optional for ad hoc Tasks
- `--expect-machine` verifies the local identity. Repeatable `--worker MACHINE` selects explicit Task
  `placement = {mode: "machines", machines: sorted(unique(workers))}`; when omitted, ungrouped Tasks
  default to `[<verified_current_machine>]` and grouped CLI Tasks default to `{mode: "group", machines: []}`
- an ungrouped Task pinned to non-current machine(s) requires valid current-generation Project
  machine record(s) and does not require a Group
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
  Task, Group, rank-authority, `ready_v3`, operation, or idempotency writes. Internal temporary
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
Dry-run displays the keys and references. The bounded human receipt pairs each displayed ID
with its key in input order. The JSON receipt returns the complete ordered ID list. Reusing the idempotency key replays those IDs, while a fresh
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
  resolved Fork B+ placement (`placement_mode`, `placement_machines`), and the submission's Worker Set additions
- a retry loads the existing operation before resolving machine-relative values
- the same key and canonical raw request reuse the first operation's resolved context and
  converge even when retried from another machine (including across `1.4.6 -> 1.5.0` ranked submission upgrades)
- retry never reinterprets `current`, regenerates Task IDs, reallocates `queue_rank` once planned, or recomputes Worker Set additions
  against newer Group state
- the same key with a different canonical raw request fails with an idempotency conflict
- incompatible later Group changes leave completion recoverably blocked; they do not
  silently rewrite the stored submission plan
- a new invocation without the previous key is a new submission
- manifest hashes are not implicit idempotency keys
- `doctor` exposes interrupted operation IDs and keys for recovery
- success output reports Group, created Task count, placement summary, and `queue_rank` allocation
- success output does not report a Batch ID

Working-directory resolution is stable: command input without `--cwd` uses invocation cwd; file
input without a Task/default value uses the selected Project directory; a relative Task/default
value uses the manifest directory; and a relative CLI `--cwd` uses invocation cwd. Absolute values
are preserved after normalization. These paths and the Project resolution source are frozen in the
first operation context and reused on same-key retry.

Human output is the default. `--format json` returns the submission schema version 1 with required
`mode`, `outcome`, `project`, `group`, `operation`, `idempotency_key`, `task_ids`, `preview`, and
`error` fields. Outcomes are `committed`, `rejected`, `pending`, `unknown`, and `preview`.
`--quiet` prints committed Task IDs only and is incompatible with JSON and dry-run. Failed,
pending, unknown, and preview results never present provisional IDs as committed output.

`project` is null before resolution or contains canonical Project `path` and its resolution
`source`. `group` always contains nullable `name`, `source` (`"cli"`, `"manifest"`, `"inherited"`, `"none"`, or `null`), and committed-only `disposition`.
`operation` is null before durable identification or contains `id` and nullable verified `state`.
`task_ids` contains committed IDs in input order only for `committed`; `preview` is non-null only
for successful preview; and `error` is null on success or contains stable `code` and `message`, plus
an optional versioned `diagnostic`.
Preview contains normalized `tasks` with input indexes and per-field sources, `group_action`,
`worker_additions`, and `evidence_gaps`.

Input errors exit 2. Conflicts, operational rejection, `pending`, and `unknown` exit 1. Committed
and preview results exit 0. Stable error codes include `invalid_input`, `context_error`,
`idempotency_conflict`, `submission_aborted`, `submission_pending`, `submission_blocked`,
`commit_unknown`, and `interrupted`. Caught interruption exits 130. A post-commit activation or
finalization error retains `committed`, the verified IDs, and exits 1 with an operational error.

Command and manifest submissions report verified Task IDs and Project-scoped
inspection commands. A preview explicitly reports that it submitted no Tasks.
A committed result describes local activation separately from Task execution.
When activation fails after commit, the result tells the user to keep the IDs
and avoid a duplicate submission, then supplies the scoped follow-up. With
`--no-activate`, the result reports that this command skipped local activation.

Manifest omission is distinct from explicit null. Null optional mappings (`group`, `defaults`,
and `placement`) behave as omitted mappings. `group.name`, `group.workers`, and `name` use their
documented unspecified behavior; `requested_cpus` clears an inherited CPU request; and `env` keys
mapped to `null` unset inherited `defaults.env` entries. Null command, GPU count, working directory,
`placement.mode`, `placement.machines` (when `mode == "machines"`), dependency list, or `tasks` is
invalid. An explicitly empty worker declaration is not omission and must still satisfy placement.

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
- retry is allowed when no active claim exists and either the Task projection and current
  Attempt are both failed, or the Task is blocked and its current Attempt is orphaned
- retry reserves the next attempt number; claim materializes the concrete Attempt record
- stale historical failures are not retried after a newer Attempt exists

For blocked orphaned work, the ordinary manual retry command is itself the explicit operator
decision:

```bash
qexp retry <task-id>
```

Under the Task lock, retry verifies that no active claim exists, increments the fencing epoch,
records an `orphan_superseded_by_retry` audit event, preserves the orphaned Attempt as historical
truth, clears the current Attempt reference, and queues the same Task. The next claim creates a
new Attempt with a higher fencing token.

Retry supersedes the old Attempt's qexp execution authority. It does not inspect the old machine,
claim that the old process stopped, or undo external side effects. No additional duplicate-risk
acknowledgement flag is required. `qexp group retry` remains limited to failed Tasks and
never selects blocked or orphaned work.

For an active durable Attempt, `--supersede-attempt <attempt-id>` is a distinct exact-ID operation
available on both `qexp retry` and `qexp cancel`. It accepts only the current `holder_bound` Attempt
in `starting` or `running`, increments fencing once, records an idempotent supersession receipt
(`target_state` `"queued"` for `retry`, `"cancelled"` for `cancel`), and transitions the Task
without releasing the old reservation or changing the historical Attempt's phase or result.
`qexp retry --supersede-attempt` rejects unresolved cancellation, termination, removal, or cleanup
control (guiding the operator to `qexp cancel --supersede-attempt` when cancellation intent is
present). `qexp cancel --supersede-attempt` permits unacknowledged cancellation or termination
intent so operators can close the deadlock when an owning host is lost or rebuilt, while still
rejecting already-acknowledged termination, active removal, or active cleanup. Human and JSON output
disclose possible duplicate execution and external output writes.

Read-only ownership observation surfaces unsupervised active `holder_bound` claims across `qexp ps`
(understated `↳` cue on affected running rows), `qexp why` and `qexp show` (`Ownership:` status and
copyable `qexp cancel <id> --supersede-attempt <attempt>` in `Next:`), `qexp doctor`
(`unsupervised_running_attempt` finding that remains independent of local `doctor --fix` repairs),
ordinary `qexp cancel` (`Next:` hint when cancelling an already unsupervised running Task), and
`--adopt-existing` on `qexp up` and `qexp project register` (disclosing active claims on the
replaced machine name). Observation never mutates shared Task or Attempt truth.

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

Schema-5/6 commands are:

```bash
qexp admin clean --project PATH --task-id <task-id> [--waive-unregistered-machine <name> ...] [--dry-run]
qexp admin clean --project PATH --older-than DURATION --limit <count> [--waive-unregistered-machine <name> ...] [--dry-run]
```

Bulk cleanup defaults to a 30-day retention window and a hard limit of 100 Tasks.
Only terminal Tasks without active claims, live local processes, or active control-operation
coverage are eligible. A Task is removed with its complete Attempt directory; partial
Attempt-history pruning remains out of scope.

Cleanup is a durable cross-machine control operation. It freezes the required machine set,
waits for every required machine agent to remove Task-local reservations, process manifests,
and logs (or obtain an L1-compatible peer waiver), and only then removes shared Task and Attempt
truth. Required machines are the Task placement/home machines, all historical Attempt machines,
and the machine that prepared cleanup; unrelated registered machines do not block completion.
Until all acknowledgements arrive, the operation reports `waiting_ack` with `pending_machines`;
an offline `eligible` or lease-`expired` required peer therefore delays cleanup rather than
allowing shared truth to be deleted underneath machine-local resources.

Cleanup waivers are L1-compatible additive entries stored inside `acknowledgements[<machine>]`
while preserving `required_machines` unchanged (`acknowledged_at`, `removed: []`, `waived: true`,
`waived_reason`, `waived_by_machine`, and retirement/supersession provenance when present):

- **Automatic peer waiver (`machine_retired` / `machine_superseded`):** during cleanup
  preparation, `waiting_ack` reconciliation, and finalization, any required peer whose lock-free
  validated `machines/<peer>/registration.json` is in `retired` or `superseded` state is
  automatically waived. `eligible`, `expired`, missing, or corrupt/unreadable registrations and
  the invoking local machine fail closed and are never auto-waived.
- **Guarded unregistered-machine waiver (`operator_waived_unregistered_machine`):** repeatable
  `--waive-unregistered-machine <name>` (previewable with `--dry-run`) lets operators waive
  pre-v1.4 legacy declared or historical offline machines that have no `registration.json` (with
  or without `machines/<name>/`) without mutating `registration.json`. Cleanup rejects the flag
  if `<name>` is the local machine, has any `registration.json` (directing `eligible`/`expired`
  peers to `qexp admin retire`), has an active registration-replacement reservation, or owns any
  unresolved shared claims or non-terminal Attempts, and re-verifies `registration.json` absence
  lock-free under `task_lock` before writing the waiver.

While cleanup is pending, the Task carries cleanup intent and cannot be retried, claimed,
cancelled, or offered. After cleanup completes, the cleanup operation remains as a permanent
tombstone: the same Task ID cannot be submitted again. `task_cleanup_started` is emitted when
the operation is prepared, while `task_cleaned` is emitted only after shared deletion succeeds.

Attempt-history retention and Group historical-total behavior require a separate cleanup
spec before implementation changes.

## 14. Observation

Everyday observation should remain Task-first and Group-aware:

```bash
qexp queue
qexp queue --watch
qexp task list
qexp task list --group stage-c1
qexp show task_xxx
qexp show task_xxx --format=json
qexp show task_xxx --watch
qexp logs task_xxx
qexp logs task_xxx --follow
qexp group list
qexp group show stage-c1
qexp group show stage-c1 --format=json
qexp project status
qexp machine list
```

`qexp queue` is an Everyday strictly zero-side-effect (`L0`) read-only spatial queue view over
registered Project Machines and `ready_v3` ranked First-Fit buckets (`ranked_queue_v1`). It renders
physical GPU slot states (always labeling available slots `unreserved`, never `free`), per-machine
waiting candidates ordered by `(queue_rank, task_id)` with head-of-line obstruction reasons
(including capacity, single-Task `paused`, Group pause, and `Gather` overlays), separated
dependency-waiting and CPU-only sections, and copyable Task IDs / `Next:` hints without acquiring
locks, requesting repairs, mutating `ready_v3`, or creating local runtime directories. If a Project
declares an unknown scheduling model, `qexp queue` exits `1` with `completeness: "unsupported"` and
`summary: null` rather than fabricating queue counts.

`qexp status` reports local machine intake, not immediate GPU availability or
whether a submitted Task will run. It does not visit shared Project directories.
The default `--check` covers all enabled Projects and required machine actions,
independent of cwd. `-p PATH` narrows the check to that Project and applicable
machine issues. A live process alone cannot establish readiness. Unreadable
registration records do not establish that there are no enabled Projects.
Top-level `capabilities.idle_job` (`L0` additive observation-only) reports
machine-local Idle Job health (`disabled`, `healthy`, `degraded`, `blocked`, or
`unknown`) without mutating `intake`, `requires_action`, `issues`, or `--check`
exit codes. When unresolved ownership or cleanup uncertainty can block GPU or
CPU training admission, `capabilities.idle_job.detail.training_admission_impact`
is `"may_block"` and human output surfaces the warning.

`qexp doctor` can diagnose the machine without a Project. It includes a recognized
current Project or an explicit target, not a saved or environment-selected one.
See the [CLI design](qexp_cli_design.md) for selection, JSON and exit contracts.
This L0 observation change does not migrate local files, alter dispatch or change
shared lifecycle and ownership rules.

`project status` is a bounded Project overview. It reports the resolved Project path, stable identity and
selection source; exact local participation; machine-wide local-agent evidence; Task observation
index state; configured machine-global agent mode; separately observed mode when it differs; and
explicit next actions. Missing or malformed machine configuration yields a null configured mode
and a bounded warning, including while the agent is stopped. It does not enumerate Task, Attempt, Group, machine, or
operation history. After Project resolution it attempts at most 32 record reads, rejects records
larger than 256 KiB, and reads at most 2 MiB in total. Missing optional evidence produces a useful
partial result with null totals and reasons, never invented zero totals or an inferred stopped
agent. Invalid required Project identity remains an error.

When Project selection is implicit, human `project status` renders the source in its existing Project row
and omits a duplicate Selection source row. JSON status retains the structured selection source and
receives the ordinary Project notice on stderr. If status fails after selection but before rendering,
the selected Project line is emitted on stderr before the error.

Human `project status` starts with the selected Project, local enrollment and the
verified local binding name. It reports when the binding is disabled, expired
or unverified. It distinguishes local agent heartbeat, Project snapshot
freshness, Task index state and diagnostic coverage. An active Task index and
zero scheduling findings each leave Task execution unverified.

JSON retains `next_actions` as an ordered command array and adds
`primary_action`, either null or an object with `command` and `explanation`.
Human output gives the primary action and its purpose. Each follow-up supplies
the known runtime and Project scope. Missing enrollment offers registration
for local execution. Unavailable enrollment evidence points to the local
registry and inventory. Project-scoped diagnostics can explain missing
observations or incomplete coverage.
Scheduler finding details are limited to the bounded samples returned by the
Project summary. These follow-ups require no additional status reads.

For a GPU reserved before launch, Task detail and placement identify its Attempt phase,
reservation owner and launch evidence. Project status reports the safe reconciliation time when
clock evidence permits it. If discovery has stalled and the local owner can advance recovery,
status gives a copyable `admin unstick TASK --expected-target TOKEN` command. It
rechecks the observed claim, returns the Task to its queue after proven expiry and reports
Project requeue and local reservation release separately. A saved command remains scoped to
its original reservation across retries. Pending local cleanup keeps the GPU occupied.

A delayed Project snapshot reports the binding, age of the last successful publication and
unknown scheduling impact. The heartbeat has its own freshness. Read-only diagnostics are
available as optional detail. Snapshot age alone never prompts claim recovery.

Project JSON includes `upgrade` with `state`, `migration`, `phase`,
`admission_blocked`, and `reason`. The overview reads the selected root's canonical
upgrade journal once within the same total budget. It validates journal version,
Project identity, shared root, and all migration entries. The first recorded
`repair_required` migration in journal order supplies all migration fields, even
if an earlier migration is waiting. Additional repairs add an
`additional_repairs` count and a notice in the same warning. A recorded boolean
admission flag describes only that migration's effect on new training; absent or
invalid flags produce null and an unknown-effect statement. A stopped agent or
old journal timestamp never clears a recorded repair.

A valid journal without repair reports `no_repair_recorded` and null
migration-specific fields, without an upgrade warning. An absent optional journal
reports `unknown` / `journal_missing` quietly. Unreadable, oversized, unsupported,
malformed, mismatched, or over-budget evidence reports `unknown`, a short reason,
and the ordinary partial-result warning. A matching local registration permits
one runtime-scoped, shell-quoted `admin upgrade status --project ID` action at the
front of `next_actions`; human output renders that same action. Other Projects
retain enrollment guidance. This diagnostic does not establish overall Project
admission readiness and never advances or repairs migrations.

Initiating Group cancellation, worker removal, and Task cleanup results include an opaque versioned
`operation_reference` plus the internal operation ID. The reference binds Project identity,
operation kind, exact storage key, and operation ID without granting authority. `admin operation` requires an explicitly selected matching Project, accepts at most 4 KiB, validates identifiers
before I/O, and reads only the known active/archive paths with one archival-race retry. Invalid
references exit 2; missing, mismatched, or unreadable records exit 1; a valid blocked operation is
a successful read. Missing history is `not_found`, never inferred expiry. Single-Task cancellation
continues to use `show` and does not fabricate an operation record.

`show` remains the structured single-resource snapshot verb. The target CLI does not
define a parallel `inspect` spelling. `logs` is the specialized application-log
byte-stream command; it is not another structured resource view.

`show` includes optional Attempt-scoped application progress. Progress is advisory:
it cannot renew a lease, change a claim, determine Task health, or publish completion.
Human output distinguishes pending execution, no accepted report, an available snapshot,
and an evidenced unavailable observation. Available timestamps show both absolute UTC time
and relative age. JSON preserves the legacy `available|unavailable` status while adding the
richer observation state and bounded reason. Retry never displays an older Attempt's report.

Finite structured commands collect one canonical result before selecting JSON or human
presentation. JSON serializes that result without presentation wrappers. Human rendering may
derive labels and summaries only from the same result; it does not perform additional Task-history
queries. Optional empty rows are omitted unless absence is itself decision-relevant. Output uses
distinct operator vocabulary for `No results`, `No matches in this page`, `Unavailable`, `Partial`,
`Accepted`/`Waiting`, `Blocked`, `No change`/`Already`, and `Completed`.

`show --watch` refreshes a compact human Task view on terminal stdout. It follows the
stable Task ID, shows authoritative Task phase and reason, and includes only a consistently
selected current or terminal Attempt and its advisory progress. Its persistent header shows the
canonical Project directory; an implicit direct watch includes its actual selection source, while
an explicitly bound viewer omits a source suffix. It rejects `--format` because no
structured event-stream contract exists. `logs` and `logs --follow` reject `--format`;
they emit application log bytes to stdout as they become readable and send qexp boundaries and
diagnostics to stderr; redirected stdout is supported. Both commands poll shared storage and
therefore cannot force application buffers to flush or promise a visibility deadline.

Continuous observation is read-only. Closing or interrupting a viewer does not signal a runner,
cancel work, start an agent, or change shared authority. By default, both top-level viewers render or
drain the terminal result, print a concise status summary to stderr, and exit 0 (while continuing to wait
if a retry Attempt is already queued during the terminal transition). Pass `--follow-retries` to keep
either viewer open waiting for later retry Attempts after a terminal result.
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
- blocked and orphaned work
- Worker Set state
- Group-pool and machine-pinned placement distribution

`top` currently reports project-wide counts, Tasks, and machine views. It does not define `--all` or `--group` filters.

GPU terminology must use:

```text
visible reserved unreserved
```

`unreserved` means not reserved by qexp. It does not mean physically idle.

### Training-safe live observation

The extended live view is opt-in observation for new Tasks. It never changes the
submitted command's `output_mode`, stdout/stderr descriptors, training control,
or cancellation authority. The application may report progress without an
observer, and exiting a viewer leaves training running. Existing progress-v1 and
Attempt logs remain available. A Task without structured reports keeps its log
view; attachment does not instrument an already running process.

`qexp run --live-progress` and `--no-live-progress` are mutually exclusive
for command and file input. Omission inherits. A manifest accepts exact boolean
or null at `defaults.live_progress` and `tasks[].live_progress`; omission and
null inherit. Strings, numbers, and duplicate YAML keys are errors. Resolution
order is invocation, Task, manifest default, Group default, then false. The
choice is frozen with the first preparing Submission Operation and survives
replay, queuing, and retries. Explicit submission choices never mutate a Group.
Changing a Group default affects only new submissions. A missing Group created
by submission starts with false; unavailable optional policy freezes false for
inheriting Tasks with a bounded diagnostic, while explicit Task choices survive.

For an existing published Group, `qexp group show GROUP --progress` reports
the effective boolean, policy revision, source (`default` or `configured`), and
`applies_to: new_submissions` in finite human or JSON output. `qexp group set GROUP --live-progress|--no-live-progress` requires exactly one of
the two flags and returns the changed Group identity and revision. Missing,
malformed, oversized, unsupported, or unreadable configuration is an explicit
command error except that a missing policy record means the built-in false
default. Policy setters do not alter Group truth or its revision.

`qexp show TASK` retains all established Task information and prints a
finite compact progress portion. `--details` prints all accepted current metrics
and completeness information once; `--watch` refreshes a compact human view;
`--watch --details` refreshes the detailed view. Details change presentation
only, never collection. `--watch --format` and redirected watch output remain
invalid. Finite JSON stays a single ANSI-free structured result: its existing
`progress` field keeps the v1 shape, with separate `progress_extended` and
`selected_progress_version` (`1`, `2`, or null) fields. A missing extension is
unavailable, not a fabricated empty metric set.

The legacy JSON selector chooses v1/v2 by accepted report time, preferring v2
on a tie. Human viewers use the cross-version same-source selector defined
below, including v3. They never join old metrics to newer progress. The compact view shows stage, current/total/unit, message, and report
age; details show every accepted metric and omission reason. Unknown totals do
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

MachineRuntime scheduling diagnostics are a separate bounded, derived view. They
may record current scheduling faults, normal waits, incomplete probes, service
cost, residency/wake state, and sampled CPU/GPU admission decisions. They are not
an audit log or scheduling authority: loss, corruption, staleness, overflow, or a
failed write cannot authorize or prevent a claim, recovery, or execution-state
transition. Viewing diagnostics never activates a dormant Project or starts
repair. Missing evidence is `unknown`, not an empty or healthy result.

`qexp project status` and `qexp agent status` may add an optional
`scheduler_diagnostics` object. It is distinct from the existing agent process/log
`diagnostics` object, does not change existing exit status, and is rendered as a
separate `Scheduling diagnostics` section. Project status reads only the selected
binding summary within its existing bounded-read budget. Agent status reads only
the machine summary and never enumerates dormant Project truth.

Termination restart findings use this bounded scheduling-diagnostics channel. Human and JSON
views expose a stable reason plus Project and Attempt identity; they do not include commands,
environment values, process records, or unbounded stored content. Stable reasons include
`termination_exit_code_invalid`, `termination_exit_observation_mismatch`,
`termination_process_identity_present`, `termination_reservation_release_pending`, and
`termination_reservation_conflict`. Release pending is repairable and remains visible until the
guarded idempotent effect settles. Invalid evidence remains visible and keeps that Project in
`authority_recovering`; temporary read, identity-inspection, lock, or ambiguous-write failures are
reported as unavailable or deferred work rather than persisted as invalid evidence. These
diagnostics are derived observations and grant no repair, signal, release, or claim authority.

#### Diagnostic recovery after an agent restart

After acquiring MachineRuntime authority, the new agent retires scheduling findings
whose validity ended with the former instance. History keeps their final observation
with disposition `superseded`. Ownership conflicts and findings that require a
fresh Project observation stay visible. Repeated publication attempts during one
overdue interval update one finding for the same registration and agent instance.
An accepted newer snapshot for that registration closes its episode.

From the original Project, `qexp project status` shows the local agent heartbeat and the
selected registration's last successful snapshot separately, with their freshness.
It also shows diagnostic coverage and its scope. JSON adds `local_agent.heartbeat`,
`project_snapshot`, `scheduling_readiness`, and `diagnostic_recovery`. A heartbeat,
diagnostic count, or successful snapshot alone cannot establish Task dispatch.
Project status remains read-only.

Restart can return while recovery is pending. Its result and subsequent Project
status show known progress or a blocker. After retirement, Project status keeps
verification pending until current coverage and a successful snapshot for the same
registration have been observed after recovery. When operator action is needed,
the command shows the MachineRuntime and a copyable repair preview. A diagnostic
backlog leaves startup and submission available under their usual rules.

### Machine-agent control-plane health

An active machine-agent process does not by itself certify that its control-plane heartbeat is
advancing. `qexp agent status` therefore exposes an additive `control_plane_health` view, separate
from `agent_state`, with independent heartbeat and authority lanes. Human output keeps a healthy
view compact and expands a partial failure with the heartbeat state, bounded failure evidence,
affected Projects, and one next action. `qexp agent diagnostics active` and `history` remain the
detailed diagnostic surface; no second diagnostic command is introduced.

Heartbeat health is one of `healthy`, `retrying`, `degraded`, `stalled`, `stopped`, or `unknown`.
The first responsive failed cycle is `retrying`. Three expected heartbeat intervals define the
stale threshold: responsive failures beyond that last-success envelope are `degraded`, while a
cycle that has not completed is `stalled`. `stopped` means the agent is expected to run but its
heartbeat thread is not alive. Missing, malformed, mixed-version, or inconsistent local evidence
is `unknown`, never healthy. A successful later cycle resolves a retrying or degraded episode.

An ordinary heartbeat-cycle exception is contained at the background-loop invocation boundary and
retried on a later monotonic deadline. It does not change scheduling, Project-write, reservation,
runner, or Attempt authority. `BaseException` is not contained. JSON and scheduling diagnostics
retain only stable reason codes, exception class, bounded source location, identifiers, counters,
timestamps, durations, and a sanitization or coverage marker. Exception messages and tracebacks
remain only in the owner-private rotating agent log.

The main lifecycle loop independently checks heartbeat thread liveness and monotonic cycle age. It
does not cancel, join, replace, or start a second live producer. A controlled restart is the V1
recovery action. If the old process cannot stop within the bounded replacement policy, restart
reports `recovery_blocked` with instance/liveness evidence and does not start another agent.
Already authorized workloads retain the lifecycle-independence behavior.

For each current registered binding generation, the local health view tracks the bounded
`machine_snapshot_publish` progression through `intent`, `queued`, `started`, `result_ready`,
`consumed`, `backoff`, and `published`. It binds evidence to runtime, agent instance, registry
revision, registration generation, and executor epoch. Status reports only a bounded worst-first
sample and an omitted count. A selected Project may show a matching local warning, but stale shared
heartbeat evidence alone never declares a remote agent dead.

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
network scheduler service, but cross-machine features depend on verified shared-filesystem
visibility, atomic-write, and exclusive-claim semantics.

**Assumption / Unverified**:
The exact supported filesystem profiles and cross-host locking primitive must be validated
and documented by the runtime specification and ADR before cross-machine dispatch ships.
Participating hosts are also assumed to maintain bounded clock skew through
operator-managed time synchronization for `bounded_lease` pre-launch coordination.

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
before mutation, and suggests `--worker` for placement intent where applicable. Saved-context
machine/runtime fields and standalone `--runtime-root` inputs do not select operational identity or
local resource ownership.

Equal `--expect-machine` values at multiple command levels are accepted. Conflicting assertions
fail before dispatch. `agent init --machine NAME` names the machine-global identity that every Project
registration uses, and `admin retire PATH --machine NAME` selects an expired peer.

Ordinary Project commands resolve `--project PATH`, `QEXP_SHARED_ROOT`, the nearest initialized
Project in the current-directory ancestry, then saved context. A directory and its `.qexp` control
directory normalize to the same Project. An explicit, environmental, or discovered malformed
target fails instead of falling through; read-only discovery creates nothing. Common options may
occur before or after the command path, before a submission payload separator. Equal duplicates
normalize to one value and conflicting duplicates fail. Tokens after `run --` (or the command positional) remain literal.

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

`qexp use --project <project/.qexp>` is a local default-project selector. It writes only a
canonical `shared_root`; it does not validate or register the Project, create a machine record, or
select machine identity. `qexp project register` is the normal enrollment path. `qexp use` rejects
machine/runtime inputs. The legacy `admin migrate agent` workflow still requires explicit machine identity and may receive an
explicit custom legacy runtime.

`qexp run --worker <name>` (repeatable) selects explicit Task machine placement independently of the
submitting machine. `"current"` and ungrouped omission resolve to the verified local machine, while
grouped omission selects `{mode: "group", machines: []}`. A remote target machine needs valid
current-generation shared Project machine metadata (and active Group Worker membership when grouped),
but qexp does not remotely activate its agent or transfer project files. A target without a
write-eligible registration is reported as described in
[Explicit remote target workers](#explicit-remote-target-workers).

Submission accepts `--project` as either an initialized Project directory or its `.qexp` control
directory, never as an opaque ID. Command input resolves explicit `--project`,
`QEXP_SHARED_ROOT`, nearest initialized invocation-cwd ancestor, then saved context. File input
first resolves the manifest relative to invocation cwd and then resolves explicit Project,
environment, manifest ancestry, cwd ancestry, and saved context. A selected or discovered malformed
root fails without falling through. The result reports the canonical Project directory and source.
Discovery is read-only and never initializes or registers a Project.

### 15.3 Global Agent Residency

Default behavior:

- local work submission automatically starts the current machine's agent when needed, unless the
  run invocation uses `--no-activate`
- `on_demand` agents exit after true idleness; `daemon` agents remain active
- one machine-global policy selects daemon or on-demand behavior for every binding; enabling or
  disabling a Project does not change it
- in on-demand mode, unresolved demand, maintenance errors, or local execution evidence prevent
  idle exit
- retained Group history and optional `group-service-v1` maintenance locators do not by themselves
  prevent idle exit; a later normal start resumes their durable work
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

`agent start` ensures one detached process and waits for captured enabled Projects to be ready.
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

### 15.5 Machine-Agent Operation and Migration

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
authority before enabling new admission. An existing Project without the global-agent machine-record
marker must use the 1.3.35 bridge command `qexp admin migrate agent --project PATH --machine NAME`. It
stops only a verified old agent process, imports local execution evidence, registers the Project,
and then starts or wakes the global agent without
terminating already running training processes. Late immutable runner evidence is drained from
the legacy runtime instead of permanently mirrored. Repeating a completed migration preserves
the binding's current operator-controlled enabled or disabled state.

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
inventory_converged: bool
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

After disablement, `qexp project drain PATH --wait` can settle a previously
captured producer-only control-plane diagnostic. This local repair also works
when the shared Project is unavailable or the binding reports `name_mismatch`.
Unreadable or ambiguous evidence, unfinished writer capture, unresolved
Attempts and GPU or CPU reservations continue to block local removal.
`qexp project remove PATH` reports a recognized refusal with exit 1 in both
formats. It gives the reason and a remediation command scoped to the selected
MachineRuntime. Shared Project data remains available to other machines.

`start`, `run`, `stop`, `restart`, and `status` are global-agent commands. They operate on the
machine authority and therefore affect every registered Project. Activation-triggering commands
require their Project to be registered; `submit --no-activate` may still persist work without
starting the agent.

`restart` waits for the old process to stop and the replacement to start. Its
result reports the available readiness evidence at that point. A later
`agent status` can observe convergence. Lifecycle status reports configured
`daemon|on_demand` policy separately from a differing observed process mode.

Machine runtime loss is not project loss. A replacement machine agent starts from explicitly
registered bindings and does not infer, supervise, or declare the terminal state of processes
from a discarded runtime. Durable ownership and fencing keep an unreachable previously running
Attempt owned with its reservation retained; no automatic retry follows.

`qexp why TASK` shows a sample of matching Machines and their Project intake
reasons. An unpublished or expired intake observation, an expired
confirmation, and pending scheduling verification describe the available
evidence. Agent status reports an overdue machine snapshot separately from
the scheduler's diagnostic coverage budget. These observations are advisory.
Dispatch and launch use the current binding, ready route and claim authority.

For an ordinary queued GPU Task, `why` reports `infeasible_width` in
`gather_diagnostics.machine_waits` when a fresh Machine with known capacity
would otherwise qualify but its published Worker limit is below the requested
width. The detail distinguishes the Worker limit from the Machine's structural
ceiling. This per-Machine observation makes no claim about unsampled Machines.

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

Submission results keep their version-1 envelope and existing `error.code`. A failure with portable
publication evidence adds optional `error.diagnostic`, whose fields match the persisted Submission
diagnostic. JSON mode emits that object within its one stdout value. Human mode writes one concise
`Diagnostic:` line after the existing error message; `--quiet` keeps stdout reserved for raw values
and writes the diagnostic only to stderr. Default output never includes a traceback or unrestricted
exception message, and submission diagnostics are not copied to application log streams.

The progress policy defaults to 30 seconds and accepts finite values greater than or equal
to 1. It applies to subsequent launches and retries, while an already-running Attempt keeps
the policy frozen at launch. A larger interval reduces progress-related local and shared
filesystem writes at the cost of freshness; it is not a visibility deadline or a quota on
arbitrary application I/O.

Per-Task environment overrides (`qexp run -e KEY=VALUE` / `--env`, leading `KEY=VALUE`, manifest
`defaults.env` and `tasks[i].env` where `null` unsets a default, `--no-inherit-env`, and
`--inherit-local-env`) are stored in an immutable top-level `operation["task_env"]` namespace on the
Submission Operation (not on `TaskRecord`), alongside the 15-key curated `resolve_task_env()`
capture allowlist and 64-hex `submitting_runtime_id`. Reserved keys (`CUDA_VISIBLE_DEVICES`,
`NVIDIA_VISIBLE_DEVICES`, `QEXP_*`, including `env` wrapper smuggling) are rejected while
`PYTHONPATH` is permitted; previews redact values to `env_keys` only; non-empty explicit `env` or
non-default inheritance requires `task_env_v1` in `<project>/.qexp/project/writer-capabilities.json`
(enabled on fresh Projects or via `qexp admin upgrade advance --project PATH --enable-task-env-writers`).
Runner launch resolves `task_env` synchronously after launch intent (failing closed with guardian
exit `78`), resolves `argv[0]` against the resolved child `PATH` (exiting `127` if missing), and
injects read-only `QEXP_TASK_ID`, `QEXP_GROUP_NAME` (`""` if ungrouped), and `QEXP_ATTEMPT_NUMBER`.

The launch-handoff policy defaults to 10 seconds and accepts finite values from 1 through
300 seconds. It applies to subsequent launch and retry Attempts and is frozen when the local
runner is initiated. The budget covers durable publication of the runner's launch intent; it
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
the global default for the selected MachineRuntime. `qexp notify show`, `set`, and `reset`
also default to global scope. Pass `--scope project` to use the selected Project's policy. A
Project's sparse explicit fields override global values. Destination and signing form one
credential bundle. An explicit disable or invalid Project override suppresses delivery.

`project config reset SECTION` removes the explicit override and restores inheritance or the built-in
default after validating the existing state. `notify reset` writes a revisioned tombstone.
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
- `qexp task dependencies add TASK_ID --depends-on TASK_ID...`
- `qexp task dependencies remove TASK_ID --depends-on TASK_ID...`
- `qexp task dependencies replace TASK_ID [--depends-on TASK_ID...]`

`show --watch` is a terminal-only continuous view and rejects `--format`. `logs` and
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

Fresh Projects activate both `task-dependencies-v1` and `task-dependencies-v2`. Existing Projects
continue evaluating existing same-Group dependencies during the machine-rolling upgrade. In 1.3.30,
new dependency declarations and edits wait for v2 activation and audited reverse coverage. Missing or damaged
coverage blocks cleanup and is repaired from Task truth; it does not change dependency-gate or
claim behavior. A process that does not support the activated v2 capability rejects the Project
before mutation or scheduling.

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

`qexp group list` pages through the Project working set in Group-name order.
Use `--all` to inventory all published Groups, including history. Both views
support `--page-size N` (1–1000, default 50). A live page contains `items`,
`next_cursor`, `consistency` and `stop_reason`. An exhausted index returns
`exhausted` and a null cursor. A full intermediate page returns `page_full`.
A scan that reaches its candidate budget before filling the page returns
`budget_exhausted`, including when it found zero matches. Both cursors continue
after the last examined Group and bind the selected view and filters. The human
continuation command preserves explicit machine assertions and runtime roots.

`qexp group wake NAME` restores an existing Group and restarts its inactivity
interval. It preserves dispatch state and creates no Task. Unknown names fail.
`group show NAME` resolves historical Groups directly. Both commands report
`group_not_found` for a missing Group in JSON output and exit with status 1. An invalid Group name
returns `invalid_argument` (exit 2). An unreadable or undecodable Group record
returns `operational_failure` (exit 1).

Compatibility decision (2026-10-05): the default human result changes from an
unbounded table to the first bounded page, and the default JSON result changes
from a bare array to the page object above. This is an intentional permanent
CLI contract change approved to prevent unbounded status output; JSON callers
read `items` and follow `next_cursor` until it is null. No legacy output mode or
temporary compatibility shim is retained.

`--dispatch active|paused` selects one dispatch state, while `--worker-state
active|draining|removing` selects Groups containing at least one matching
worker. `--attention` selects Groups with paused dispatch, a non-active worker,
a pending submission commit, or a recorded reason.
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
- Bridge 1.3.35 only: `qexp admin migrate agent --project PATH --machine NAME`
- `qexp admin check --project PATH`
- `qexp admin repair --project PATH [--retry-intervention]`
- `qexp admin clean --project PATH`
- `qexp admin operation REFERENCE --project PATH`
- `qexp admin upgrade status | advance [--project PATH] [--enable-ranked-queue] [--allow-offer-after] [--enable-task-env-writers] [--enable-idle-job-activation-writers]`
- `qexp admin upgrade pause | plan | apply | validate | resume --project PATH`
- Bridge 1.3.35 only: `qexp admin migrate schema --project PATH --to-schema 6`
- Bridge 1.3.35 only: `qexp admin migrate schema6 {check|start|status|attest|resume} --project PATH [--group-ready-members]`
- Bridge 1.3.35 only: `qexp admin migrate log --project PATH --machine NAME --task-id TASK --attempt-number NUMBER`

Project repair follows the durable full-audit contract in
[qexp resumable maintenance](qexp_maintenance.md). `admin repair` keeps its
whole-Project scope and 1--64 `--max-work-items` range, but the limit applies to
one ledger across the invocation. An incomplete non-strict slice exits
successfully for compatibility while reporting `complete=false` and requiring a
rerun; strict mode and genuinely blocked work exit unsuccessfully. Routine
resident recovery is active-obligation scoped and does not inherit the explicit
full audit's retained-history traversal.

`--retry-intervention` applies only to `admin repair`: after the operator
inspects a blocked full-audit intervention, it preserves that terminal
descriptor and starts a successor generation from a fresh source capture.
Ordinary reruns remain attached to the blocked generation. The flag never
reinterprets an untrusted legacy cursor or discards Task and Attempt truth.

`agent run` is a foreground debugging stream with no `--format` or finite startup record.
`agent start` reports the result of its bounded startup wait and distinguishes
machine-only daemon readiness from startup readiness with enabled Projects.
`agent restart` reports process replacement and current evidence without
waiting for Project convergence. Its follow-up points to the observation or
inspection relevant to the reported state.

After disabling the last Project, `agent start` waits for the daemon to
acknowledge the captured inventory and complete machine-only recovery.
Timeout leaves the daemon running. If the Agent changes during `agent status`
or startup, the new PID cannot inherit readiness from an earlier publication.
A successful restart still reports the replacement PID if it exits before
observation. In that case `agent_state` is `stopped`, `is_running` is false
and readiness is unknown. A live child with no matching observation also
has unknown readiness. Neither case reports another Agent's Project sample.

`agent restart` and `agent status` JSON include the configured `agent_name`
and `project_readiness`. The readiness `state` is `inventory_unknown`, `inactive`, `machine_only`, `pending`, or
`observed`. `enabled_count` is the size of the verified enabled roster or null
when the roster is unknown. `checked_count` counts sampled roster entries.
`fresh_count` counts fresh Project observations in that sample and is null
when the roster or active process is unverified. `affected_projects` lists
sampled paths and their blocker or missing evidence. `reason` describes a
machine-level limitation when present. The sample checks at most eight entries
and leaves unsampled Projects unverified. For a limited sample,
`first_unchecked_project` identifies the first omitted Project for scoped status inspection. Verified machine-only startup
requires a known empty enabled roster and current daemon readiness. An
observation describes the current runtime, agent and binding, while Task
execution has its own evidence. Existing lifecycle result fields retain their original meaning.

`qexp agent status --json` and `--format json` add three top-level fields:
`cli_version` (the invoking CLI's `qqtools.__version__`), `agent_version` (the
verified running Agent's startup-captured version string, or `null` when
stopped, unverified, legacy, or malformed), and `version_mismatch` (`bool`
equal to `cli_version != agent_version` when both strings are verified, else
`null`). Comparison is exact-string equality describing only what restarting
from the invoking CLI would change; it never infers upgrade direction or
protocol incompatibility, never triggers an automatic restart, and never leaks
into `agent stop` or `agent restart` payloads. Equal version strings do not
prove identical editable source trees or worker/training process versions.
Human `qexp agent status` (default and `--details`) leads with a concise
`qexp agent` hero line carrying the running Agent's version and status,
surfaces `Machine <name>` and GPU/Project counts in the subtitle (including
`CLI v<version>` whenever the Agent version is unavailable or stopped), and
shows a scoped `qexp agent restart` switch cue only for a verified mismatch.

The `active` and `history` commands are finite machine-local reads and support human or JSON
output. `--limit` defaults to 32 and accepts 1--32. `active` is one live top-N
view ordered by severity, first observation, and canonical identity; it has no
cursor and reports `truncated=true` when filters must be narrowed. Only immutable
resolved `history` is paginated. Its opaque cursor binds the store epoch, optional
exact Project-ID filter, captured maximum sequence, and last examined sequence;
later appends do not enter or invalidate that traversal. Invalid input exits 2.
An absent, unreadable, corrupt, unsupported, or not-yet-produced store returns a
successful empty result with `coverage=unknown` and a stable reason. An evicted
cursor returns a successful incomplete page with `reason=cursor_expired` and no
continuation.

`qexp agent diagnostics repair --dry-run` previews machine-wide recovery, including
eligible findings, retained current or uncertain findings, pending work, and any
blocker. It reports whether apply is needed. Explicit `--apply` rechecks ownership
and exact finding revisions and creates a verified backup before changing the
diagnostic store. It reports the backup path, verification result, and any deferred
work. Both modes support human and JSON output. Repair can run while training
continues and touches only scheduling diagnostics.

The 1.3.22 CLI consolidation is an approved direct cutover. Retired `machines`, `doctor`,
flat `clean`, `lease-policy`, `task keep-local`, `group retry-failed`, `group machines`, flat
agent resource configuration, and previous upgrade/migration spellings do not forward to the
new operations. No temporary compatibility implementation is retained for these spellings, so
they have no compatibility-registry lifecycle. Legacy Batch inspection and retry commands remain
owned by the submission cutover. The canonical flat Porcelain `retry` and `cancel` commands
use the guarded mutation contract described below; they are not forwards for retired legacy
spellings. The target CLI does not promise aliases for the old flat `list`, `inspect`, or
hyphenated Group command spellings.

### Upgrade progress and contention

Upgrade progress describes shared Project metadata for all participating machines.
The invoking machine's registry determines discovery scope, not a private shard of
migration work. Status reads committed metadata without enumerating source history.

The optional version-1 `progress` envelope reports a stage, scan epoch, completed
sources, inventoried entries, nullable total, remaining stages, and the time of
last committed semantic progress. Inventory counts are separate from completed
work. Only `total_kind=snapshot_exact` permits a percentage, and an empty exact
stage displays `0/0` without a percentage. An exact total describes the last
committed revision-bound snapshot; status does not detect subsequent source changes.
The next advancing slice checks the binding. Directory changes or cursor restarts
start a new epoch and discard the old numerator and denominator. During bounded
ordinal reconstruction the completed count is unavailable.

Large Submission sources may report validated byte checkpoints. Several byte
slices count as one source only after validation and required locator publication.
Source replacement restarts byte progress. Inventory and reconstruction never
refresh `progress.last_progress_at`; the existing top-level journal-update time
retains its diagnostic meaning. Missing, old, or invalid progress displays
`Progress: unavailable` while ordinary state, blockers, and next actions remain.

Advance adds an invocation result separate from durable state. It identifies
whether this invocation committed a slice, an upgrade or schema lock miss, a
probe deadline, and any own semantic delta. Lock contention is waiting, and does
not identify a holder or prove progress. Only comparable snapshots captured by
that invocation can establish that another coordinator advanced shared Project
work. Unchanged or unavailable evidence means progress is unconfirmed. A single
status read cannot prove a stall. Repair-required, paused, inaccessible,
validation-failed and admission-blocked states retain precedence and next actions.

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
- [ ] Explicit project migration verifies old PID identity, keeps training processes alive, and
      leaves one global agent process responsible for the migrated Project.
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
- [ ] Unsupported or un-activated `cursor_v1` schema fails fast and is not read or mutated by ordinary commands until `ranked-queue-v1` is activated.
- [ ] Multiple machine-local submissions can populate one Group.
- [ ] Fresh Projects initialize `"ranked-queue-v1"`, `scheduling/rank-authority.json`, and `ready_v3/` directly without legacy `.qexp/indexes/ready/` or `.qexp/operations/availability/`.
- [ ] Ungrouped submissions default to `placement = {mode: "machines", machines: [<verified_submitting_machine>]}` and grouped submissions default to `placement = {mode: "group", machines: []}`.
- [ ] `qexp run [--front] [--group G] [--workers g1,g2] [--worker g1 ...]`, `qexp clone`, and
      `qexp run -f manifest.yaml [--front]` allocate monotonic `queue_rank` blocks using Fork B+
      `placement: {mode: group | machines, machines: [...]}`, and `qexp task move|pause|resume|placement set`
      mutate unclaimed queued Tasks in place without altering Task ID or breaking Invariants 1–3.
- [ ] Unclaimed standalone Tasks pinned to non-current machine(s) require valid current-generation Project machine records and remain claimable only by those machine(s).
- [ ] First-Fit candidate selection (Invariant 1) allows narrower fitting queued Tasks to bypass un-gathered wide head-of-line Tasks (`width > free_capacity`), and Invariant 2 (`primary_demand`) withholds `borrow` capacity only for `runnable_now` or explicitly `Gather`ed Primary Tasks. Pending Gather alone leaves the [Idle Job](#machine-idle-job) delay unchanged.
- [ ] `qexp task gather` / `ungather` enforce Project-scoped single-Machine non-preemptive Gather semantics (`G-01`..`G-18`): durable `placement` and `queue_rank` preserved, `U - w >= W` and `A + w + W <= L` admission barriers, external VRAM suspension, CPU lane independence, and authority-first + fenced maintenance auto-release.
- [ ] `--group` overrides manifest `group.name`; omission of both produces an ungrouped standalone submission.
- [ ] Submission never implicitly adds its origin machine to a Group Worker Set; `qexp run --workers`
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
- [ ] Idle eligible agents pull fitting queued Tasks from `ready_v3` through a globally exclusive claim.
- [ ] Agents do not pre-claim more work than they can promptly execute.
- [ ] Worker Set expansion and drain work during active execution.
- [ ] Worker removal cannot strand queued Tasks (`post_transition_eligibility` over durable base placement).
- [ ] Pause (both Group dispatch pause and single-Task queued pause) and cancellation linearize against the final launch gate.
- [ ] Every failed claim or launch path releases provisional GPU capacity idempotently.
- [ ] Bulk submission exposes and enforces an explicit idempotency-key contract (including `1.4.6 -> 1.5.0` ranked submission digest replay compatibility).
- [ ] Cross-machine retry with the same key reuses the first operation's resolved
  submission context instead of reinterpreting `current`.
- [ ] Running work is never migrated by clearing its claim.
- [ ] Retry keeps Task count and `queue_rank` unchanged and materializes the next Attempt when a claim wins.
- [ ] Open settled Groups may accept later control experiments.
- [ ] Sealed Groups reject additions until reopened.
- [ ] Heartbeat loss alone never authorizes silent duplicate execution.
- [ ] Historical orphaned Attempts use recovery CAS; durable launch-authorized Attempts do not
      expire and resume supervision without token rotation.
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

`qexp task list --page-size N [--cursor TOKEN]` opts into Task-ID-ascending live
pagination. `N` is 1–1000; a cursor without a page size uses 50. Explicit `--limit`
cannot be combined with either pagination flag. Existing invocations retain their
output, default limit, filter semantics and zero/negative-limit behavior.

The Python entry point is `list_tasks_page(cfg, phase=None, group=None,
page_size=50, cursor=None)` with keyword-only query options. Unfiltered, phase,
Group and combined phase/Group queries have separate seekable index paths.
Continuations must supply the same filters; empty filters mean unfiltered.
Page size may change between requests.

JSON pages contain `items`, `next_cursor`, `consistency: "live"`,
`index_generation`, and `stop_reason` (`page_full`, `budget_exhausted`, or
`exhausted`). Items retain the Task summary and complete dependency fields.
There is no exact count. Follow a non-null cursor even after an empty page.
A full final page may require another request to discover the end.

Each candidate is checked against current Task truth. A valid cursor chain returns
a Task ID at most once; inserts or filter changes behind the cursor can be missed.
Pages and dependency reads are not snapshots. Restarting traversal can repeat IDs;
clients requiring restart deduplication retain previously observed IDs. Rebuilding
the index expires cursors; ordinary Task mutations preserve its generation.

Invalid arguments/cursors return exit 2. Expired cursors and unavailable indexes
return exit 1. Paginated JSON failures contain only an `error` object with `code`
and `message`; codes are `invalid_argument`, `invalid_cursor`, `cursor_expired`,
`index_not_ready`, and `index_unavailable`. The Python `ObservationError` exposes
these codes. Failures never masquerade as an empty successful page. Restart an
expired traversal without a cursor; allow the global agent to finish background
build/recovery for an unavailable index. Doctor exposes its lifecycle state and
can request a rebuild after underlying damaged truth is repaired.

If a machine event stream is shorter than its recorded publication boundary,
updated readers refuse affected pages and Dashboard reports inexact counts.
Use `qexp --project PATH admin check` to inspect the Project and
`qexp --project PATH admin repair` to rebuild from Task truth. Do not truncate streams or remove
boundary files. A rolling package upgrade and global Agent restart on each
machine enables these checks for new publications without stopping training.
Earlier publications without boundary evidence cannot be verified retroactively.

The bounded path never falls back to scanning historical Tasks. Legacy unlimited
listing and the continuous `ps --watch` view retain their existing costs. Task-scoped Attempt
listing is bounded; `admin attempts TASK N` reads one numbered record directly, while
`admin log` bounds each byte range. Complete Task/dependency records can be large;
index budgets do not promise a fixed latency independent of dependency fan-out or blocking
storage I/O.

## Dashboard observation

`observer.read_dashboard_summary(cfg, *, total_limit=50, active_limit=50,
recent_failed_limit=10, recent_terminal_limit=5, recent_failed_since=None)` returns exact counts
for all six Task phases as of the reported generation and revision. Active samples
prioritize running, queued, then blocked Tasks. Failed samples are ordered by
latest transition. Terminal samples merge failed, succeeded and cancelled in
the same order. Equal timestamps sort by ascending Task ID.

By default (`recent_failed_since=None`), failed samples remain unfiltered by age so
callers such as Group settlement notifications continue to observe multi-day failures.
When `recent_failed_since` (`str | datetime`) is supplied, failed samples are filtered
against `finished_at or phase_changed_at` (so pre-launch or unreadable-Attempt failures
with `finished_at=None` still have an authoritative UTC cutoff), `failed_reserve` only
reserves read budget for qualifying recent failures so older failures do not steal
active-Task read budget, and `completeness.stop_reason` / truncation accounting excludes
age-filtered failures from falsely reporting `budget_exhausted`.

Sample membership and phase belong to the count revision. Resource requests,
names, progress and exit details reflect the available live evidence. In `ps --json`,
`depends_on_task_ids` is null when Task truth is unreadable and an empty list when a
readable Task has no dependencies.
`reads_consumed` includes candidate hydration on both the original read and a
revision-change retry. It never exceeds `total_limit`. The `completeness`
object reports truncation for each section and a stop reason of `complete`,
`limit_reached`, `budget_exhausted` or `index_unavailable`. An unavailable
projection reports its observation state and `counts_exact=false`; an empty
active Project reports six exact zero counts.

`ps` and `ps --watch` pass a 24-hour `recent_failed_since` window (`now - 24h`): when
active Tasks exist, they show active Tasks followed by at most five failed Tasks from
the last 24 hours, reconciling the `Failed` section heading count with the dimmed
settled footer count whenever older historical failures exist (and omitting the `Failed`
section while retaining the historical failed count in the footer when zero recent
failures exist). An idle Project (`active_count == 0`) still shows its five newest
terminal Tasks across phases regardless of age, while suppressing `qexp why` and
`qexp retry` follow-up hints for failed Tasks older than 24 hours. Exact counts include
Tasks outside the display budget or recency window (`ps --json` preserves
`counts["failed"]` as the exact total historical failed count, with any recency metadata
added strictly as optional additive L1 fields). Inexact counts display the observation
state. JSON reports `observation_generation`, `observation_revision`,
`observation_state`, `counts_exact`, `completeness` and `reads_consumed` for each
Project. Cross-Project pagination charges all candidate reads, including retries.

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

The registry also includes `name`, `group`, `claimed-machine`, `dependency`, and `reason`
(legacy `home` and `queue` fields are removed in `1.5.0`).
Task identity is `name (task_id)` or the complete ID. Location comes only from
the selected identity-checked Attempt, never claim or historical inference.
Terminal placement is absent; orphaned placement is explicitly labeled.
Only requested dependencies are collected; enriched queries require a positive
limit at most 1000 or bounded pagination.

New human output measures display cells, preserves selected field order, and
uses wrapping or labeled blocks on narrow terminals. IDs, counters, units,
labels and placement are never shortened. Names are limited to 32 cells and
messages/reasons to 48, with an ellipsis. Redirected output is deterministic.
Observation failures use numbered reason legends and a Project-aware read-only
`show TASK_ID --details` action. Blocked/failed Task reasons remain visible.

Activity reports remain arbitrary stage text with optional counters and message.
Overall is explicitly declared completed work, never inferred from activity.
Counters show nearest whole percentage first, comma-grouped numbers, and
`<100%` when rounding incomplete work would reach 100. Unknown/zero totals
have no percentage. Report age is time since agent acceptance, not a heartbeat;
future times show Clock difference. No report and unavailable evidence differ.
Frozen disabled policy yields Not enabled for Overall (and gates off `qpipeline`
Push SDK writes so default runs stay zero-overhead); a report lacking overall
yields Not provided. Unknown policy never implies disabled. For active
`running` Tasks whose current Attempt has `no_report`, readers enforce
**Accepted Push > On-Demand Pull > No report yet** precedence using a bounded
(`<= 64 KiB` tail, symlink-safe `O_NOFOLLOW`) on-demand log-tail parser over
ordered `qpipeline` rank-0 non-TTY and `tqdm` outputs without ever merging
Push and Pull or pulling terminal/queued/unavailable Tasks; `show --details`
and `show -w --details` display `Progress source: sdk` or `Progress source: log`.

`qqtools.qexp.progress.Counter` is an immutable keyword-only container with
required current/unit and optional total/label. `update(..., overall=None)`
replaces the complete report, retaining existing activity arguments and bool
acceptance semantics while coalescing throttled in-window intermediate calls on
an unlocked `time.monotonic()` fast-path before metric capture, normalization,
or lock acquisition (flushing first ticks immediately and bypassing on `stage`
changes or `current == total`). Counts are exact nonnegative int64; current
cannot exceed
total. Unit is nonempty at most 32 UTF-8 bytes; optional nonempty label is at
most 64 bytes. Invalid arguments return False without channel writes.
`validate_update` accepts the same arguments and returns field-qualified errors
in signature order without I/O or runtime configuration. Metric omission is
valid input. Empty errors do not prove publication.

V3 adds separate overall and activity scopes. Human finite/show/watch viewers
read the v3 Push channel (with on-demand log-tail Pull fallback when absent).
JSON show exposes `progress_scoped` and `selected_progress_protocol_version`,
retaining the `progress`, `progress_extended`, and `selected_progress_version`
envelope keys as unavailable/null when v1/v2 snapshots are absent.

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
and successful discovery. Multiple selectors are deduplicated; invalid IDs,
empty inventory, and unavailable discovery fail closed.

Every schema 7 Project uses activation-aware writers. When introducing this
guarantee, the offline cutover advances the Project checkpoint to invalidate
cached Idle Job decisions made by older writers.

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

Machine status exposes `idle_job` independently, with states `disabled`,
`waiting`, `running`, `stopping`, `backoff`, and `blocked`. It reports configured
and resolved GPUs, process identity, start time, last exit reason, next retry,
and a separate log path. `qexp status` and `qexp doctor` also expose this
read-only projection under `capabilities.idle_job` (`disabled`, `healthy`,
`degraded`, `blocked`, `unknown`) with bounded `detail` and
`training_admission_impact: "may_block"` when unresolved ownership or cleanup
uncertainty can block GPU or CPU training admission. Readiness means supervision
is initialized when enabled;
it does not wait for the idle delay or guarantee a successful command launch.
Unexpected exits back off exponentially up to 60 seconds, normal exits also
wait before relaunch, and every retry rechecks training demand.

For `unknown_demand`, optional `idle_job.demand_detail` describes uncertainty.
Current agents do not attribute dispatch uncertainty to individual Projects.
Retained diagnostics from earlier agents can include upgrade, guard and
scheduling checks with a total count and up to three sampled Projects.
More specific supervisor outcomes supersede this diagnostic. `idle_delay`
means the configured delay is running after a quiet local observation.

Machine status also shows the last observed idle interval and its most recent
reset. The check, elapsed seconds before reset, and UTC reset time remain
available after recovery to `idle_delay` for the lifetime of that supervisor.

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

Submission still saves an eligible queued Task when its only matching Machine has a retired
Project activation consumer. Submission, Task details and progress explain the affected
Project, candidate Machines, evidence freshness, responsible administrator and next action.
A Machine with insufficient observed total GPU capacity remains visible in the candidate
details. The Task summary uses the remaining candidates to explain the next action. When
every candidate has insufficient total capacity, it directs the Task owner to review the request.
Machine details distinguish Project readiness from heartbeat and resource availability.

On the affected host the original MachineRuntime administrator previews the exact binding with
`qexp admin rebind`. Explicit rebind authorization replaces only a proven retired generation.
Running work, reservations, unresolved evidence, ownership conflicts or changed configuration
block the transition. Recovery preserves the frozen effective name, naming source, override,
Project and runtime identities. The successor starts disabled. An offline bounded precheck
leads to a separate enable confirmation tied to the operation and expected successor.
Ordinary enable reports the pending recovery and its continuation. Only the normal agent can
verify intake, even on an empty queue. Use the returned runtime-specific agent status and start
commands after enabling. Existing queued Tasks retain their identifiers and scheduling policy.

See the [operator recovery procedure](../../guides/qexp-project-recovery.md) for the preview,
rebind, resume, confirmation and agent startup commands.

## Single canonical CLI surface, local submission pointer, and Task-scoped Attempt diagnostics

Surface rules, target/option grammar, and human-output contracts
are governed by [`qexp_cli_design.md`](qexp_cli_design.md).

`qexp` exposes one canonical command tree organized into Everyday commands (`ps`, `queue`, `history`, `run`, `clone`, `show`, `why`, `logs`, `cancel`, `retry`, `wait`, `gpus`, `cpus`, `notify`, `use`, `completion`, `up`, `down`, `status`, `doctor`), Management resources (`project`, `agent`, `task`, `group`, `machine`), and single-word `admin` diagnostics/recovery commands (`check`, `repair`, `clean`, `binding`, `ready`, `operation`, `log`, `attempts`, `retire`, `rebind`, `unstick`, `upgrade`; `migrate` was retired in `1.5.0`). Bare `qexp` prints grouped help split across Everyday, Management, and Admin & Recovery commands without side effects. Common aliases are command-local: `--json` is equivalent to `--format json`, `-p` aliases `--project`, `-q` aliases `--quiet` where submission or `retry` supports quiet IDs, `-y` aliases `--yes` on confirming mutations and initialization, and `-w` aliases `--watch` on `ps`, `queue`, and `show`. Raw/continuous commands (`logs`, `show --watch`, `ps --watch`, `queue --watch`, `agent run`) reject both `--format` and `--json` before performing domain work, while redirected log output preserves application bytes verbatim including non-UTF-8 sequences.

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
workers, whereas `qexp run --workers` keeps exact-match semantics), and emits
`OutputKind.SUBMISSION` (`schema_version: 1`, `mode: "command"`) with `env`
values strictly redacted to `env_keys`.

Task-scoped Attempt inspection (`qexp admin attempts TASK_ID`, `qexp admin attempts
TASK_ID NUMBER`) performs bounded numeric paging and direct O(1) lookup of
`<shared-root>/attempts/<task-id>/<number>.json`. Bounded log-range reads
(`qexp admin log`), read-only local reservation inspection
(`qexp agent reservations`), explicit-Project `ready_v3` index inspection
(`qexp admin ready --project PATH`), binding convergence inspection
(`qexp admin binding`), and in-place unclaimed Task queue controls
(`qexp task move`, `qexp task pause`, `qexp task resume`, `qexp task placement set`)
expose stable finite JSON contracts.

The flat `logs` command, `admin log`, and the log tail in `why` read regular
files within the selected Project’s shared `logs/` directory. They reject symlink
references. Recover authorized standard historical logs with the released 1.3.35 bridge before upgrading.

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
Guarded mutations freeze full IDs,
Task revisions, and Attempt identities before confirmation, recheck them under
authority locks, report `accepted`, `skipped`, and `failed` arrays, and exit 1
when any target is skipped or failed (or 6 on observation failure). Multi-target
`wait` snapshots Tasks or Group members at start under one shared deadline and
aggregates exit codes by precedence `130 > 2 > 6 > 5 > 4 > 3 > 1 > 0`.

For guarded Retry, `accepted` means that the next generation was committed to the Task.
If ReadyIndex publication or marker removal reports a storage error after that commit,
the accepted reason is `queued_next_attempt_index_recovery`. Inspect the ready index before
assuming dispatch is possible. Quiet output still prints the ID. Group Retry counts the
committed ID in `retried_task_ids` and `retried_count`. An uncertain Task write does not
qualify for this result. Inspect current state before repeating a failed command.

A phase-filtered cancellation skips a Task that leaves the selected phase
before preview or commit. If the initial batch observation fails, the command
returns exit 6 with an `error` object and empty outcome arrays. If observation
fails during execution, the result retains earlier outcomes and identifies
the affected Task in `failed`.

When the Task index is rebuilding, `ps` reports partial counts if the directory
scan reaches its budget. Group wait requires a complete selection and returns
exit 6 if its fallback scan cannot establish membership within budget.

### Local binding drain and retired 1.4.0 offline migration

`qexp project drain PATH [--wait] [--timeout SECONDS]` services terminal cleanup on a disabled
local binding. Disable local admission before draining. A completed drain exits 0; a pending or
timed-out drain exits 2; enabled admission or unreadable evidence exits 1. Local drain reports
separate GPU and CPU reservation lanes and recovery evidence, including representative identities
and inspection completeness.

The `1.4.0` single-Project offline Task ID migration command (`qexp admin migrate`,
`QQTOOLS-COMPAT-0029`) was retired and removed in `1.5.0`. See the
[upgrade guide](qexp_upgrade_guide.md#ranked-queue-activation-after-the-observation-upgrade).
