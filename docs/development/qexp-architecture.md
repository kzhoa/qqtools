# qexp architecture

**North star.** Keep a machine able to supervise its running jobs when a shared Project stalls.
Let many machines coordinate through the shared filesystem while preserving a single answer
to who may launch an Attempt, change its state, or release its resources.

Use this guide to place a change and identify which decisions it can affect. The
[product spec](../spec/qexp/qexp_product_spec.md) defines protected workflows, the
[runtime spec](../spec/qexp/qexp_runtime_spec.md) defines state transitions and invariants,
and the [maintenance spec](../spec/qexp/qexp_maintenance.md) defines repair and cleanup.
[ADR-QEXP-0013](../adr/qexp/0013-format7-clean-break-layered-architecture.md) explains the
storage and isolation choices. The package and lock maps below describe Format-7.

## Architectural principles

1. **Separate machine and Project state.** Keep local process evidence and capacity on the
   owning machine. Release local locks before shared I/O. Carry durable identities and
   fencing tokens across the boundary so each side can recheck its own facts.
2. **Share transitions across callers.** Enforce the caller's capabilities at the operation
   boundary. A CLI, daemon and delegated worker invoking the same transition must agree
   on its preconditions and durable effect.
3. **Decide from current authority.** Events and derived views prompt work. Recheck the
   authoritative records under the required locks before committing. Make interrupted
   projection updates detectable by marking affected scopes before the write.
4. **Bound work and preserve progress.** Pass the caller's budget through nested operations.
   Use immutable pages for large plans and resumable steps for long scans. Distinguish a
   spent budget from a complete result. Each service defines what proves completion.
5. **Keep the reactor responsive.** The single-writer `AgentReactor` makes scheduling
   decisions. Isolate shared I/O in workers and separate local probes, durable local
   commits and advisory telemetry so a slow observer cannot hold up supervision.

## Decision authority

Four domains answer different questions. **M** lives in the machine-local runtime.
**W**, **E** and **G** share the Project store. These labels describe decisions and can
share a record or transaction. For example, a Task holds both queue and Attempt state.

| Domain | Decision | Evidence and limits |
| --- | --- | --- |
| **M · Machine** | Can this machine reserve or release capacity and act on a local process? | Local identity, binding, responsibility ledger and process evidence. Shared cancellation alone cannot release a reservation. |
| **W · Work** | Which Tasks are visible, eligible and ordered for selection? | Committed submissions, Task and Group state, dependencies, Gather and rank. A Ready entry only identifies a candidate. |
| **E · Execution** | Which Attempt owns the claim, may launch, or can settle? | Current claim, fencing token, launch authorization and consumption, Attempt evidence and terminal transition. A free GPU cannot authorize launch. |
| **G · Registration and recovery** | Which runtime generation may participate, and what recovery work remains? | Shared registration, retirement and cleanup obligations. Retiring a generation alone proves neither process exit nor local capacity release. |

**Who can act.** [Principal capabilities](../../src/qqtools/plugins/qexp/kernel/capabilities.py)
limit each caller. Only `LIVE_AGENT` can spawn runners, signal processes and mutate capacity.
`CLI` can submit and manage work. `CLI_DRAIN` can observe, reconcile settled cleanup and issue
cleanup receipts. `RUNNER` can consume its launch gate and write runner evidence. A `WORKER`
gets the intersection of its sandbox ceiling and the capability ceiling for its
delegator's principal kind. The
[operation contract](../../src/qqtools/plugins/qexp/isolation/contracts.py) further restricts each request.

**Example — claim and launch.** A Ready lookup suggests a Task (W). The agent reserves
local capacity (M) before sending the claim. The Project checks eligibility (W) and
commits the fenced claim (E). Launch authorization rechecks the matching eligible
registration generation (G) before moving the Attempt from `claimed` to `starting` (E).
The runner consumes the launch gate before starting the workload. If the claim reply
is lost, M retains the reservation until reconciliation resolves the outcome.
See the [claim and launch protocol](../spec/qexp/qexp_runtime_spec.md#13-claim-and-launch-protocol).

## Core abstractions

| Need | Reuse | Guarantee to preserve |
| --- | --- | --- |
| Publish one durable revision | [`VersionedCasCell`](../../src/qqtools/plugins/qexp/storage/cas_cell.py) | Distinguish `Won`, `Lost` and `Unknown`. Reconcile an uncertain publication before assuming it failed. |
| Change Project state | [`ProjectTx`](../../src/qqtools/plugins/qexp/project/tx.py) and [scope fences](../../src/qqtools/plugins/qexp/project/scope_fence.py) | Mark affected scopes, commit authority, then dispatch projection updates outside locks. For [batch submission](../spec/qexp/qexp_runtime_spec.md#103-manifest-commit-and-cooperative-finalization), the manifest commit makes the plan visible. |
| Isolate shared I/O | [`ProjectPort`](../../src/qqtools/plugins/qexp/isolation/pool.py) and `OperationContract` | Check delegation, binding and executor epoch. Preserve the distinction between delivery and the durable effect. |
| Account for local resources | [`CapacityLedger`](../../src/qqtools/plugins/qexp/machine/capacity.py) | Serialize local admission and persist responsibility across ambiguous sends and restarts. |
| Trust a derived read | [`CoverageProof`](../../src/qqtools/plugins/qexp/projections/coverage/vector.py) | Validate coverage across the read. An uncovered scope cannot prove absence. |
| Advance deferred work | [Obligation steps](../../src/qqtools/plugins/qexp/project/obligations.py) and [`WorkBudget`](../../src/qqtools/plugins/qexp/kernel/budget.py) | Check generation, phase, cursor and progress revision before advancing. Preserve resumable progress when the turn ends. |

## Failure model

- **Storage may stall or lose visibility across clients.** Coordination relies on cross-host
  locking, visibility after lock handoff, atomic publication and durable sync. Stop the affected operation if its lock or fencing check fails. [Mount diagnostics are optional](../adr/qexp/0014-direct-registration-and-project-paths.md).
  A [work budget](../adr/qexp/0012-shared-work-admission-and-local-progress.md) limits the
  next operation but cannot interrupt a blocked filesystem call.
- **A process can die between commit and acknowledgement.** Identify the durable record
  that a successor can inspect before retrying. Check the
  [crash-window matrix](../spec/qexp/qexp_runtime_spec.md#21-crash-window-matrix) for recovery paths.
- **Time alone cannot prove death.** A peer can reclaim an expired pre-launch lease only
  with the [required clock evidence](../spec/qexp/qexp_runtime_spec.md#15-lease-and-fencing-protocol).
  Once launch is authorized, the Attempt is [bound to its holder](../adr/qexp/0001-shared-filesystem-coordination.md)
  and never expires.

## Layered DAG (L0–L4) and package layout

The conceptual architecture separates **9 core subsystems** plus thin `entry/` entrypoints across five strictly acyclic layers (L0–L4). On disk, `src/qqtools/plugins/qexp/` realizes that boundary as **10 subpackages** (matching `SUBSYSTEM_LAYERS` and `LANDED_SUBSYSTEMS` in [manifests.py](../../tests/unit/qexp/gates/manifests.py)), paired with the 3-file pure-stdlib progress SDK under [src/qqtools/qexp/](../../src/qqtools/qexp/) (`__init__.py`, `_wire_v3.py`, `progress.py`).

| Layer | Conceptual subsystem | Package | Primary boundary |
| --- | --- | --- | --- |
| L0 | Pure domain kernel | `kernel/` | Pure stdlib IDs, models, policies, clock, `WorkBudget`, algebra, errors |
| L0 | Durable filesystem substrate | `storage/` | `O_NOFOLLOW` dir-fd store, `cas_cell`, locks, journal, `mount_qual` (`0` imports from `kernel/`) |
| L1 | Shared Project authority | `project/` | Format-7 truth, `ScopeFence`, `ProjectStore` (write facade), `ProjectTruthReader` (read-only), claim/lifecycle |
| L1 | Machine runtime | `machine/` | Identity, registry, capacity, responsibilities, `gpu_policy`, `idle_config`, `AgentConfig` |
| L1 | Isolated Project I/O | `isolation/` | `QXP2` `AF_UNIX SOCK_STREAM` 4-slot pool, worker, oneshot, contracts |
| L2 | Execution & supervision | `execution/` | `launch_gate`, launcher, runner, guardian, supervisor, reconciliation (never imports `project/` or `isolation/`) |
| L2 | Derived projections | `projections/` | Coverage CoW pages, `ready/`, `dependencies/`, `observation/`, `runner/` & audit |
| L3 | Machine daemon & reactor | `agent/` | Daemon, reactor, dispatch, local lanes, `idle_controller`, `working_set` (accesses Project truth only via `isolation/`) |
| L4 | CLI, queries & advisory apps | `app/` | CLI, commands, read-only queries, progress projector/reader, notifications |
| L4 | Thin entrypoints (outside core 9) | `entry/` | `agent.py`, `cli.py`, `runner.py`, `worker.py` (isolated fast-path & worker launch) |

```mermaid
flowchart TD
    L4["L4: app/ & entry/ (CLI, commands, queries, progress, notifications, thin entrypoints)"]
    L3["L3: agent/ (daemon, reactor, dispatch, local_lanes, idle_controller, working_set)"]
    L2_EX["L2: execution/ (launch_gate, launcher, runner, guardian, supervisor, reconciliation)"]
    L2_PR["L2: projections/ (coverage CoW, ready, dependencies, observation, runner/audit)"]
    L1_P["L1: project/ (Format-7 truth, ScopeFence, tx, group_control 6-mod, obligations)"]
    L1_M["L1: machine/ (identity, registry, capacity, responsibilities, gpu_policy, idle_config)"]
    L1_I["L1: isolation/ (QXP2 AF_UNIX SOCK_STREAM 4-slot pool, worker, oneshot, contracts)"]
    L0_S["L0: storage/ (O_NOFOLLOW dir-fd store, cas_cell, locks, journal, mount_qual)"]
    L0_K["L0: kernel/ (pure typed IDs, models, policies, clock, budget, algebra, errors)"]

    L4 --> L3 & L2_EX & L2_PR & L1_P & L1_M & L1_I & L0_S & L0_K
    L3 --> L2_EX & L1_M & L1_I & L0_S & L0_K
    L2_EX --> L1_M & L0_S & L0_K
    L2_PR --> L1_P & L0_S & L0_K
    L1_P --> L0_S & L0_K
    L1_M --> L0_S & L0_K
    L1_I --> L0_S & L0_K
```

- **Strict layer boundaries** (enforced by [test_layer_dag.py](../../tests/unit/qexp/gates/test_layer_dag.py) and [test_l4_boundaries.py](../../tests/unit/qexp/gates/test_l4_boundaries.py)): `kernel/` is pure stdlib; `storage/` never imports `kernel/`; `execution/` never imports `project/` or `isolation/` (hexagonal DTOs in [execution/ports.py](../../src/qqtools/plugins/qexp/execution/ports.py)); `agent/` accesses shared Project truth and projections exclusively through `isolation/` workers (never imports `project/` or `projections/`); `entry/worker.py` never imports `machine/` or `app/` CLI/command/query layers (narrowly allowlisting only the two advisory publishers `app.notifications.delivery` and `app.progress.projector`); `entry/cli.py` remains an isolated fast-path launcher.
- **Test-only port boundary:** `InProcessProjectPort` lives under [tests/helpers/qexp/in_process_port.py](../../tests/helpers/qexp/in_process_port.py) (not production `isolation/`), sharing `dispatch_handler_fenced()` with [isolation/worker.py](../../src/qqtools/plugins/qexp/isolation/worker.py).

## Subsystem and decision ownership map

| Concern / Decision | Format-7 Owner(s) | Authority / Proof Required |
| --- | --- | --- |
| Flat Format-7 schema & optional mount diagnostics | [project/format.py](../../src/qqtools/plugins/qexp/project/format.py), [project/config.py](../../src/qqtools/plugins/qexp/project/config.py), [storage/mount_qual.py](../../src/qqtools/plugins/qexp/storage/mount_qual.py) | Flat `schema/version.json` (`format: 7`), optional [Class A diagnostics](../adr/qexp/0014-direct-registration-and-project-paths.md) for shared roots |
| Authoritative Task, Claim, Submission, Dependencies, Gather | [project/store.py](../../src/qqtools/plugins/qexp/project/store.py) (`ProjectStore` write facade & `ProjectTruthReader` read-only facade), [project/_common.py](../../src/qqtools/plugins/qexp/project/_common.py), [project/task_cell.py](../../src/qqtools/plugins/qexp/project/task_cell.py), [project/execution_claim.py](../../src/qqtools/plugins/qexp/project/execution_claim.py), [project/execution_lifecycle.py](../../src/qqtools/plugins/qexp/project/execution_lifecycle.py), [project/submission.py](../../src/qqtools/plugins/qexp/project/submission.py), [project/gather.py](../../src/qqtools/plugins/qexp/project/gather.py) | `ScopeFence` pre-write pending mark before `VersionedCasCell` CAS; post-lock `ProjectionSink` dispatch; `ProjectTruthReader` is `read_only_guard()` safe with zero writes and zero lock-file creation (`read_progress_policy()` may acquire existing shared locks read-only with `create=False`); `authorize_launch` checks `MACHINE(67)` live eligible registration/runtime/generation; `commit_terminal` and `close_unconsumed_launch` enforce direct `LIVE_AGENT` and delegated `WORKER(delegator=LIVE_AGENT)` holder tuple match on `machine_name`, `runtime_id`, and `registration_generation` |
| Group lifecycle, cancel barrier & worker removal | [project/group_control.py](../../src/qqtools/plugins/qexp/project/group_control.py) (facade), [project/_group_control_types.py](../../src/qqtools/plugins/qexp/project/_group_control_types.py) (pure DTO/cursor), [project/_group_control_tx.py](../../src/qqtools/plugins/qexp/project/_group_control_tx.py), [project/_group_control_scan.py](../../src/qqtools/plugins/qexp/project/_group_control_scan.py), [project/_group_control_cancel.py](../../src/qqtools/plugins/qexp/project/_group_control_cancel.py), [project/_group_control_worker_removal.py](../../src/qqtools/plugins/qexp/project/_group_control_worker_removal.py) | Disjoint `_tx`/`_scan` and `_cancel`/`_worker_removal` siblings ([test_group_control_boundaries.py](../../tests/unit/qexp/project/test_group_control_boundaries.py)); cancel and worker-removal guards recheck Group state under `SCHEMA(10, SH) → GROUP(40, EX)` |
| Ready selection & continuation | [projections/ready/index.py](../../src/qqtools/plugins/qexp/projections/ready/index.py), [projections/ready/selector.py](../../src/qqtools/plugins/qexp/projections/ready/selector.py), [projections/ready/inspect.py](../../src/qqtools/plugins/qexp/projections/ready/inspect.py) | Two-phase `CoverageProof` + claim-time authority recheck; budget exhaustion != empty queue |
| Bounded Format-7 Observation (zero SQLite) | [projections/observation/layout.py](../../src/qqtools/plugins/qexp/projections/observation/layout.py), [projections/observation/index.py](../../src/qqtools/plugins/qexp/projections/observation/index.py), [projections/observation/query_store.py](../../src/qqtools/plugins/qexp/projections/observation/query_store.py), [projections/coverage/cow_pages.py](../../src/qqtools/plugins/qexp/projections/coverage/cow_pages.py) | 6 key-prefixed CoW views (`0` primary, `1` `by_group`, `2` `by_history`, `3` `by_active`, `4` `by_name`, `5` `deletion_floors`) inside 16 `obs:00..0f` shards; `ObservationCursor` + `WorkBudget`; zero SQLite `LocalObservationCache`; read-only safe (`chmod 0555`) |
| Obligations, maintenance, backoff & full audit | [project/obligations.py](../../src/qqtools/plugins/qexp/project/obligations.py), [projections/runner/engine.py](../../src/qqtools/plugins/qexp/projections/runner/engine.py), [projections/runner/audit.py](../../src/qqtools/plugins/qexp/projections/runner/audit.py), [projections/runner/local_eligibility.py](../../src/qqtools/plugins/qexp/projections/runner/local_eligibility.py), [kernel/clock.py](../../src/qqtools/plugins/qexp/kernel/clock.py) | 4-phase obligation stepping, `OutboxTailProof`, 11-phase `FullAuditCoordinator`, host-local eligibility; deterministic SHA-256 jittered retry backoff (`[0.8 * base, base]` for `base` in `1s`–`60s`, keyed on `(obligation_id, progress_rev)`) alongside `compute_backoff_delay()` |
| Machine capacity, config, 10-state responsibility & Idle Job | [machine/capacity.py](../../src/qqtools/plugins/qexp/machine/capacity.py), [machine/config.py](../../src/qqtools/plugins/qexp/machine/config.py), [machine/responsibilities.py](../../src/qqtools/plugins/qexp/machine/responsibilities.py), [machine/registry.py](../../src/qqtools/plugins/qexp/machine/registry.py), [machine/idle_config.py](../../src/qqtools/plugins/qexp/machine/idle_config.py) | `LocalAdmissionLockRank.LOCAL_ADMISSION` (40); `AgentConfig.log_max_bytes` (`64 KiB`–`1 GiB`, default `10 MiB`, Rank `20 CONFIG`); single-file `responsibilities/<acq>.json` & `preemptible-lease.json` |
| Isolated Project I/O (`QXP2`) | [isolation/contracts.py](../../src/qqtools/plugins/qexp/isolation/contracts.py), [isolation/pool.py](../../src/qqtools/plugins/qexp/isolation/pool.py), [isolation/worker.py](../../src/qqtools/plugins/qexp/isolation/worker.py), [isolation/oneshot.py](../../src/qqtools/plugins/qexp/isolation/oneshot.py), [isolation/sandbox.py](../../src/qqtools/plugins/qexp/isolation/sandbox.py), [entry/worker.py](../../src/qqtools/plugins/qexp/entry/worker.py) | `AF_UNIX SOCK_STREAM` `QXP2` 4-slot pool, executor epoch + binding authority fence, explicit `OperationContract` |
| Launch, supervision, env & progress SDK | [execution/launch_gate.py](../../src/qqtools/plugins/qexp/execution/launch_gate.py), [execution/env.py](../../src/qqtools/plugins/qexp/execution/env.py), [execution/supervisor.py](../../src/qqtools/plugins/qexp/execution/supervisor.py), [entry/runner.py](../../src/qqtools/plugins/qexp/entry/runner.py), [src/qqtools/qexp/progress.py](../../src/qqtools/qexp/progress.py), [src/qqtools/qexp/_wire_v3.py](../../src/qqtools/qexp/_wire_v3.py), [app/progress/projector.py](../../src/qqtools/plugins/qexp/app/progress/projector.py) | Fenced `claimed -> starting`, 15-key submit capture + `QEXP_TASK_ID`/`QEXP_GROUP_NAME`/`QEXP_ATTEMPT_NUMBER`, `QEXP_PROGRESS_PATH` (fixed 8 KiB wire-v3 payload / 16 KiB snapshot, `observed_at`, `registration_generation` + `fencing_token` fencing under `SHARED:75`, fail-closed policy read) |
| Daemon, reactor, local-only status & CLI surface | [agent/daemon.py](../../src/qqtools/plugins/qexp/agent/daemon.py), [agent/reactor.py](../../src/qqtools/plugins/qexp/agent/reactor.py), [agent/working_set.py](../../src/qqtools/plugins/qexp/agent/working_set.py), [app/queries/agent_health.py](../../src/qqtools/plugins/qexp/app/queries/agent_health.py), [app/cli/spec.py](../../src/qqtools/plugins/qexp/app/cli/spec.py), [app/commands/context.py](../../src/qqtools/plugins/qexp/app/commands/context.py) | Resident/dormant working set; local-only `status` assessment (`capabilities.idle_job` isolated as read-only context); Core CLI families & ancestor discovery (`-p` > `QEXP_SHARED_ROOT` > `manifest_ancestor` > `cwd_ancestor` > saved context > sole enabled) |

## Layer and isolation boundaries

- **`ProjectStore` vs `ProjectTruthReader`:** [project/store.py](../../src/qqtools/plugins/qexp/project/store.py) keeps write authority behind `ProjectStore` (delegating execution claims to `project/execution_claim.py` and terminal/reclaim transitions to `project/execution_lifecycle.py`) and read-only queries behind `ProjectTruthReader` (zero writes, zero lock-file creation, `storage.read_only_guard()` safe).
- **Queue projection vs claim authority:** `projections/ready/` selects bounded candidates with `CoverageProof` and `WorkBudget`; `project/execution_claim.py` re-verifies Task, Group, registration, and Gather authority under lock before committing a claim.
- **Isolation pool vs agent reactor:** `isolation/` owns `QXP2` framed transport, epoch/binding fencing, and worker reclamation (`pool.py`, `oneshot.py`, `arbiter.py`, `send_gate.py`). `agent/reactor.py` and `agent/dispatch.py` interpret `PortEvent` results and never touch shared filesystem paths directly (`forbid_root_io_guard`).
- **Budget admission vs service-local progress:** `kernel/budget.py` (`WorkBudget`) provides shared bounded op/byte/time accounting across ranked selection, Format-7 Observation queries, Group-control scans, and obligation maintenance, while each service retains its own ordering and completion proof (see [ADR-QEXP-0012](../adr/qexp/0012-shared-work-admission-and-local-progress.md)).

## Lock-rank summary (15 shared + 10 local)

Enforced by [test_lock_ranks.py](../../tests/unit/qexp/gates/test_lock_ranks.py) against [manifests.py](../../tests/unit/qexp/gates/manifests.py). Shared and local domains are strictly disjoint; acquire strictly ascending within one domain and never hold a local lock across unbounded shared I/O.

- **Shared Project ranks (15):** `10 SCHEMA` → `20 IDEMPOTENCY` → `30 DEPENDENCY_GRAPH` → `40 GROUP` → `50 TASK` → `60 GATHER` → `65 RANK_AUTHORITY` → `66 REGISTRATIONS` → `67 MACHINE` → `69 PROJECT_CONFIG` → `70 OBLIGATIONS` → `75 PROGRESS_PROJECTION` → `80 SCOPE_ROOT` → `81 SCOPE_SHARD` → `90 PROJECTION_LEAF`.
- **Machine-local ranks (10):** `10 SCHEDULER_AUTHORITY` → `15 AGENT_LIFECYCLE` → `20 CONFIG` → `25 INVENTORY` (`projects-inventory.lock`, `machine/registry.py`) → `30 REGISTRY` → `40 LOCAL_ADMISSION` → `50 LAUNCH_GATE` → `60 ATTEMPT_CONTROL` → `70 NOTIFICATION_POLICY` → `80 MAINTENANCE_LOCAL_ELIGIBILITY`. *(Local Rank `90 LOCAL_CACHE` was removed alongside SQLite `LocalObservationCache`.)*

## Evolution guidelines

Start with the decision that changes. Identify its owner, the caller's authority, the
commit point and what a retry can observe. Extend the existing transition before adding a
second writer. For new indexes, specify how readers detect stale data and how repair
rebuilds it. For new scans, specify the work bound, continuation and completion proof.

Keep this guide current when ownership or dependency boundaries move. Record behavior
in the relevant spec, design rationale in an [ADR](../adr/qexp/), and enforceable
boundaries in the [architecture gates](#architecture-and-contract-verification-gates).

## Extension checklists

| Extension | Primary Files & Contracts | Required Invariants & Gate Updates |
| --- | --- | --- |
| New `isolation` `OperationKind` | [isolation/contracts.py](../../src/qqtools/plugins/qexp/isolation/contracts.py), [isolation/codec.py](../../src/qqtools/plugins/qexp/isolation/codec.py), [entry/worker.py](../../src/qqtools/plugins/qexp/entry/worker.py) | Declare `OperationContract` (`EffectModel`, `BindingPolicy`, payload caps, `required_capabilities`) and per-operation allowed delegator rules in `_validate_operation_rules()`; validate request/response strictly under the 64 KiB default payload limits (128 KiB response cap on observation operations) and 256 KiB global frame limit; return explicit `HandlerResult`; update [test_codec_and_contracts.py](../../tests/unit/qexp/isolation/test_codec_and_contracts.py). |
| New or modified derived projection | [projections/coverage/publisher.py](../../src/qqtools/plugins/qexp/projections/coverage/publisher.py), [projections/coverage/cow_pages.py](../../src/qqtools/plugins/qexp/projections/coverage/cow_pages.py), [projections/runner/audit.py](../../src/qqtools/plugins/qexp/projections/runner/audit.py) | Mark `ScopeFence` pending pre-write before truth CAS; verify two-phase `CoverageProof`; preserve read-only (`chmod 0555`) query paths; update semantic `check_health_readonly` and the projection-specific rebuild API (Ready: `rebuild_owner` / `rebuild_owner_step`; Dependency & Observation: `rebuild_shard` / `rebuild_shard_step`); see [runtime §4.1](../spec/qexp/qexp_runtime_spec.md#41-coverage-of-derived-data). |
| New module or lock rank | [tests/unit/qexp/gates/manifests.py](../../tests/unit/qexp/gates/manifests.py) | Register every new Python file in `LANDED_FILES` and any new rank in `EXPECTED_*_LOCK_RANKS` / `LANDED_LOCK_RANK_OWNERS` without widening L4 allowlists or violating layer DAG. |
| Persisted format or CLI change | [compatibility-governance.md](compatibility-governance.md), [qexp_cli_design.md](../spec/qexp/qexp_cli_design.md#64-visual-language-and-core-command-surface) | Declare operational compatibility level (**L0–L3**, default ceiling **L1**); register temporary shims in [compatibility-registry.toml](../spec/compatibility-registry.toml); update affected specs, Core CLI tests, and [qexp_configuration_spec.md](../spec/qexp/qexp_configuration_spec.md). |

## Architecture and contract verification gates

The [layer DAG](../../tests/unit/qexp/gates/test_layer_dag.py),
[entrypoint boundaries](../../tests/unit/qexp/gates/test_l4_boundaries.py) and
[lock ranks](../../tests/unit/qexp/gates/test_lock_ranks.py) check structure. The
[capability tests](../../tests/unit/qexp/kernel/test_algebra_and_capabilities.py) check
delegation. Use the [contract matrix](../../tests/CONTRACT_MATRIX.md) to locate
behavioral tests for concurrency, crash recovery and isolation.

```bash
./scripts/dev test tests/unit/qexp/gates/ tests/unit/qexp/project/test_group_control_boundaries.py tests/unit/qexp/kernel/test_algebra_and_capabilities.py
./scripts/dev test tests/unit/qexp/
python3 scripts/qexp_integration_gate.py
```

For full preflight profiles and test governance, see [test-governance.md](test-governance.md) and [qexp_acceptance.md](../spec/qexp/qexp_acceptance.md#current-gate-scope).
