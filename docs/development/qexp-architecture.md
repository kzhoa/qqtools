# qexp architecture

Format-7 layered architecture, decision-ownership map, lock-rank summary, and extension checklists for `qexp`. Authoritative contracts: [product spec](../spec/qexp/qexp_product_spec.md) (protected workflows), [runtime spec](../spec/qexp/qexp_runtime_spec.md) (§4 invariants, storage/isolation/agent lifecycle), [maintenance spec](../spec/qexp/qexp_maintenance.md), and [ADR-QEXP-0013](../adr/qexp/0013-format7-clean-break-layered-architecture.md).

**Core rule — coordinate from current facts:** events, activity hints, and derived CoW projections only prompt work; every commit boundary re-verifies current authority under its own lock order and fencing token. A ready entry, free GPU, or live process observation never substitutes for committed Attempt launch authorization.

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
    L0_S -. "0 imports" .- L0_K
```

- **Strict layer boundaries** (enforced by [test_layer_dag.py](../../tests/unit/qexp/gates/test_layer_dag.py) and [test_l4_boundaries.py](../../tests/unit/qexp/gates/test_l4_boundaries.py)): `kernel/` is pure stdlib; `storage/` never imports `kernel/`; `execution/` never imports `project/` or `isolation/` (hexagonal DTOs in [execution/ports.py](../../src/qqtools/plugins/qexp/execution/ports.py)); `agent/` accesses shared Project truth and projections exclusively through `isolation/` workers (never imports `project/` or `projections/`); `entry/worker.py` never imports `machine/` or `app/` CLI/command/query layers (narrowly allowlisting only the two advisory publishers `app.notifications.delivery` and `app.progress.projector`); `entry/cli.py` remains an isolated fast-path launcher.
- **Test-only port boundary:** `InProcessProjectPort` lives under [tests/helpers/qexp/in_process_port.py](../../tests/helpers/qexp/in_process_port.py) (not production `isolation/`), sharing `dispatch_handler_fenced()` with [isolation/worker.py](../../src/qqtools/plugins/qexp/isolation/worker.py).

## Subsystem and decision ownership map

| Concern / Decision | Format-7 Owner(s) | Authority / Proof Required |
| --- | --- | --- |
| Flat Format-7 schema & Class A mount qualification | [project/format.py](../../src/qqtools/plugins/qexp/project/format.py), [project/config.py](../../src/qqtools/plugins/qexp/project/config.py), [storage/mount_qual.py](../../src/qqtools/plugins/qexp/storage/mount_qual.py) | Flat `schema/version.json` (`format: 7`), 2-endpoint Class A checks for multi-writer roots ([ADR-QEXP-0013](../adr/qexp/0013-format7-clean-break-layered-architecture.md) supersedes ADR-QEXP-0002, 0003, 0009, 0010; L3 archive-and-reinitialize cutover) |
| Authoritative Task, Claim, Submission, Dependencies, Gather | [project/store.py](../../src/qqtools/plugins/qexp/project/store.py) (`ProjectStore` write facade & `ProjectTruthReader` read-only facade), [project/_common.py](../../src/qqtools/plugins/qexp/project/_common.py), [project/task_cell.py](../../src/qqtools/plugins/qexp/project/task_cell.py), [project/execution_claim.py](../../src/qqtools/plugins/qexp/project/execution_claim.py), [project/execution_lifecycle.py](../../src/qqtools/plugins/qexp/project/execution_lifecycle.py), [project/submission.py](../../src/qqtools/plugins/qexp/project/submission.py), [project/gather.py](../../src/qqtools/plugins/qexp/project/gather.py) | `ScopeFence` pre-write pending mark before `VersionedCasCell` CAS; post-lock `ProjectionSink` dispatch; `ProjectTruthReader` is `read_only_guard()` safe with zero writes and zero lock-file creation (`read_progress_policy()` may acquire existing shared locks read-only with `create=False`); `authorize_launch` checks `MACHINE(67)` live eligible registration/runtime/generation; `commit_terminal` and `close_unconsumed_launch` enforce direct `LIVE_AGENT` and delegated `WORKER(delegator=LIVE_AGENT)` holder tuple match on `machine_name`, `runtime_id`, and `registration_generation` |
| Group lifecycle, cancel barrier & worker removal (6-module Tier 3D DAG) | [project/group_control.py](../../src/qqtools/plugins/qexp/project/group_control.py) (facade), [project/_group_control_types.py](../../src/qqtools/plugins/qexp/project/_group_control_types.py) (pure DTO/cursor), [project/_group_control_tx.py](../../src/qqtools/plugins/qexp/project/_group_control_tx.py), [project/_group_control_scan.py](../../src/qqtools/plugins/qexp/project/_group_control_scan.py), [project/_group_control_cancel.py](../../src/qqtools/plugins/qexp/project/_group_control_cancel.py), [project/_group_control_worker_removal.py](../../src/qqtools/plugins/qexp/project/_group_control_worker_removal.py) | Disjoint `_tx`/`_scan` and `_cancel`/`_worker_removal` siblings ([test_group_control_boundaries.py](../../tests/unit/qexp/project/test_group_control_boundaries.py)); AB-01 guard under `10(SH)->40(EX)` |
| Ready selection & continuation | [projections/ready/index.py](../../src/qqtools/plugins/qexp/projections/ready/index.py), [projections/ready/selector.py](../../src/qqtools/plugins/qexp/projections/ready/selector.py), [projections/ready/inspect.py](../../src/qqtools/plugins/qexp/projections/ready/inspect.py) | Two-phase `CoverageProof` + claim-time authority recheck; budget exhaustion != empty queue |
| Bounded Format-7 Observation (zero SQLite) | [projections/observation/layout.py](../../src/qqtools/plugins/qexp/projections/observation/layout.py), [projections/observation/index.py](../../src/qqtools/plugins/qexp/projections/observation/index.py), [projections/observation/query_store.py](../../src/qqtools/plugins/qexp/projections/observation/query_store.py), [projections/coverage/cow_pages.py](../../src/qqtools/plugins/qexp/projections/coverage/cow_pages.py) | 6 key-prefixed CoW views (`0` primary, `1` `by_group`, `2` `by_history`, `3` `by_active`, `4` `by_name`, `5` `deletion_floors`) inside 16 `obs:00..0f` shards; `ObservationCursor` + `WorkBudget`; zero SQLite `LocalObservationCache`; read-only safe (`chmod 0555`) |
| Obligations, maintenance, backoff & full audit | [project/obligations.py](../../src/qqtools/plugins/qexp/project/obligations.py), [projections/runner/engine.py](../../src/qqtools/plugins/qexp/projections/runner/engine.py), [projections/runner/audit.py](../../src/qqtools/plugins/qexp/projections/runner/audit.py), [projections/runner/local_eligibility.py](../../src/qqtools/plugins/qexp/projections/runner/local_eligibility.py), [kernel/clock.py](../../src/qqtools/plugins/qexp/kernel/clock.py) | 4-phase obligation stepping, `OutboxTailProof`, 11-phase `FullAuditCoordinator`, host-local eligibility; deterministic SHA-256 jittered retry backoff (`[0.8 * base, base]` for `base` in `1s`–`60s`, keyed on `(obligation_id, progress_rev)`) alongside `compute_backoff_delay()` |
| Machine capacity, config, 10-state responsibility & Idle Job | [machine/capacity.py](../../src/qqtools/plugins/qexp/machine/capacity.py), [machine/config.py](../../src/qqtools/plugins/qexp/machine/config.py), [machine/responsibilities.py](../../src/qqtools/plugins/qexp/machine/responsibilities.py), [machine/registry.py](../../src/qqtools/plugins/qexp/machine/registry.py), [machine/idle_config.py](../../src/qqtools/plugins/qexp/machine/idle_config.py) | `LocalAdmissionLockRank.LOCAL_ADMISSION` (40); `AgentConfig.log_max_bytes` (`64 KiB`–`1 GiB`, default `10 MiB`, Rank `20 CONFIG`); single-file `responsibilities/<acq>.json` & Option C `preemptible-lease.json` |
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

## Extension checklists

Before adding durable state or an operation, trace what a second process must do if the first crashes immediately after the business effect commits—that defines the durable cell, fence, and reconciliation path.

| Extension | Primary Files & Contracts | Required Invariants & Gate Updates |
| --- | --- | --- |
| New `isolation` `OperationKind` | [isolation/contracts.py](../../src/qqtools/plugins/qexp/isolation/contracts.py), [isolation/codec.py](../../src/qqtools/plugins/qexp/isolation/codec.py), [entry/worker.py](../../src/qqtools/plugins/qexp/entry/worker.py) | Declare `OperationContract` (`EffectModel`, `BindingPolicy`, payload caps, `required_capabilities`) and per-operation allowed delegator rules in `_validate_operation_rules()`; validate request/response strictly under the 64 KiB default payload limits (128 KiB response cap on observation operations) and 256 KiB global frame limit; return explicit `HandlerResult`; update [test_codec_and_contracts.py](../../tests/unit/qexp/isolation/test_codec_and_contracts.py). |
| New or modified derived projection | [projections/coverage/publisher.py](../../src/qqtools/plugins/qexp/projections/coverage/publisher.py), [projections/coverage/cow_pages.py](../../src/qqtools/plugins/qexp/projections/coverage/cow_pages.py), [projections/runner/audit.py](../../src/qqtools/plugins/qexp/projections/runner/audit.py) | Mark `ScopeFence` pending pre-write before truth CAS; verify two-phase `CoverageProof`; preserve read-only (`chmod 0555`) query paths; update semantic `check_health_readonly` and the projection-specific rebuild API (Ready: `rebuild_owner` / `rebuild_owner_step`; Dependency & Observation: `rebuild_shard` / `rebuild_shard_step`); see [runtime §4.1](../spec/qexp/qexp_runtime_spec.md#41-coverage-of-derived-data). |
| New module or lock rank | [tests/unit/qexp/gates/manifests.py](../../tests/unit/qexp/gates/manifests.py) | Register every new Python file in `LANDED_FILES` and any new rank in `EXPECTED_*_LOCK_RANKS` / `LANDED_LOCK_RANK_OWNERS` without widening L4 allowlists or violating layer DAG. |
| Persisted format or CLI change | [compatibility-governance.md](compatibility-governance.md), [qexp_cli_design.md](../spec/qexp/qexp_cli_design.md#64-visual-language-and-core-command-surface) | Declare operational compatibility level (**L0–L3**, default ceiling **L1**); register temporary shims in [compatibility-registry.toml](../spec/compatibility-registry.toml); update affected specs, Core CLI tests, and [qexp_configuration_spec.md](../spec/qexp/qexp_configuration_spec.md). |

## Architecture and contract verification gates

```bash
./scripts/dev test tests/unit/qexp/gates/ tests/unit/qexp/project/test_group_control_boundaries.py
./scripts/dev test tests/unit/qexp/
python3 scripts/qexp_integration_gate.py
```

For full preflight profiles and test governance, see [test-governance.md](test-governance.md) and [qexp_acceptance.md](../spec/qexp/qexp_acceptance.md#current-gate-scope).
