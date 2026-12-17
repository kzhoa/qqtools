# qexp architecture

Decision-ownership map and extension checklists for `qexp`. Authoritative contracts: [product spec](../spec/qexp/qexp_product_spec.md) (protected workflows) and [runtime spec](../spec/qexp/qexp_runtime_spec.md) (§4 invariants, §9.7 Project I/O, §17 Agent lifecycle).

**Core rule — coordinate from current facts:** events and derived indexes only prompt work; every commit boundary re-verifies current authority under its own fence. A queue entry, free GPU, or live process observation never substitutes for committed Attempt launch authorization.

## Task lifecycle flow

```text
CLI submission ──► shared Project ──► ready projection ──► ranked provider
                   │ Task + Submission                     │ candidate
                   │                                       ▼
                   │                 Machine Agent ──► fenced claim
                   │                 local capacity        │
                   │                                       ▼
                   │                            launch authorization
                   │                                       │
                   │                                       ▼
                   ◄── terminal publication ◄── local evidence ◄── runner
                   │
                   └──► observation events ──► local query cache ──► CLI
```

One Machine Agent supervises multiple registered Projects on one host; each Project may be shared across Machines. Isolated Project I/O workers carry binding and request identity across that boundary so stalled shared storage cannot block the Agent loop.

1. **Visibility:** Staged Task files become visible only on owning Submission Operation commit. Rebuilt indexes must check the same commit condition.
2. **Selection:** [ranked provider](../../src/qqtools/plugins/qexp/queue_providers/ranked_v1/provider.py) scans a bounded region and returns candidate + validation evidence. [claim](../../src/qqtools/plugins/qexp/runtime/claims.py) rechecks current authority before committing; budget exhaustion != empty queue ([claim validation tests](../../tests/unit/qexp/test_kernel_claim_validation.py)).
3. **Execution:** Claim binds Attempt + fencing token; separate fenced `claimed → starting` commits launch authorization. Post-launch lease expiry alone never authorizes a replacement runner.
4. **Recovery & Agent ownership:** Reconcile local reservations, process identity (PID + start ticks), and exit evidence against the original Attempt; retain local evidence until terminal cleanup conditions hold. Agent replacement separates signaling a process from runtime takeover: unreadable status / missing PID file is ambiguous evidence, not absence; replacement holds scheduler exclusion across final checks and publication ([Agent ownership tests](../../tests/integration/qexp/test_agent_ownership.py)).
5. **Observation:** Writers durably invalidate the observation generation *before* mutating visible truth (watermark unchanged != no missed write). [query path](../../src/qqtools/plugins/qexp/runtime/observation/api.py) serves indexed queries only from clean projections—failing closed with `index_not_ready` (absent/building) or `index_unavailable` (dirty/corrupt/degraded); repair stays outside reads. Live pagination resumes after the last inspected key even on all-filtered pages ([publication tests](../../tests/integration/qexp/test_observation_publication.py)).

## Decision ownership map

| Decision | Code entry | Proof still required |
| --- | --- | --- |
| Next candidate | [queue_contracts.py](../../src/qqtools/plugins/qexp/runtime/queue_contracts.py), [registry.py](../../src/qqtools/plugins/qexp/queue_providers/registry.py) | Current eligibility at claim |
| Agent replacement | [lifecycle.py](../../src/qqtools/plugins/qexp/agent/lifecycle.py), [setup.py](../../src/qqtools/plugins/qexp/agent/setup.py) | Runtime exclusion + predecessor identity evidence |
| I/O result consumption | [ordinary.py](../../src/qqtools/plugins/qexp/agent/project_io/drivers/ordinary.py), [executor.py](../../src/qqtools/plugins/qexp/agent/project_io/executor.py) | Matching request, binding, and operation evidence |
| Exact count / absence | [projection.py](../../src/qqtools/plugins/qexp/runtime/observation/projection.py), [dashboard.py](../../src/qqtools/plugins/qexp/runtime/observation/dashboard.py) | Complete coverage of claimed view |
| Maintenance sleep | [maintenance_outbox.py](../../src/qqtools/plugins/qexp/runtime/maintenance_outbox.py), [maintenance_service.py](../../src/qqtools/plugins/qexp/runtime/maintenance_service.py) | Verified coverage of current work + wakeup for later changes |

## Kernel and Project I/O boundaries

- **Queue kernel vs provider:** Kernel owns typed observations and validation boundaries; provider owns ranking, traversal, and continuation. Registry selects a built-in provider statically (scoped override is test-only; no third-party runtime plugin loading).
- **Project I/O lifecycle vs drivers:** Executor owns request preparation, consumption, and centralized mutation/worker-exit policy. Ordinary services share one `OrdinaryPass` per visit (unified stale retirement, backoff, retry); each driver owns input selection, handler execution, and outcome interpretation (e.g., source retirement). Special proof-order ops (`scheduler_launch_authorize`) stay outside `OrdinaryPass`.
- **Budget admission vs local progress:** Ranked scans and maintenance share budget accounting (`InvocationLedger.admitted()`) while keeping separate ordering/checkpoint proofs. Rationale and rejected unified-driver prototypes: [ADR-QEXP-0012](../adr/qexp/0012-shared-work-admission-and-local-progress.md).

## Extending qexp

Before adding state or an operation, trace what a second process must do if the first crashes immediately after the business effect commits—that defines the durable record, fence, and reconciliation path.

### Add an ordinary Project I/O operation

Reference example: `maintenance_flush_event` under [agent/project_io/](../../src/qqtools/plugins/qexp/agent/project_io/) (paths below are relative to it).

| Step | Files | Requirement |
| --- | --- | --- |
| Request schema | `protocol/records.py`, `protocol/request_params.py` | Register kind + exact input validation; driver supplies domain inputs, preparation adds `machine_name` from binding |
| Result binding | `protocol/evidence_validation.py` | Validate outcome + reason together; reject mismatched event/digest |
| Failure policy | `protocol/operation_policy.py`, `operations.py` | Declare mutation policy once; register handler + replay/validation rules (mutating worker loss -> `outcome_unknown`) |
| Handler | `handlers/maintenance_ops.py` | Execute fenced effect, return evidence, define safe repeated-request behavior |
| Preparation | `executor.py` | Add `prepare_<kind>` matching driver grant args (looked up by name) |
| Routing | `drivers/request_decisions.py`, `drivers/common.py`, `drivers/ordinary.py` | Assign service class, stale handling, and single retry scope (binding tuple / background routing / separate prevalidation authority) |
| Interpretation | `drivers/maintenance_and_upgrade.py` | Decide source retirement, failure-state clearing, and retry |

- **Ambiguous reset grant:** Trace `result_for_consumption` (`drivers/common.py`) -> `executor.py` service/activation reset allowlists. Omitting a grant leaves ambiguous requests unresolved; grant generic reset only when exact-request retry is safe, else implement dedicated reconciliation. Cover admitted & rejected kinds in [test_project_io_request_lifecycle.py](../../tests/unit/qexp/test_project_io_request_lifecycle.py).
- **Driver visit (`OrdinaryPass`):** (1) build enabled validated binding map and drain `completed()` before fresh work; (2) interpret each result before requesting next (e.g., retire local source only on `flushed` or explicit retirable reason; retry if retirement fails); (3) if executor can start work, check `due()`, select one input, call `offer()`.
- **Special ops & wire compat:** Launch/ownership-replacement ops stay outside `OrdinaryPass`. New wire kinds require mixed-version assessment under [compatibility governance](compatibility-governance.md).
- **Verification** (test invalid input, stale binding, worker loss post-effect, delayed result, next retry):

```bash
./scripts/dev test tests/unit/qexp/test_project_io_request_lifecycle.py \
  tests/unit/qexp/test_project_io_worker_operations.py \
  tests/unit/qexp/test_project_io_driver_decisions.py
```

### Other extension points

| Extension | Entry & tests | Required invariants & test cases | Spec |
| --- | --- | --- | --- |
| Scheduling policy | [QueueProviderProtocol](../../src/qqtools/plugins/qexp/runtime/queue_contracts.py), [scoped override](../../src/qqtools/plugins/qexp/queue_providers/registry.py), [ranked progress tests](../../tests/unit/qexp/test_kernel_ranked_progress.py) | Keep selection, validation, primary demand, quiescence, witness consistent; return bounded continuation on budget exhaustion; keep claim/launch rechecks; test mid-claim pause & higher-priority arrival | [runtime §4](../spec/qexp/qexp_runtime_spec.md#4-runtime-invariants) |
| Derived index | [publication tests](../../tests/integration/qexp/test_observation_publication.py) | Define authority, visibility commit point, all writers (incl. recovery); invalidate before mutation; withhold exact negative answers on interrupted publish; test truncated tails & empty pages with continuation | [runtime §4.1](../spec/qexp/qexp_runtime_spec.md#41-coverage-of-derived-data) |
| Background maintenance | [rotation tests](../../tests/integration/qexp/test_maintenance_rotation.py) | Charge selection + execution to one ledger; reserve checkpoint cost; reject stale progress overwrites; verify coverage before sleep (test 1-item budget + continuous arrivals + mid-scan due transition) | [maintenance spec](../spec/qexp/qexp_maintenance.md#runtime-ownership-boundaries) |
| Persistent state | [upgrade guide](../spec/qexp/qexp_upgrade_guide.md#rolling-changes-to-maintenance-queue-ordering) | Define identity, writer, lock order, commit point, retirement; trace crash before/after each write; verify older readers *and* writers (field stripping / size expansion on downgrade); register level/shims | [compatibility governance](compatibility-governance.md) |
