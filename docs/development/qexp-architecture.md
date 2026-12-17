# How qexp makes decisions

Start with the question a component is allowed to answer. A queue entry can
suggest a Task, a Machine can offer capacity, and an Agent can observe a live
process. Launch still requires a committed authorization for that Attempt.

The [product spec](../spec/qexp_product_spec.md) defines protected workflows.
The [runtime spec](../spec/qexp_runtime_spec.md) defines the contracts, especially
§4 for invariants, §9.7 for isolated I/O and §17 for Agent lifecycle. Use the
[extension guide](qexp-extension-guide.md) when changing a path below.

## Follow one Task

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

Arrows trace information flow. The Agent serves multiple registered Projects
on one host. Each Project can be shared by multiple Machines. Isolated Project
I/O operations carry the binding and request identity across that boundary.

1. **Visibility.** A staged Task file may already exist. The owning Submission
   Operation commits visibility for the batch. A rebuilt index must check the
   same condition as the original publisher.
2. **Selection.** The [ranked provider](../../src/qqtools/plugins/qexp/queue_providers/ranked_v1/provider.py)
   searches a bounded region of the ready projection. A candidate can go stale
   before [claim](../../src/qqtools/plugins/qexp/runtime/claims.py). Check it
   against current authority before committing. A paused Task cannot win just
   because it was eligible when read.
3. **Execution.** The claim binds the current Attempt and fencing token. The
   separate `claimed → starting` transition authorizes launch. Once authorized,
   lease expiry alone cannot authorize another runner.
4. **Recovery.** An Agent restart can leave training running. Reconcile local
   reservations, process identity and exit observations with the original
   Attempt. Shared publication can remain pending after verified local capacity
   is released. Preserve evidence until the terminal cleanup conditions hold.
5. **Observation.** Writers invalidate the observation generation before
   changing visible truth. The [query path](../../src/qqtools/plugins/qexp/runtime/observation/api.py)
   uses a clean projection. An interrupted publication can leave a committed
   Task temporarily unavailable to indexed queries.

## Find the decision owner

| Question | Where to start | What still needs proof |
| --- | --- | --- |
| Which candidate comes next? | [Queue contracts](../../src/qqtools/plugins/qexp/runtime/queue_contracts.py) and [provider registry](../../src/qqtools/plugins/qexp/queue_providers/registry.py) | Current eligibility at claim |
| Can this Agent be replaced? | [Lifecycle](../../src/qqtools/plugins/qexp/agent/lifecycle.py) and [setup](../../src/qqtools/plugins/qexp/agent/setup.py) | Runtime exclusion and predecessor evidence |
| Can an I/O result be consumed? | [Ordinary service pass](../../src/qqtools/plugins/qexp/agent/project_io/drivers/ordinary.py) and [executor](../../src/qqtools/plugins/qexp/agent/project_io/executor.py) | Matching request, binding and operation evidence |
| Can a count be exact? | [Observation projection](../../src/qqtools/plugins/qexp/runtime/observation/projection.py) and [Dashboard](../../src/qqtools/plugins/qexp/runtime/observation/dashboard.py) | Complete coverage of the claimed view |
| Can maintenance sleep? | [Outbox](../../src/qqtools/plugins/qexp/runtime/maintenance_outbox.py) and [service](../../src/qqtools/plugins/qexp/runtime/maintenance_service.py) | Verified coverage of current work and a wakeup for later changes |

## What the kernels share

The queue kernel defines typed observations and validation boundaries.
The provider owns ranking, traversal and continuation semantics. The registry
currently selects a built-in provider statically. Its scoped override is for
tests. This interface does not expose third-party runtime plugin loading.

The Project I/O lifecycle handles asynchronous requests. A service driver
interprets business outcomes. A separate work budget limits how much a turn
may start. The budget cannot decide what counts as a valid checkpoint.
For example, an outbox can rotate a retry behind its peers while a ranked
scan must consider newly visible higher-priority work.

## Why these boundaries exist

- [Coordination from current facts](../adr/qexp/0012-current-facts.md)
- [Publication and recovery](../adr/qexp/0013-observation-publication.md)
- [Project I/O lifecycle](../adr/qexp/0014-project-io-lifecycle.md)
- [Agent replacement](../adr/qexp/0015-agent-ownership.md)
- [Progress and shared budgets](../adr/qexp/0016-progress-budgets.md)
