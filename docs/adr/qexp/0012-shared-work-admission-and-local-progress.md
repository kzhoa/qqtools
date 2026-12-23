---
doc_type: adr
adr_id: ADR-QEXP-0012
status: accepted
updated_at: 2026-12-23
archived_at:
supersedes: []
superseded_by:
---

# ADR-QEXP-0012: Share work admission and keep progress checks with the service

## Context

A bounded ready-queue scan can repeatedly reread an expensive prefix without
advancing, and a maintenance worker can repeatedly pick the same failing retry
while other due entries wait. Both paths honor their per-turn limits, yet a
turn limit alone does not prove forward progress.

A common execution driver initially looked attractive because both paths reserve
operations, check deadlines, and yield. Four design prototypes were evaluated to
find where that overlap ends:

| Design alternative | What the prototype showed |
| --- | --- |
| Local loops | Each service could advance independently, but each had to settle its own reservations on every exit path. |
| Shared step driver | A driver could reject repeated positions, but a fresh nested ledger could still admit work after the parent reached its limit. |
| Driver plus shared rotation | FIFO rotation picked retained rank 7 ahead of newly visible rank 1. The same rule preserves maintenance fairness while violating ranked scheduling order. |
| Shared admission with local loops | One reservation covered selection and execution, and the admission scope settled injected selection failures while each service kept its own proof of advancement. |

These experiments exercised bounded cases; they establish neither a throughput
advantage nor protection against a filesystem call that never returns.

## Decision

Share bounded work-budget accounting through
[kernel/budget.py](../../../src/qqtools/plugins/qexp/kernel/budget.py) (`WorkBudget`, superseding
the pre-Format-7 `InvocationLedger.admitted()` / `SliceBudget.resumable()` prototype). Ranked
selection, Observation queries, Group-control scans, and obligation maintenance share the same
operation, byte, and soft-deadline admission primitive without refreshing a parent's budget.

Each service retains its own progress and ordering contract: ranked traversal
validates continuation and candidate evidence, whereas maintenance rotates
eligible entries and separately verifies full coverage before sleeping (seeing
one future entry does not prove its peers are also waiting). The
[layer and isolation boundaries](../../development/qexp-architecture.md#layer-and-isolation-boundaries)
remain independent of both ordering policies.

## Consequences and reconsideration

Forward progress still depends on continued service turns, returning I/O
dependencies, and stability of the relevant facts (see the
[maintenance contract](../../spec/qexp/qexp_maintenance.md#retry-and-service-rules)).

Revisit a wider shared driver only when another real service can remove its own
loop under the same progress contract. Compare total code including adapters,
budget charges, and checkpoint writes, and retest
[ranked selector continuation](../../../tests/integration/qexp/projections/test_ready_selector_continuation.py)
and [runner engine and audit](../../../tests/integration/qexp/projections/test_runner_engine_and_audit.py)
under late arrivals, interrupted work, and stale evidence.
