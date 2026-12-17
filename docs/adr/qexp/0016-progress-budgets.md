---
doc_type: adr
adr_id: ADR-QEXP-0016
status: accepted
updated_at: 2026-12-17
archived_at:
supersedes: []
superseded_by:
---

# ADR-QEXP-0016: Share work admission and keep progress checks with the service

## Context

A bounded scan can keep rereading an expensive prefix forever. A maintenance
worker can keep choosing the same retry while other entries remain due.
Both workers honor their per-turn limits. Neither limit proves progress.

A common driver looked attractive because both paths reserve operations,
check deadlines and yield. Four prototypes tested where the overlap ends.

| Prototype | What the experiment showed |
| --- | --- |
| Local loops | Each service could advance independently, but had to settle its own reservations on every exit. |
| Shared step driver | A driver could reject repeated positions. A fresh nested ledger could also admit work after the parent reached its limit. |
| Driver plus shared rotation | FIFO picked retained rank 7 ahead of newly visible rank 1. The same choice preserves maintenance fairness and violates ranked order. |
| Shared admission with local loops | One reservation covered selection and execution. The scope settled an injected selection failure while each service kept its own proof of advancement. |

These experiments exercised bounded cases. They establish neither a throughput
advantage nor a guarantee for a filesystem call that never returns.

## Decision

Share [work budget](../../../src/qqtools/plugins/qexp/runtime/work_budget.py)
accounting through `InvocationLedger.admitted()`. Ranked work uses
`SliceBudget.resumable()` to check soft time at meaningful boundaries while
retaining hard limits. Maintenance can transfer existing allowance to a
delegated step. A child cannot refresh the parent's budget.

Ranked traversal validates continuation and candidate evidence. Maintenance
rotates eligible entries and separately verifies the coverage needed to
sleep. Choosing one future entry cannot prove that its peers are also waiting.
The [request lifecycle](0014-project-io-lifecycle.md) remains independent of
both ordering policies.

## Consequences and reconsideration

Progress requires continued service, returning dependencies and stability of
the relevant facts. Legacy writers can reset order. See the [maintenance
contract](../../spec/qexp_maintenance.md#retry-and-service-rules).

Revisit a wider driver when another real service can remove its own loop
under the same progress contract. Compare total code including adapters,
budget charges and checkpoint writes. Retest [slow ranked traversal](../../../tests/unit/qexp/test_kernel_ranked_progress.py)
and [maintenance rotation](../../../tests/integration/qexp/test_maintenance_rotation.py)
with late arrivals, interrupted work and stale evidence.
