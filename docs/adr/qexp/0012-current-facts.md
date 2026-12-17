---
doc_type: adr
adr_id: ADR-QEXP-0012
status: accepted
updated_at: 2026-12-17
archived_at:
supersedes: []
superseded_by:
---

# ADR-QEXP-0012: Coordinate from current facts

## Context

A scheduler can receive a wakeup, read a ready entry and then lose a race to
a pause. A delayed callback may still describe the original eligible Task.
Persisting that callback's conclusion creates another decision to reconcile
on recovery.

## Decision

Use events to prompt work. Reconstruct the decision from the facts required
by the operation at its commit boundary. The queue provider proposes a
candidate and supplies validation evidence. Claim checks current eligibility
under the applicable fences. Launch has a further authorization transition.

Keep durable obligations where a crash could otherwise lose work. A pending
obligation says the system owes a check or effect. Its presence alone cannot
grant the effect. A producer can change its inputs while a request is in
flight, so consumers check the identity and scope of the result again.

## Consequences

Revalidation costs reads. Bound discovery separately and carry evidence that
can be checked cheaply. A stale candidate can be discarded even after a
costly scan. Exhausting the scan budget leaves a different result from proving
that no candidate exists.

When changing a callback, test a change between observation and commitment
and a repeated delivery after settlement. See [claim validation tests](../../../tests/unit/qexp/test_kernel_claim_validation.py)
and [runtime invariants](../../spec/qexp_runtime_spec.md#4-runtime-invariants).
