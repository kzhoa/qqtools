---
doc_type: adr
adr_id: ADR-QEXP-0014
status: accepted
updated_at: 2026-12-17
archived_at:
supersedes: []
superseded_by:
---

# ADR-QEXP-0014: Share the ordinary Project I/O request lifecycle

## Context

A service may lose its worker after the business effect but before receiving
the result. Independent driver loops can disagree about when to retry, when
to retire a stale request and whether a completed transport result means the
business effect succeeded.

## Decision

Let the executor own request preparation and consumption. For ordinary
services use one [OrdinaryPass](../../../src/qqtools/plugins/qexp/agent/project_io/drivers/ordinary.py)
per visit. Resolve outstanding work against current bindings and relevant
inputs, consume matching results and offer due work through admission.
Prepare the selected request at grant. Keep the processed set local to the visit.

Declare mutation and worker-exit policy centrally. A lost mutating worker
can leave an unknown outcome. The operation supplies reconciliation or other
evidence before repeating a potentially committed effect. A start hint alone
cannot settle a request. Keep launch authorization's particular proof order
outside the ordinary pass.

## Consequences

A service retains its input selection, handler, interpretation and special
authorization checks. It also needs protocol and retry-scope registration.
For example, a completed event flush still needs a decision about retiring
its exact local source. Generic completion cannot delete it unconditionally.

See the [worked example](../../development/qexp-extension-guide.md#add-an-ordinary-project-io-operation)
and [lifecycle tests](../../../tests/unit/qexp/test_project_io_request_lifecycle.py).
