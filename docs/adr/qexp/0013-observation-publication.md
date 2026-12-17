---
doc_type: adr
adr_id: ADR-QEXP-0013
status: accepted
updated_at: 2026-12-17
archived_at:
supersedes: []
superseded_by:
---

# ADR-QEXP-0013: Prove observation coverage across interrupted publication

## Context

Two interleavings expose the limits of a Project event watermark. An unrelated
submission can move it while a Group page stays identical. A Task write can
also commit before its event append, leaving the watermark unchanged while
the index omits a failure. Filtering the existing rows cannot find that omission.

## Decision

Fence visible changes with durable invalidation before changing authority.
Publication covers the committed facts, including the batch made visible by
Submission commit. Restore clean service only with sufficient evidence. A
failed append or unverifiable committed tail must leave readers unable to
claim complete coverage. Rebuild checks authority and coordinates with writers.

Use bounded live pagination. Resume after the last inspected key, even if
every inspected row was filtered out. A continuation permits another read.
Successive reads can observe different revisions.

## Consequences

An interrupted publisher can temporarily deny a query whose answer would
have been unchanged. Keep that conservative failure until narrower evidence
can exclude missing members as well as stale rows. The query path reports
`index_not_ready` for absent or building state and `index_unavailable` for
dirty, corrupt or degraded state. Repair stays outside the read path.

See [runtime §4.1](../../spec/qexp_runtime_spec.md#41-coverage-of-derived-data)
and [publication tests](../../../tests/integration/qexp/test_observation_publication.py).
