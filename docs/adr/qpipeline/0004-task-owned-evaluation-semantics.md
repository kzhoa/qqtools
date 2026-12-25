---
doc_type: adr
adr_id: ADR-QPIPELINE-0004
status: accepted
updated_at: 2026-12-25
---

# ADR-QPIPELINE-0004: Task-owned evaluation scores

Only the task knows how to weight heterogeneous benchmarks. Choosing the first loader or
averaging scores in the runner would silently change checkpoint selection, early stopping
and plateau scheduling. Named loaders preserve provenance. A single source snapshot per
pass keeps standard and EMA scores comparable while allowing the task to change sources
between passes. Retaining a previous score as current would count stale evidence twice.
