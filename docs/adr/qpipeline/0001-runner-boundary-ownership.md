---
doc_type: adr
adr_id: ADR-QPIPELINE-0001
status: accepted
updated_at: 2026-12-25
---

# ADR-QPIPELINE-0001: Training boundaries

Only the orchestration layer knows how configuration, loader length and gradient accumulation
determine the effective limits. Resolving them once keeps logs and execution consistent.
A step-based run can keep its evaluation cadence tied to updates while an epoch cap bounds
passes over the dataset. A second policy in the execution loop could silently discard that cap.
