---
doc_type: adr
adr_id: ADR-QPIPELINE-0003
status: accepted
updated_at: 2026-12-25
---

# ADR-QPIPELINE-0003: Scheduler triggers

A plateau scheduler needs a fresh validation metric. An update-driven schedule instead
tracks changes to the model, so changing validation frequency must not silently change
its learning-rate curve. An explicit trigger keeps the unit predictable and avoids
advancing the same schedule at both boundaries.
