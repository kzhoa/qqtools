---
doc_type: adr
adr_id: ADR-QPIPELINE-0005
status: accepted
updated_at: 2026-12-25
---

# ADR-QPIPELINE-0005: Checkpoint progress cursors

Recording consumed batches keeps mid-epoch and exhausted cursors meaningful under the
same rule. Advancing before a successful save could claim progress that was never persisted.
Replaying finalization on resume could apply scheduler and task changes twice. Best weights
must be captured when selected, so their snapshot can precede task finalization.
