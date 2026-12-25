---
doc_type: adr
adr_id: ADR-QPIPELINE-0002
status: accepted
updated_at: 2026-12-25
---

# ADR-QPIPELINE-0002: Counting completed optimizer updates

Gradient accumulation can consume several batches before changing the model. Counting
microbatches would shift evaluation, checkpointing and stopping relative to actual updates.
Flushing a partial window preserves its gradients. Advancing the counter before listeners
run labels each observation with the update that produced the weights.
