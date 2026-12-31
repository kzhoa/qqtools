---
doc_type: adr
adr_id: ADR-QPIPELINE-0011
status: accepted
updated_at: 2026-12-31
---

# ADR-QPIPELINE-0011 — Runner ownership of training loss normalization

Only the task knows which observations its mean represents. Only the runner
knows which replicas and microbatches contribute to the same update. Passing
the effective count with each mean lets the runner compensate for DDP gradient
averaging exactly once, including for objectives computed directly by the task.
Using that count for training reports keeps small batches from receiving
disproportionate weight. Other reporting units belong in separate metrics.

Independent means require separate counts until each contribution is normalized.
Streaming gradient accumulation merges gradients before the final counts are
known. One divisor cannot recover the separate contributions, so this mode
requires a shared statistical unit.
