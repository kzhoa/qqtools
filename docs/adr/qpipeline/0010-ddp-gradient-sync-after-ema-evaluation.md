---
doc_type: adr
adr_id: ADR-QPIPELINE-0010
status: accepted
updated_at: 2026-12-31
---

# ADR-QPIPELINE-0010: Preserve DDP gradient synchronization across EMA evaluation

DDP registers gradient reduction hooks on the training parameters' gradient
accumulators. Moving the model to CPU and back can replace those accumulators
even when the Python parameter objects survive. Subsequent backward passes can
then succeed with rank-local gradients, silently diverging the replicas.

Keeping the training tensors on their original device preserves these bindings.
An independent EMA copy isolates evaluation from live training state. When device
memory is limited, a CPU backup and reversible in-place copies reuse the existing
storage at the cost of extra transfers and exclusive access to the training model.
Ranks must agree that the swap succeeded before evaluation and that restoration
succeeded before training resumes. A rank unwinding a failed forward cannot safely
join another collective while peers may still be processing the loader.
