---
doc_type: adr
adr_id: ADR-QPIPELINE-0006
status: accepted
updated_at: 2026-12-25
---

# ADR-QPIPELINE-0006: Strict EMA resume

An exponential moving average depends on the full update history. Restored model weights
cannot reconstruct it. Silently retaining the initial EMA copy would combine unrelated
training states and could select the wrong best model. Explicit initialization or offline
conversion makes the start of a new average intentional.
