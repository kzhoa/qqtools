---
doc_type: adr
adr_id: ADR-QEXP-0007
status: accepted
updated_at: 2026-12-25
---

# ADR-QEXP-0007: Independent CPU and GPU lanes

Preprocessing and evaluation need bounded CPU concurrency even on GPU hosts. A machine-wide
slot budget prevents separate Projects from independently consuming the whole allowance.
Logical slots express operator intent. CPU utilization cannot reliably predict what a
training data loader will need on its next batch.

GPU Tasks do not declare their host CPU demand. Charging them an invented slot count
would make unrelated CPU work block GPU scheduling. Separate admission preserves that
independence. Reducing capacity below active reservations would invalidate commitments
already made to running Tasks.
