---
doc_type: adr
adr_id: ADR-QEXP-0006
status: accepted
updated_at: 2026-12-25
---

# ADR-QEXP-0006: Isolated integration tests

An integration test can accidentally contact a developer’s running agent or inherit its
saved Project. Per-test homes and runtime roots isolate ownership. Tracking processes and
checking cleanup makes leaks fail in the test that created them, before they influence
another test. Parallel workers can then exercise real locks and subprocesses safely.
