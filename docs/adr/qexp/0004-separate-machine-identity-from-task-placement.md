---
doc_type: adr
adr_id: ADR-QEXP-0004
status: accepted
updated_at: 2026-12-25
---

# ADR-QEXP-0004: Machine identity and Task placement

When g3 runs `qexp run --worker g4 -- python train.py`, g3 submits the Task and g4 alone
may claim it. Treating g4 as the caller would misattribute the submission and could select
the wrong local agent or resource pool. The local binding establishes identity.
`--expect-machine` catches operator mistakes before mutation. Suppressing activation
changes nothing about that authority.

An explicit worker list makes remote placement possible without creating a Group or
granting the submitting machine permission to execute. Group membership changes require
separate intent because adding a worker also affects other Tasks in the Group. A registered
worker may be offline at submission time, so eligibility alone cannot promise immediate execution.
