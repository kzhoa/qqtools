---
doc_type: adr
adr_id: ADR-QEXP-0012
status: accepted
updated_at: 2026-12-25
---

# ADR-QEXP-0012: Shared work budgets and service-specific progress

Giving each nested operation a fresh budget makes the total work unbounded. Sharing the
caller’s budget limits the whole turn. A deadline can prevent the next operation from
starting but cannot interrupt blocked filesystem I/O.

Ranked selection must resume after a verified prefix or it can repeatedly scan the same
candidates. Maintenance must rotate among eligible entries and verify coverage before
sleeping because one future retry says nothing about its peers. Sharing one traversal
policy would lose either ranking or fairness.
