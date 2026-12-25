---
doc_type: adr
adr_id: ADR-QEXP-0011
status: accepted
updated_at: 2026-12-25
---

# ADR-QEXP-0011: Training-safe observation

A terminal broker in the training output path can stall writers when a viewer disconnects
or a spool fills. Optional structured snapshots let readers reconnect without changing
training descriptors or requiring delivery acknowledgements. A missing update can make the
display stale. It gives no evidence that training failed and grants no authority to stop it.
Ordinary logs remain useful for applications that publish no structured progress.
