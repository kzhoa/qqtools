---
doc_type: adr
adr_id: ADR-QEXP-0014
status: accepted
updated_at: 2026-12-25
---

# ADR-QEXP-0014: Direct registration and Project directory aliases

## Direct registration

A researcher adding a worker may have access only to that worker. A mandatory handshake
requires a simultaneous session elsewhere. A successful probe covers two clients at one
moment and cannot establish a third client’s mount options or detect later changes.

A diagnostic failure can also reflect an identification error. Containers on distinct
kernels can share an image machine ID, making unrelated monotonic clocks appear comparable.
Boot UUIDs distinguish kernel boots without changing durable machine identity.

Operators need reliable cross-host locking, atomic publication, lock-handoff visibility and
durable sync. Broken storage can duplicate work or corrupt state. Keep probes available for
diagnosis and enforce actual locking, ownership and fencing failures at the operation itself.
A saved report cannot substitute for those checks or justify blocking a working deployment.

## Project directory aliases

A researcher may know a shared Project only through a short local alias. Rejecting that
alias forces the user to reconstruct a site-specific path. Saving the alias would let later
retargeting redirect an existing binding. Resolving the selected directory once at CLI
input preserves convenience and gives every alias the same physical Project identity.

A linked `.qexp` or archive component could redirect control data outside that Project.
Following it before validation would erase the evidence needed to reject it. Physical
resolution can block on remote I/O, so it must stay outside machine locks.
