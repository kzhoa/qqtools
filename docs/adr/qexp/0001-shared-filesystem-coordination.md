---
doc_type: adr
adr_id: ADR-QEXP-0001
status: accepted
updated_at: 2026-12-25
---

# ADR-QEXP-0001: Shared filesystem coordination

Two agents can observe the same ready Task. Cross-host locks serialize competing writes,
atomic publication keeps partial records out of view, and revision checks and fencing tokens
prevent a delayed writer from changing a newer claim. File and directory sync protect
committed state across crashes. These guarantees depend on the shared filesystem honoring
the operations across clients.

Lock age cannot distinguish a slow owner from a dead one. Remote takeover based on time
requires bounded clock evidence from both sides. Without it, keeping the claim bound to
the holder can delay recovery but avoids launching a second copy of the training job.
