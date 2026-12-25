---
doc_type: adr
adr_id: ADR-QEXP-0013
status: accepted
updated_at: 2026-12-25
---

# ADR-QEXP-0013: Format-7 storage and isolation

Writers that interpret the same control files differently can each believe they own a Task.
A single schema with validation before mutation makes incompatible ownership claims fail
early. Draining and reinitializing incompatible roots costs downtime but avoids concurrent
writers using different recovery rules.

Shared filesystem calls can stall indefinitely. Isolated workers keep the agent responsive,
and epoch and binding checks prevent stale completions from authorizing work. Acyclic
package dependencies keep shared I/O out of machine-local supervision.

Copy-on-write projections let readers observe bounded snapshots without maintaining a
writable database per host. Marking affected scopes before authoritative writes makes
interrupted updates detectable. A projection alone cannot grant launch authority.
