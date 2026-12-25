---
doc_type: adr
adr_id: ADR-0003
status: accepted
updated_at: 2026-12-25
---

# ADR-0003: Release evidence for the exact commit

Version metadata affects the installed package and the version reported by clients and agents.
A feature run can omit release-only checks, even when it covers every qexp shard. Only a trusted
release run for the exact candidate establishes that the code, version and changelog passed
together. Reusing recent evidence for that commit avoids testing the same release twice.

A source checkout can mask missing wheel files and undeclared dependencies. Testing the wheel
in a clean environment before upload checks what users will actually install.
