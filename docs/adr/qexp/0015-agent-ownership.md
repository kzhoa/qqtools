---
doc_type: adr
adr_id: ADR-QEXP-0015
status: accepted
updated_at: 2026-12-17
archived_at:
supersedes: []
superseded_by:
---

# ADR-QEXP-0015: Require evidence before replacing an Agent

## Context

A read of Agent status can fail while its process still holds the scheduler
lock. A missing PID file is also possible during interrupted startup. Treating
either observation as proof of absence risks discarding live ownership.

## Decision

Separate permission to signal a specific process from permission to replace
the runtime. Check process identity including PID and start ticks, instance
and applicable runtime identity. A reused PID cannot identify the old owner.
Preserve ambiguous evidence. During stop, establish exclusion and recheck
ambiguous evidence before stale cleanup. Block restart if stop cannot finish.

Replacement and resumed setup hold scheduler exclusion across final checks
and publication. A starting Agent checks the runtime generation again after
acquiring authority. Operator confirmation cannot establish process absence.

## Consequences

An inaccessible process can delay recovery. Diagnose the blocker and retry
once evidence is available. Agent replacement also leaves a separate question
about each authorized runner. Reconcile the original Attempt even when the
old Agent is conclusively gone.

See [Agent ownership tests](../../../tests/integration/qexp/test_agent_ownership.py),
[runtime §17](../../spec/qexp_runtime_spec.md#17-agent-lifecycle) and the
[upgrade guide](../../spec/qexp_upgrade_guide.md#diagnose-a-damaged-machineruntime-identity).
