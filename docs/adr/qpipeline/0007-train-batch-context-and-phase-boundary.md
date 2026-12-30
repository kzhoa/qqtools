---
doc_type: adr
adr_id: ADR-QPIPELINE-0007
status: accepted
updated_at: 2026-12-30
---

# ADR-QPIPELINE-0007: Read-only training batch context and optimization phase boundary

Training objectives such as phased loss switching need the current loop coordinates and
resolved optimization phase without turning task hooks into mutable state relays or
duplicating budget resolution. Injecting frozen loop coordinates only into `batch_loss`
keeps `batch_metric` and `post_metrics_to_value` phase-invariant; tasks that switch
training losses remain responsible for driving `BestModelTracker` and `EarlyStopper`
with a phase-invariant metric rather than mixed-objective training loss. Keeping
`optim.phases` purely optimizer-owned, deriving phase identity solely from
`(plan, completed_steps)` without mirroring it in `RunningState` or checkpoint state,
and leaving `plan_digest` name-agnostic preserves single-clock recovery, L0 checkpoint
compatibility, and strict separation between loop control and task policy.
