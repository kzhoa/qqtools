---
doc_type: adr
adr_id: ADR-QPIPELINE-0007
status: accepted
updated_at: 2026-12-30
---

# ADR-QPIPELINE-0007: Read-only batch context and optimization phase boundary

Stage- and phase-aware execution (such as `create_graph` toggles, curriculum conditioning,
or phased loss switching) needs loop coordinates and resolved optimization phase without
turning task hooks into mutable state relays or duplicating budget resolution. Injecting
one frozen `BatchContext` only into `batch_forward` and `batch_loss` exposes read-only
coordinates without mutable runner or optimizer handles. Masking `epoch`, `global_step`,
and `optim_phase` to `None` across all evaluation and inference stages (`Stage.VAL`,
`Stage.TEST`, `Stage.INFER`, including in-loop `RunningAgent._evaluate_loader`) keeps
evaluation forward semantics independent of the training clock and post-step phase
transitions. Hook signatures for `batch_metric` and `post_metrics_to_value` remain
phase-independent, though tasks with phase-dependent `batch_forward` or `batch_loss`
remain responsible for keeping forward outputs and checkpoint/early-stop metrics
comparable across phases. Keeping `optim.phases` purely optimizer-owned, deriving phase
identity solely from `(plan, completed_steps)` without mirroring it in `RunningState` or
checkpoint state, and leaving `plan_digest` name-agnostic preserves single-clock recovery,
L0 checkpoint compatibility, and strict separation between loop control and task policy.
