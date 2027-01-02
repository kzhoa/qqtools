---
doc_type: adr
adr_id: ADR-QPIPELINE-0007
status: accepted
updated_at: 2027-01-02
---

# ADR-QPIPELINE-0007: Read-only task contexts and optimization phase boundary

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

The same read-only handle boundary applies to task lifecycle hooks (`on_epoch_start`,
`on_train_batch_end`, `on_validation_end`, `on_epoch_end`, `on_early_stop`): they receive
frozen event snapshots only and must not expose `model`, `optimizer`, `RunningState`, or
runner handles. Exposing a raw `model` reference breaks runtime invariants across
training modes: under `ScheduleFreeAdamW`, `on_epoch_end` runs inside `boundary_eval_cm`
when evaluation or a run limit coincides with epoch end and outside it otherwise, so the
same model object exposes evaluation weights (`x_t`) or training weights (`y_t`) depending
on `eval_interval`; under DDP, rank-local mutations can silently diverge replicas or break
`find_unused_parameters=False` and optimizer parameter groups; under EMA, main-model
mutations desynchronize the shadow copy; and mutating weights in `on_validation_end` or
`on_epoch_end` conflicts with best-vs-regular checkpoint ordering
([ADR-QPIPELINE-0005](0005-checkpoint-progress-cursor-semantics.md)). Stage- or
step-conditioned forward behavior belongs in `batch_forward(..., *, ctx: BatchContext)`,
and initialization-time model setup belongs in `init_train_model(model, args)`.
