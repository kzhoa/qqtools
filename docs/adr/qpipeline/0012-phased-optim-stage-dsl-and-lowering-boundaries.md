---
doc_type: adr
adr_id: ADR-QPIPELINE-0012
status: accepted
updated_at: 2026-12-31
---

# ADR-QPIPELINE-0012: Stage-local arrow DSL, flat lowering, and strict phased-config boundaries

Multi-stage annealing with optimizer switches combines two orthogonal concerns:
stage-level optimization state (`optimizer`, `optimizer_params`, `reset_optimizer`,
`ema_decay`, stage budget) and intra-stage learning-rate curves. Keeping
stage state in ordered `optim.phases.<stage>` mappings while allowing each stage's
`scheduler` to use the existing 5-verb WSD arrow DSL preserves `$BASE` partial
overrides, dotted CLI sweeps, and backtracking-free Draft-07 schema validation
without introducing a nested string language or a second `optim.stages` namespace.
Top-level `optim.scheduler` arrow syntax remains a mutually exclusive single-stage
shortcut compiling through the exact same lowering pipeline.

Compilation resolves constraints in deterministic passes and lowers every syntax
form into the existing flat immutable `OptimPhasePlan` rather than introducing a
runtime DAG or parent-stage checkpoint metadata. Because every update step has
one active leaf and deterministic transitions from `(plan, completed_steps)`,
flat lowering preserves v1 checkpoint compatibility (L0), name-agnostic
`plan_digest` equivalence across compact and expanded configs, zero added
training collectives, and [ADR-QPIPELINE-0007](0007-train-batch-context-and-phase-boundary.md)
single-clock phase identity (an equivalent flat config has no parent stage to
derive).

When a stage omits outer `steps` and `until`, an all-explicit inner DSL
normalizes to `Fixed(sum(inner))` so users do not duplicate arithmetic across
`$BASE` or CLI edits, while unresolved stages normalize to `Fill`. Enforcing at
most one global `Fill`, at most one `stable()` per stage, no `until` after
`Fill`, positive duration for every segment, and existing per-literal epoch
rounding keeps budget resolution closed-form, local, and trajectory-stable
without silent truncation or zero-step swallowing.

Stage entry patches (`optimizer`, `optimizer_params`, `reset_optimizer`,
`ema_decay`) apply only to the first expanded leaf so optimizer resets never
repeat across internal curve boundaries and subsequent leaves inherit each
predecessor's `end_lr`. Rejecting `scheduler_params` by key presence alongside
stage arrow DSL (including `{}` and `null`), validating generated leaf names
(`{stage}_{index}_{verb}`) against all declared stage names before emission,
emitting `uses_phase_epoch_suffix` directly from the compiler for DDP agreement,
rejecting invalid non-arrow root `scheduler` values alongside `optim.phases`,
and rejecting duplicate explicit keys within the same qConfig YAML mapping
eliminate silent shadowing and parser drift.

Phased optimizer support admits `adamw`, `adam`, `sgd`, and built-in
`hybrid_muon` (which defines a dedicated state, group-role, and conditional
`hybrid_layout_hash` contract while preserving v1 checkpoint compatibility for
native-only plans). Additional optimizers remain excluded until they receive
dedicated state contracts: on PyTorch 2.8, `RMSprop` raises `KeyError` on
in-place `momentum: 0 -> >0` or `centered: False -> True` and retains dormant
buffers in reverse, while `Adagrad` allocates non-empty state at construction
(conflicting with empty-state fresh checkpoint validation) and applies an
internal `lr_decay` effective-LR divisor.
