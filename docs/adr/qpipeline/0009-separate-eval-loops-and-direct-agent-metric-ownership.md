---
doc_type: adr
adr_id: ADR-QPIPELINE-0009
status: accepted
updated_at: 2026-12-31
---

# ADR-QPIPELINE-0009: Separate evaluation loops and direct agent metric-window ownership

Training-time evaluation (`RunningAgent._evaluate_loader`) and standalone evaluation /
inference (`evaluate_runner`, `infer_runner`) intentionally remain separate execution
loops that share lower-level primitives (`forward_batch`, `BatchContext`,
`prepare_eval_loader_for_ddp`, `EvalDedupRuntime`, `EvaluationResult`) rather than being
unified behind a shared `Evaluator` class. Their loop contracts diverge in ways that
cannot be flattened without bidirectional callbacks: training evaluation produces raw
per-loader metrics so multi-loader stage groups can compute one stage score under
[ADR-QPIPELINE-0004](./0004-task-owned-evaluation-semantics.md), and must keep emitting
physical-batch progress events and rank-consistent collectives on `all_duplicate` DDP
padding batches; standalone `evaluate_runner` computes single-loader scores, optionally
collects and gathers prediction outputs (returning `None` on non-zero ranks), and skips
duplicate batches via `continue`; `infer_runner` runs metric-free minimal tasks.

Training metric aggregation windows (`train_avg_bank`, `interval_avg_bank`,
`train_tensor_bank`) likewise remain directly owned by `RunningAgent` rather than being
extracted into a separate `MetricAggregator` or `Window` wrapper class. Each bank follows
a distinct loop-owned temporal boundary—`train_tensor_bank` records before loss/update
and clears on gather, `AvgBank` records post-update under `emit_events`,
`interval_avg_bank` spans epochs across evaluation boundaries, warmup reset applies only
to `train_avg_bank`, and `on_epoch_end` runs between gather and reset. Because
`RunningAgent` must still orchestrate every temporal boundary directly, wrapping these
banks in a single-consumer class adds forwarding indirection and net code without
transferring algorithmic or lifecycle ownership.
