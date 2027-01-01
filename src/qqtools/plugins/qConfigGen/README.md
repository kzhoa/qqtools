# `qConfigGen` (`qcgen`)

Interactive CLI wizard and Draft-07 JSON Schemas for generating and validating `qConfig` YAML configuration files for `qPipeline`.

For the authoritative field specification, types, defaults, and runtime semantics, see [docs/spec/qconfig.md](../../../../docs/spec/qconfig.md).

## Usage

```bash
# Interactive mode (prompts for save directory and filename)
qcgen

# Write directly to a target path
qcgen -o ./configs/train.yaml
```

## Highlights

- **Torch-free**: Importing and running `qcgen` does not import `torch`.
- **Interactive presets vs. omitted runtime defaults**:
  - `optim.optimizer_params.weight_decay` uses `1.0e-4` as an interactive preset for native optimizers and `0.0` for `hybrid_muon` and `schedule_free_adamw` (omitting `weight_decay` at runtime always resolves to `0.0` per ADR-QPIPELINE-0008).
  - Selecting `schedule_free_adamw` automatically skips external scheduler, warmup, and EMA prompts and emits `scheduler: null` and `ema_params: {ema: false}`.
  - `optim.scheduler_params.min_lr` for `plateau` uses `1.0e-6` as an interactive preset (omitting `min_lr` at runtime resolves to `0`).
- **Standardized guidance templates**:
  - **Phased optimization (`phased` schedule mode)**: Emits commented standard examples for the compact top-level WSD arrow DSL, a multi-stage `optim.phases` mapping with stage-local arrow DSL (including optimizer switching), and a flat WSD `optim.phases` mapping under `optim:` (with no conflicting root scheduler/warmup keys). Declarative `OptimPlan` schedules support `adamw`, `adam`, `sgd`, `rmsprop`, and `hybrid_muon` and step strictly on `optimizer_step`.
  - **Multi-head loss (`multi_head` loss option)**: Emits an active 2-head `optim.loss` scaffold (`loss1: mae`, `loss2: mse`) with inline comments covering `task.batch_loss` weighting, parameterized `{name, params}` heads, and catalog-derived leaf losses.
  - **Light inline hints**: Generated YAMLs include a commented top-level `$BASE` inheritance hint and a commented `task.node_aligned_output_keys` hint for DDP graph eval/infer workloads.

## Schemas

Draft-07 JSON Schemas live under `schemas/`:

- `schemas/qConfigSchema.json` — root schema for complete resolved `qConfig` documents
- `schemas/definitions/optim.json` — loss, optimizer, phased optimization, EMA, scheduler coupling, and warmup
- `schemas/definitions/scheduler.json` — per-scheduler parameter definitions (`constant`, `linear`, `one_minus_sqrt`, `step`, `multi_step`, `cosine`, `plateau`, `expr`; optional `T_max` for `cosine`/`expr`)
- `schemas/definitions/warmup.json` — warmup parameters and epoch-suffix rules
- `schemas/definitions/runner.json` — runner mode boundaries, intervals, completion actions, checkpointing, and fork policy
- `schemas/definitions/earlystopper.json` — early stopping parameters (`enabled`, `ScoreTarget`, bounds)
- `schemas/definitions/dataloader.json` — dataloader settings
