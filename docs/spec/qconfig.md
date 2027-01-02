# `qConfig` Configuration File Specification

This document provides detailed explanations of all fields, types, default values, and usage specifications for `qConfig` training configuration files (train.yml).

## Table of Contents

1. [Quick Example](#quick-example)
2. [Top-Level Fields Overview](#top-level-fields-overview)
3. [optim - Optimizer Configuration](#optim---optimizer-configuration)
4. [runner - Training Runner Configuration](#runner---training-runner-configuration)
5. [task - Task Configuration](#task---task-configuration)
6. [Complete Examples](#complete-examples)
7. [Configuration Field Interactions](#configuration-field-interactions)

---

## Quick Example

Here is a complete minimal configuration file example:

```yaml
seed: 42
log_dir: ./logs/experiment_001
print_freq: 10

optim:
  loss: mse
  optimizer: adamw
  optimizer_params:
    lr: 1.0e-3
    weight_decay: 1.0e-4
  scheduler: cosine
  scheduler_params:
    T_max: 100
    eta_min: 1.0e-6
  warmup_params:
    warmup_steps: 1000
    warmup_factor: 0.01

runner:
  run_mode: epoch
  max_epochs: 100
  eval_interval: 1
  clip_grad: 1.0
  accum_grad: null
  early_stop:
    target: val_metric
    patience: 20
    mode: min

task:
  dataset: qm9
  dataloader:
    batch_size: 32
    num_workers: 4
    pin_memory: true

model:
  # model field is completely free to use
  # Users should fill in all configurations needed to initialize the model here
  # The content of this field is completely determined by the specific model implementation
  num_layers: 4
  hidden_dim: 128
  dropout: 0.1
```

### Explanation

- **seed**: Random seed for reproducibility
- **log_dir**: Directory for saving logs and checkpoints
- **print_freq**: Batch interval for printing logs
- **optim**: Optimizer, loss function, and learning rate schedule configuration (see below)
- **runner**: Training run parameters and early stopping configuration (see below)
- **task**: Task configuration including dataset and data loading (see below)
- **model**: **Completely free field**. Users should fill this with all configurations needed to initialize the model. The content is determined by the specific model implementation; the framework does not impose restrictions.

---

## Top-Level Fields Overview

Configuration files contain both user-specified fields and framework-reserved fields that are automatically set.

### User-Specified Fields

| Field         | Required | Type    | Description                                                                         |
| ------------- | -------- | ------- | ----------------------------------------------------------------------------------- |
| `seed`        | ✅        | Integer | Random seed for reproducibility                                                     |
| `log_dir`     | ✅        | String  | Directory for saving logs and checkpoints                                           |
| `optim`       | ✅        | Object  | Optimizer configuration (loss, optimizer, scheduler)                                |
| `runner`      | ✅        | Object  | Training runner configuration (mode, epochs, eval)                                  |
| `task`        | ✅        | Object  | Task configuration (dataset, data loading)                                          |
| `print_freq`  | ❌        | Integer | Batch interval for printing logs (default: 10)                                      |
| `ckp_file`    | ❌        | String  | Checkpoint file path for resuming training                                          |
| `init_file`   | ❌        | String  | Initialization file path for pretrained weights                                     |
| `render_type` | ❌        | String  | Log and progress bar rendering style (default: auto)                                |
| `model`       | ❌        | Object  | Entirely user-defined; the framework does not read or process this field in any way |

### Framework-Reserved Fields (Automatically Set)

The following fields are automatically set by the framework based on the runtime environment and `args` parameter. Users do not need to configure them:

| Field         | Type    | Description                                                 |
| ------------- | ------- | ----------------------------------------------------------- |
| `device`      | String  | Computing device (cuda/cpu), automatically selected         |
| `rank`        | Integer | Process rank in distributed training (0 for single machine) |
| `distributed` | Boolean | Whether distributed training is used, auto-determined       |

---

- **Relation**: Mutually exclusive with `init_file`; Priority: `ckp_file` > `init_file`
- **Note**: When omitted or `null`, training starts fresh (except under `runner.resume_mode: fork`, which requires an existing file). When explicitly set to a non-null value, `ckp_file` must resolve to an existing regular file; empty strings, missing paths, and directories raise `FileNotFoundError` (settled across ranks as `BoundaryDispatchError` under DDP) before log directory or recovery YAML writes.

### init_file (Model Initialization)

```yaml
init_file: ./pretrained_weights.pt
```

- **Type**: String or null
- **Default**: null
- **Description**: Initialize model with pretrained weights without restoring optimizer state
- **Effect**: Only loads model weights; optimizer and scheduler start fresh
- **Relation**: Mutually exclusive with `ckp_file`; if both are specified, `ckp_file` takes priority
- **Use Case**: Transfer learning, fine-tuning pretrained models

### render_type (Log and Progress Bar Rendering)

```yaml
render_type: auto # Default value
```

- **Type**: String
- **Default**: `auto`
- **Supported Values**:
  - `auto`: Automatically choose based on environment (tqdm if available, else plain text)
  - `plain`: Plain text output only
  - `tqdm`: Progress bar using tqdm library
  - `rich`: Rich formatted output with colors and progress bars (requires `rich` library)

- **Description**: Controls how logs and progress bars are displayed during training
- **Recommendation**:
  - `auto`: Suitable for most cases
  - `rich`: For better visual experience in interactive environments
  - `tqdm`: For standard progress bar display
  - `plain`: For batch jobs or when tqdm/rich are not available

---

## optim - Optimizer Configuration

The optimizer configuration includes loss function, optimizer, learning rate scheduler, and warmup strategy.

### Fields Summary

| Field              | Required | Type             | Description                           |
| ------------------ | -------- | ---------------- | ------------------------------------- |
| `loss`             | ✅        | String or Object | Loss function                         |
| `loss_params`      | ❌        | Object or Null   | Loss hyperparameters |
| `optimizer`        | ✅        | String           | Optimizer type                        |
| `optimizer_params` | ✅        | Object           | Optimizer parameters                  |
| `scheduler`        | ❌        | String           | Learning rate scheduler               |
| `phases`           | ❌        | Ordered mapping  | Named optimization phases             |
| `scheduler_params` | ❌        | Object           | Scheduler parameters                  |
| `warmup_params`    | ❌        | Object           | Warmup parameters                     |
| `ema_params`       | ❌        | Object           | Exponential Moving Average parameters |

### loss & loss_params (Loss Function)

Loss names are matched case-insensitively. Built-in losses support single-loss and multi-head dictionary modes.

```yaml
# 1. Single built-in loss (with optional hyperparameters)
optim:
  loss: huber
  loss_params:
    delta: 0.1
```

```yaml
# 2. Multi-head dictionary (independent per-head losses; task applies weights)
optim:
  loss:
    energy: mse
    force:
      name: smooth_l1
      params:
        beta: 0.1
```

- **Type**: String or non-empty Mapping (`loss`); Mapping or `null` (`loss_params`)
- **Supported Built-in Losses and Hyperparameters**:
  - `mse`: Mean Squared Error *(no hyperparameters)*
  - `rmse`: Root Mean Squared Error *(no hyperparameters; DDP unsupported)*
  - `mae` / `l1`: Mean Absolute Error *(no hyperparameters)*
  - `l2mae`: L2 Norm Mean Absolute Error *(no hyperparameters)*
  - `huber`: Huber Loss (`delta > 0`, default `1.0`)
  - `smooth_l1`: Smooth L1 Loss (`beta >= 0`, default `1.0`)
  - `bce`: Binary Cross Entropy *(no hyperparameters)*
  - `ce` / `cross_entropy`: Cross Entropy (`label_smoothing` in `[0, 1]`, default `0.0`)
  - `focal` / `focal_loss`: Focal Loss (`alpha > 0`, default `1.0`; `gamma >= 0`, default `2.0`)

- **Validation & Normalization Rules**:
  - `reduction`, `size_average`, and `reduce` are framework-owned and rejected inside `loss_params` / `params`. During training, `bind_training_loss` adapts recognized built-in losses to native rank-local means while the runner owns distributed and accumulation normalization (see [Training loss contract](#training-loss-contract)). Standalone `parse_loss_name(..., dpp=True)` retains the legacy `DDPMeanReducedLoss(sum)` contract.
  - Passing unknown or out-of-range parameters fails fast. Parameterless losses reject non-empty `loss_params` / `params`.
  - When `optim.loss` is a multi-head mapping, per-head entries accept `"<name>"` or `{"name": "<name>", "params": {...}}` (`"weight"` is rejected), and top-level `optim.loss_params` must be omitted, `null`, or `{}`.
  - **`$BASE` inheritance**: Because `$BASE` merges mappings recursively, setting `loss_params: {}` does not clear inherited keys. When overriding an inherited parameterized loss to a parameterless single loss (e.g., `loss: mse`), set `loss_params: null` explicitly.
  - **Upgrade note**: Previously ignored `optim.loss_params` on single or multi-head losses now activate (if valid) or fail fast (if unsupported). Review inherited `loss_params` before resuming older configs.

### optimizer (Optimizer Type)

```yaml
optim:
  optimizer: adamw
  optimizer_params:
    lr: 1.0e-3
```

- **Type**: String
- **Supported Optimizers**:
  - `adamw`: AdamW (Recommended general default)
  - `hybrid_muon`: Built-in HybridMuon (Muon + AdamW automatic routing wrapper for 2D matrix-dominated networks)
  - `schedule_free_adamw`: Built-in Schedule-Free AdamW (schedule-free averaging without an external LR schedule, phases, or EMA)
  - `adam`: Adam
  - `sgd`: Stochastic Gradient Descent
  - `rmsprop`: RMSprop

- **Recommendation**:
  - Most scenarios: `adamw`
  - Dense 2D-matrix-dominated models: `hybrid_muon`
  - Horizon-agnostic runs without WSD cooldown selection: `schedule_free_adamw`
  - Computation constrained: `sgd`
  - Sparse gradients: `adam`

### optimizer_params (Optimizer Parameters)

#### Common Parameters

```yaml
optim:
  optimizer_params:
    lr: 1.0e-3 # Learning rate (Required)
    weight_decay: 1.0e-4 # L2 regularization
```

| Parameter      | Type  | Range   | Required | Description                                  |
| -------------- | ----- | ------- | -------- | -------------------------------------------- |
| `lr`           | Float | ≥ 1e-8  | ✅        | Base learning rate                           |
| `weight_decay` | Float | ≥ 0     | ❌        | L2 regularization coefficient (default `0.0`) |
| `eps`          | Float | ≥ 1e-10 | ❌        | Numerical stability term (Adam default 1e-8) |

Omitting `weight_decay` explicitly resolves to `0.0` for every framework-constructed optimizer in both standard and phased modes—including `adamw`, intentionally overriding PyTorch `torch.optim.AdamW`'s `0.01` default. See [ADR-QPIPELINE-0008](../adr/qpipeline/0008-zero-default-weight-decay-semantics.md).

#### Adam-Specific Parameters

```yaml
optim:
  optimizer_params:
    lr: 1.0e-3
    betas: [0.9, 0.999] # (beta1, beta2)
    eps: 1.0e-9
    amsgrad: false # Use AMSGrad variant
```

| Parameter | Type    | Range      | Default      | Description                                              |
| --------- | ------- | ---------- | ------------ | -------------------------------------------------------- |
| `betas`   | Array   | [0-1, 0-1] | [0.9, 0.999] | Exponential decay rates for 1st and 2nd moment estimates |
| `amsgrad` | Boolean | -          | false        | Use AMSGrad variant (more stable)                        |

#### SGD-Specific Parameters

```yaml
optim:
  optimizer_params:
    lr: 1.0e-2
    momentum: 0.9
```

| Parameter  | Type  | Range | Description                      |
| ---------- | ----- | ----- | -------------------------------- |
| `momentum` | Float | ≥ 0   | Momentum coefficient (default 0) |

#### HybridMuon-Specific Parameters

`hybrid_muon` routes eligible trainable 2D matrices to Muon (quintic Newton–Schulz orthogonalization with Moonlight matched-RMS scaling `0.2 * sqrt(max(A, B))`) and routes all remaining trainable parameters to auxiliary AdamW inside one `qqtools.torch.optim.HybridMuon` instance sharing a single scheduled master `lr`.

```yaml
optim:
  optimizer: hybrid_muon
  optimizer_params:
    lr: 1.0e-3
    weight_decay: 0.01
    momentum: 0.95
    nesterov: true
    ns_steps: 5
    ns_dtype: auto
    betas: [0.9, 0.999]
    eps: 1.0e-8
    amsgrad: false
    adamw_lr_scale: 1.0
```

| Parameter        | Type    | Range                               | Default      | Description                                                                                          |
| ---------------- | ------- | ----------------------------------- | ------------ | ---------------------------------------------------------------------------------------------------- |
| `lr`             | Float   | ≥ 1e-8 (root); ≥ 0 (phased anchors) | Required     | Shared master learning rate across all groups                                                        |
| `weight_decay`   | Float   | ≥ 0                                 | `0.0`        | Decoupled weight decay per [ADR-QPIPELINE-0008](../adr/qpipeline/0008-zero-default-weight-decay-semantics.md) |
| `momentum`       | Float   | [0, 1) (> 0 when `nesterov: true`)  | `0.95`       | Muon momentum coefficient                                                                            |
| `nesterov`       | Boolean | -                                   | `true`       | Enable Muon Nesterov momentum                                                                        |
| `ns_steps`       | Integer | ≥ 1                                 | `5`          | Newton–Schulz iteration count                                                                        |
| `ns_dtype`       | String  | `auto`, `bfloat16`, `float32`       | `auto`       | Polynomial scratch precision (`auto` preserves FP64→FP64 and FP32→FP32 on every device)              |
| `betas`          | Array   | `[0, 1)` × `[0, 1)`                 | `[0.9, 0.999]` | Auxiliary AdamW moment decay rates                                                                   |
| `eps`            | Float   | ≥ 1e-10                             | `1e-8`       | Auxiliary AdamW numerical stability term                                                             |
| `amsgrad`        | Boolean | -                                   | `false`      | Auxiliary AdamW AMSGrad variant                                                                      |
| `adamw_lr_scale` | Float   | > 0                                 | `1.0`        | Multiplier applied to `lr` inside auxiliary AdamW updates (`desired_aux_lr / master_lr`)             |

- **Auxiliary LR scaling**: `adamw_lr_scale = desired_aux_lr / master_lr`. If the master learning rate is increased while the auxiliary AdamW learning rate should remain unchanged, reduce `adamw_lr_scale` proportionally (for example, raising master `lr` from `0.001` to `0.005` with `adamw_lr_scale: 0.2` preserves an auxiliary LR of `0.001`). Note that this multiplier also scales auxiliary decoupled weight decay (`lr * adamw_lr_scale * weight_decay`), and preserves an entire prior LR trajectory only when the master schedule (including absolute floors such as `eta_min`) is scaled proportionally.
- **Newton–Schulz precision (`ns_dtype`)**: `auto` is non-narrowing for FP64 (FP64) and FP32 (**FP32 on every device**, protecting precision-sensitive regression); BF16/FP16 parameters use BF16 scratch on native-BF16 CUDA devices and FP32 otherwise. Explicit `ns_dtype: bfloat16` opts into BF16 polynomial scratch on FP32 weights and fails fast on CPU or CUDA devices lacking native BF16 support (`torch.cuda.is_bf16_supported(including_emulation=False)`).
- **Pipeline routing and decay**: After `unwrap_logical_model`, a trainable parameter enters Muon iff `p.ndim == 2 and min(p.shape) >= 8`, its identity is not owned directly by `nn.Embedding`, `nn.EmbeddingBag`, `nn.LayerNorm`, or `nn.RMSNorm` (preserving weight-tied embeddings), and it is not excluded by `no_muon() -> Iterable[str]` / `no_muon_deep() -> Iterable[str]` hooks (resolved via `named_parameters(remove_duplicate=False)`; bare `str`/`bytes`/mappings are rejected). `no_decay()` / `no_decay_deep()` remain strictly orthogonal (decay is never inferred from dimensionality or Muon eligibility). Non-empty canonical slots `(use_muon, decay_exempt)` are emitted in slot order `[(True, False), (True, True), (False, False), (False, True)]` even at zero `weight_decay`.
- **Standard checkpoint safety**: Standard checkpoints record `qqtools_kind="hybrid_muon"` in every `param_groups` entry and require `optimizer_param_group_names_hash`, matching roles, options, promoted working-precision state integrity, and bidirectional `qqtools_kind` agreement (rejecting untagged native checkpoints into `HybridMuon` and `HybridMuon` checkpoints into native optimizers).

#### ScheduleFreeAdamW-Specific Parameters

`schedule_free_adamw` implements Defazio et al. (2024) Schedule-Free AdamW (`qqtools.torch.optim.ScheduleFreeAdamW`): training updates run at live weights $y_t = \beta_1 x_t + (1 - \beta_1) z_t$, while evaluation and checkpointing automatically project live weights in place to the averaged iterate $x_t$ across all ranks.

```yaml
optim:
  loss: mse
  optimizer: schedule_free_adamw
  optimizer_params:
    lr: 0.0025
    weight_decay: 0.0
    betas: [0.9, 0.999]
    eps: 1.0e-8
    warmup_steps: 1000
    r: 0.0
    weight_lr_power: 2.0
  scheduler: null
  ema_params:
    ema: false
```

| Parameter         | Type    | Range                                           | Default        | Description                                                                                          |
| ----------------- | ------- | ----------------------------------------------- | -------------- | ---------------------------------------------------------------------------------------------------- |
| `lr`              | Float   | ≥ 1e-8 (qConfig); > 0 (Python API)              | Required       | Base learning rate                                                                                   |
| `weight_decay`    | Float   | ≥ 0                                             | `0.0`          | Decoupled weight decay per [ADR-QPIPELINE-0008](../adr/qpipeline/0008-zero-default-weight-decay-semantics.md) |
| `betas`           | Array   | `(0, 1)` (finite reciprocal) × `[0, 1)`         | `[0.9, 0.999]` | Interpolation factor `beta1` and second-moment decay `beta2`                                         |
| `eps`             | Float   | ≥ 1e-10                                         | `1e-8`         | Numerical stability floor                                                                            |
| `warmup_steps`    | Integer | ≥ 0                                             | `0`            | Internal linear warmup updates counted on the optimizer's own step counter `k`                       |
| `r`               | Float   | ≥ 0                                             | `0.0`          | Polynomial weighting exponent                                                                        |
| `weight_lr_power` | Float   | ≥ 0                                             | `2.0`          | Learning-rate weighting exponent                                                                     |

- **Root-only, no external schedule, no EMA**: `schedule_free_adamw` lowers into a single-constant-leaf `OptimPlan` (`PlanRuntime`) for YAML and 3-line (`prepare_optimizer` + `prepare_scheduler` + `train_runner`) entrypoints, and uses `BoundRuntime` (`scheduler=None`) for direct optimizer injection. It rejects `optim.phases`, arrow DSL, active or explicit `"constant"` external `scheduler` (only `null` or `""` are allowed), non-empty `scheduler_params`, active/epoch-suffixed `warmup_params`, any injected scheduler, `ema_params.ema: true`, injected `ema_model`, and `evaluate(use_ema=True)`. Live parameters must be dense `float32` or `float64` on CPU or CUDA.
- **Checkpointing and horizon-extension forks**: Checkpoints are always serialized at evaluation weights $x_t$ with `train_mode=False`, uniform `k == state.global_step`, `qqtools_kind="schedule_free_adamw"`, paired finite `z`/`exp_avg_sq` tensors, and no `ema_state_dict` or `scheduler_state_dict`. Forking a completed or mid-run checkpoint into a longer budget (`runner.resume_mode: fork`, e.g., `60k -> 120k`) keeps averaging history (`k`, `weight_sum`, `lr_max`, `z`, `exp_avg_sq`) while resetting tracker and rotation state; modifying `lr`, `weight_decay`, or averaging options on a positive-step fork is rejected. Successful terminal runs (`status == "finished"`) exit with live evaluation weights $x_t$; failed or interrupted runs (`nan_detected`, `exception`, `user_interrupt`) require recovery from a valid checkpoint.

### Phased optimization

Use a non-empty ordered `optim.phases` mapping or an arrow-separated `optim.scheduler` string. All declarative YAML optimization forms—top-level shorthand (`null`/`constant`, `cosine`, `linear`, `one_minus_sqrt`, `expr`, `step`, `multi_step`, plus `warmup_params`), arrow DSL, and `optim.phases`—lower through the same compiler into one flat immutable `OptimPlan` executed by `OptimController`. `optim.phases` and an arrow-separated root `optim.scheduler` are mutually exclusive (setting both fails fast). When `optim.phases` is present, root `optim.scheduler` may be omitted, `null`, `""`, or a recognized standard non-plateau scheduler name (`constant`, `linear`, `one_minus_sqrt`, `step`, `cosine`, `multi_step`, `expr`); `plateau` cannot be combined with `optim.phases`, and any other value (such as `"cosine(20k)"`, `"null"`, unknown strings, or non-strings) fails fast with `ValueError`. String duration literals (suffixed `steps`/`until` such as `00.001k` or `01epoch`, and arrow-DSL durations such as `warmup(01)`) forbid leading zeros, matching the Draft-07 schema; bare unquoted YAML integers follow standard PyYAML integer parsing (avoid leading zeros like `010`, which YAML 1.1 parses as octal `8`); standard root `scheduler` names accepted alongside `optim.phases` are matched case-insensitively at runtime (matching standard mode) while the JSON schema enum uses canonical lowercase, and non-mapping YAML roots (empty, `null`, scalars, sequences) fail fast under strict qConfig loading. Both forms ignore root `optim.scheduler_params` and `optim.warmup_params`, warning on non-empty scheduler settings or nonzero warmup steps/epochs. See [ADR-QPIPELINE-0012](../adr/qpipeline/0012-phased-optim-stage-dsl-and-lowering-boundaries.md).

- **Two-tier composition & frozen keys** — Each `optim.phases.<stage>` mapping accepts only the eight frozen keys: `steps`, `until`, `optimizer`, `optimizer_params`, `reset_optimizer`, `ema_decay`, `scheduler`, and `scheduler_params`. `scheduler` accepts either a single curve name (`constant`, `linear`, `cosine`, `one_minus_sqrt`, `expr`, `step`, or `multi_step`) or the 5-verb WSD arrow DSL. Top-level `optim.scheduler: "... -> ..."` is a single-stage full-budget shortcut compiling through the same lowering pipeline. No `optim.stages` namespace or optimizer syntax inside DSL strings is supported. See [ADR-QPIPELINE-0012](../adr/qpipeline/0012-phased-optim-stage-dsl-and-lowering-boundaries.md).
- **Timeline & boundary normalization** — Stage names match `[A-Za-z_][A-Za-z0-9_]*`. Specify either relative `steps` or an increasing absolute end `until` using positive integers, `k`/`m` counts resolving to whole updates (e.g. `1.5k`), or [epoch durations](#epoch-suffix-syntax) (`max(1, int(float(coeff) * steps_per_epoch))`, converted per literal before summing). Outer boundaries normalize deterministically before solving:
  - Explicit `steps` → `Fixed(steps)`; explicit `until` → `Until(until)`.
  - Omitted outer boundary + all-explicit inner arrow DSL → `Fixed(sum(inner_durations))` (no duplicated arithmetic).
  - Omitted outer boundary + inner arrow DSL containing `stable()` or single curve / `expr` → `Fill`.
  - Both `steps` and `until`, or explicit `null` for either, are rejected.
  - Across all stages: at most one global `Fill`, at most one `stable()` per stage, no `until` after `Fill`, and every segment must resolve to `>= 1` updates. With no `Fill`, the final end must equal the effective runner budget exactly. Multiple stages may omit outer boundaries as long as at most one normalizes to `Fill`. Multiple stages may each include a local `stable()` as long as at most one of them has an unresolved outer boundary (`Fill`).
  - Stages with an explicit `steps`/`until` and an all-explicit inner DSL must satisfy `sum(inner_durations) == stage_duration`.
- **Lowering, naming, and entry patch** — Compilation runs in deterministic passes and lowers every declarative syntax form into one flat immutable `OptimPlan` (zero runtime DAG, zero `stage_name` metadata in `OptimPhase`). Generated leaf names are `warmup` / `main` / `hold` (top-level shorthand), `{stage}` (single-curve stage), `phase_{i}_{verb}` (top-level arrow DSL), or `{stage}_{i}_{verb}` (stage-local arrow DSL). Generated names are checked against all declared stage names and all previously generated names before emission to reject collisions. Stage entry patches (`optimizer`, `optimizer_params`, `reset_optimizer`, `ema_decay`) apply **only to the first expanded leaf** (`j == 0`) so `reset_optimizer` never repeats across internal curve boundaries and subsequent leaves inherit each predecessor's `end_lr`. Input configs are never mutated, preserving original stage order and DSL strings in `prepare_logdir()` snapshots (`config.yaml` / `config_ckprecover.yaml`). See [ADR-QPIPELINE-0012](../adr/qpipeline/0012-phased-optim-stage-dsl-and-lowering-boundaries.md).
- **Curves** — Built-in continuous curves are `constant`, `linear`, `cosine`, and `one_minus_sqrt`: `constant` holds the anchor LR; `linear` scales it by `start_factor` and `end_factor` (both default to 1), with absolute `eta_min` allowed instead of `end_factor`; `cosine` and `one_minus_sqrt` ($1 - \sqrt{t/D}$) decay from the anchor LR to `eta_min` (default 0, at most the anchor). Structured `optim.phases` also supports discrete `step` (`step_size`, `gamma`) and `multi_step` (`milestones`, `gamma`) curves with forward-only fork extension (`end >= global_step` when `action == "keep"`), as well as `scheduler: expr`. Put curve options in the phase's `scheduler_params`. When a stage's `scheduler` uses the arrow DSL, `scheduler_params` is forbidden by **key presence** (`"scheduler_params" in config`), rejecting `{}` and `null` alike.
- **Custom expressions (`scheduler: expr`)** — Supported both as top-level `optim.scheduler: expr` and inside structured single-curve `optim.phases` (excluded from the arrow DSL). Set `scheduler_params.expr` to a pure dimensionless multiplier $f(u)$ over normalized phase progress $u = t / D \in [0, 1]$, yielding $\text{lr}(u) = \text{anchor\_lr} \cdot f(u)$ with zero `eval()`. Allowed tokens: `+`, `-`, `*`, `/`, `**`, unary `+`/`-`, `u`, `pi`, unary `sqrt`/`cos`/`sin`/`exp`/`log`/`abs`, and variadic `min`/`max` (arity ≥ 2). Limits: ≤ 128 raw characters, ≤ 256 canonical characters, ≤ 64 AST nodes. All intermediate values must be finite real floats (negative intermediates are allowed); final $f(u)$ and scaled LR must be finite and non-negative. Exact endpoint identity (`start_lr == anchor_lr * f(0.0)`, `end_lr == anchor_lr * f(1.0)`) is enforced on compatible numerical environments and homogeneous DDP workers. If an expression fails at an unsampled discrete step during training, recovery requires starting fresh or forking from a checkpoint saved at or before the affected phase starts.
  - **Pitfall — relative floor scaling under LR sweeps**: Because `expr` multiplies `anchor_lr * f(u)`, any hardcoded relative floor scales proportionally when sweeping `--optim.optimizer_params.lr`. Prefer built-in `linear`, `cosine`, or `one_minus_sqrt` with `eta_min` when an absolute terminal LR floor is required.
  - **Pitfall — boundary discontinuities**: Phase transitions hand off `anchor_lr`, not forced continuity (for example, `stable -> expr` with `f(0) != 1` such as `1 / sqrt(2 + 8 * u)` introduces a step jump). Inspect the `entry` column in the startup `format_plan_summary()` table.
  - **Pitfall — bare scientific-notation literals in YAML / CLI**: `load_yaml()` and dotted CLI leaf creation auto-cast bare numbers such as `"1e-3"` or `"1.0"` to `float`. Use `scheduler: constant` for a unit hold (`1.0`), or parenthesize non-unit constant multipliers (e.g. `"(1e-3)"`) in YAML/CLI so they remain strings.
- **Inheritance & optimizer scope** — Start with root `optimizer` (`adamw`, `adam`, `sgd`, `rmsprop`, or `hybrid_muon`) and `optimizer_params` including `lr`. Each phase inherits the previous type and parameters, using the previous end LR as its anchor before applying overrides. Switching types starts fresh with the new type's defaults and requires explicit phase `optimizer_params.lr`. `adagrad` remains excluded from declarative `OptimPlan` / `optim.phases` and is available only via direct Python injection (see [ADR-QPIPELINE-0012](../adr/qpipeline/0012-phased-optim-stage-dsl-and-lowering-boundaries.md)).
- **State** — Same-type phases can update LR, `weight_decay`, Adam/AdamW `eps`, SGD `momentum`/`dampening`/`nesterov`, RMSprop `alpha`/`eps` (with `alpha` in `[0, 1)`, keeping `momentum` either zero or positive and keeping `centered` unchanged), and HybridMuon `nesterov`/`ns_steps`/`ns_dtype`/`eps`/`adamw_lr_scale` in place. Nesterov requires positive momentum (and zero dampening for SGD). Changing `betas` or `amsgrad`, changing HybridMuon `momentum`, dropping positive SGD momentum to zero, toggling RMSprop `momentum` between `0` and `> 0`, or toggling RMSprop `centered` requires `reset_optimizer: true`. This discards optimizer state and is valid only after a phase of the same type. Plans containing `hybrid_muon` persist an additional `optim_plan_state.hybrid_layout_hash` (hashing all four canonical slots including empty slots) alongside `param_group_names_hash` and `plan`; native-only plans omit `hybrid_layout_hash`. No internal `version` or duplicate `completed_steps` field is written inside `optim_plan_state`.
- **EMA** — With `optim.ema_params.ema: true`, phase `ema_decay` in (0, 1) overrides the inherited decay and carries forward. Phases cannot toggle EMA.
- **Overrides, `$BASE` clearing, and duplicate YAML keys** — `$BASE` merges phases by name, preserving existing positions and appending new names. Switching a `$BASE` top-level arrow-DSL config to `optim.phases` clears root with `optim.scheduler: null` (reverse uses `optim.phases: null`). Replacing an inherited single-curve stage carrying `scheduler_params` with a stage-local arrow DSL fails fast unless the inherited stage is cleared first (e.g. via an intermediate `$BASE` layer with `<stage>: null`). qConfig YAML loading (`prepare_cmd_args()` and `load_yaml(..., reject_duplicate_keys=True)`) rejects duplicate explicit keys within the same YAML mapping across inherited files while preserving legal cross-file `$BASE` overrides. Dotted CLI overrides apply last (e.g. `--optim.phases.cooldown.steps 2000`). They create missing paths or update scalar leaves using the existing type (an integer rejects `2k`). Paths allow up to eight identifier segments, with no duplicate paths, list indexing, deletion or reordering.
- **DDP startup agreement** — `OptimSession` emits `uses_phase_epoch_suffix` directly from the compiler (`compile_optim_plan()`) and compares it independently in the existing phased DDP `startup_descriptor` tuple (zero extra collectives). `runner.py` also compares ordered leaf `phase_names` via `batch_ctx_agreement` when `BatchContext` hooks opt in.

The warmup–stable–decay (WSD) arrow DSL accepts two or more calls joined by `->` using five flat verbs (no `expr` or `constant` verb; single-call strings such as `"cosine(20k)"` or `"stable()"` are rejected):
`warmup(dur[, start_factor=0.0]) -> stable([dur]) -> linear(dur[, eta_min=0.0]) | cosine(dur[, eta_min=0.0]) | one_minus_sqrt(dur[, eta_min=0.0])`.
Durations follow `steps` syntax. Warmup ramps linearly to the anchor, `stable()` fills the remainder of the stage (or global budget when outer bounds are omitted), `linear(dur[, eta_min=num])` translates directly to structured `linear` (including `eta_min > anchor_lr`), and `cosine` / `one_minus_sqrt` use the same curves as above. Equivalent resolved plans share a `plan_digest` regardless of syntax or phase names. `optim.phases` remains strictly optimizer-owned (no loss or task policy fields); tasks needing stage- or phase-aware execution opt into read-only `BatchContext` via explicit `ctx` on `batch_forward(..., *, ctx: BatchContext)` and/or `batch_loss(..., *, ctx: BatchContext)`. In all declarative `OptimPlan` runs, `ctx.optim_phase` is populated with `OptimPhaseInfo(index, name)` referencing the active deterministic leaf (`warmup`/`main`/`hold`, `{stage}`, `phase_{i}_{verb}`, or `{stage}_{i}_{verb}`) during `Stage.TRAIN`, and masked to `None` together with `epoch` and `global_step` across `Stage.VAL`, `Stage.TEST`, and `Stage.INFER`. Keyword parameter `ctx` is reserved on those hooks (positional-only core slots remain legacy positional data; `**kwargs`/`**meta`/`**ctx` never opt in). Evaluation APIs accept only `Stage.VAL` and `Stage.TEST`; tasks computing input gradients during eval/infer (`torch.no_grad()`) must locally enter `torch.enable_grad()`, and under DDP with `find_unused_parameters=False`, `batch_forward(..., *, ctx)` is intended for parameter-graph-preserving control across rank-local `total_batches` (including padded eval forwards). See [ADR-QPIPELINE-0007](../adr/qpipeline/0007-readonly-task-contexts-and-phase-boundary.md).

- **`1.6.0` checkpoint contract (clean break)** — Every `1.6.0` checkpoint writes top-level `qqtools_version` (`__version__`, provenance and diagnostics only—never hard-blocks compatible patch upgrades), uniform `optim_runtime_kind` (`"plan"` | `"bound"`), single-clock `state`, and flat `optimizer_state_dict` (no redundant top-level `epoch`/`global_step`). Runs with `optim_runtime_kind == "plan"` also store `optim_plan_state` (`param_group_names_hash`, `plan`, plus `hybrid_layout_hash` when `hybrid_muon` is present; no internal `version` or duplicate `completed_steps` field). `1.6.0` rejects `<1.6.0` training checkpoints (missing `optim_runtime_kind`) before mutating model or optimizer state.
  - **Operational compatibility & recovery**: Explicit owner-approved **L3** clean break for `qpipeline` `1.6.0` training-state checkpoints. Supported source versions: `1.6.0+` (structural validation with `qqtools_version` provenance). Mixed-version range: homogeneous `qqtools` versions required within a DDP job. Normal/recovery path: finish in-flight `1.5.x` training runs on `1.5.6`, or initialize fresh `1.6.0` runs from legacy checkpoints via weight-only `init_file`. Workload continuity / interruption budget: `qpipeline` training runs drain before upgrading to `1.6.0`; the `qexp` daemon/supervision protocol is unchanged (**L0** unaffected). See the [qPipeline guide](../guides/qpipeline.md#phased-optimization--checkpoint-forking).

### scheduler (Learning Rate Scheduler)

Learning rate schedulers automatically adjust the learning rate during training.

```yaml
optim:
  scheduler: cosine
  scheduler_params:
    T_max: 100
    eta_min: 1.0e-6
```

- **Type**: String or null
- **Supported Schedulers**:
  - `null` / `constant`: Constant LR (with `warmup_params`, lowers to `warmup -> constant`)
  - `cosine`: Cosine Annealing
  - `linear`: Linear decay/ramp
  - `one_minus_sqrt`: $1 - \sqrt{t/D}$ decay
  - `step`: Step Decay
  - `multi_step`: Multi-step Decay
  - `expr`: Safe AST Expression Decay
  - `plateau`: Reduce on Plateau (metric-driven on `valid_end`)

#### scheduler_params (Scheduler Parameters)

##### Common Stepping Policy

All declarative YAML schedules (`OptimPlan`) step strictly on completed `optimizer.step()` calls (`step_on: optimizer_step`). Passing `step_on: valid_end` on a declarative schedule is rejected—use epoch suffixes such as `10epoch` when epoch-denominated lengths are desired so validation frequency never alters the learning-rate curve. `plateau` runs strictly on `valid_end` via immutable `PlateauSpec` and `PlateauPolicy`. Python-injected custom schedulers bind an explicit trigger (`optimizer_step` or `valid_end`).

| Parameter | Type   | Allowed Values                | Default Resolution                          | Description                                        |
| --------- | ------ | ----------------------------- | ------------------------------------------- | -------------------------------------------------- |
| `step_on` | String | `optimizer_step`, `valid_end` | `optimizer_step` for declarative schedules; `valid_end` for `plateau` | Controls when the scheduler advances |

- For declarative YAML schedules (`OptimPlan`), `step_on` is strictly `optimizer_step` (`step_on: valid_end` raises `ValueError`)
- For `plateau`, `step_on` is strictly `valid_end`
- For Python-injected custom schedulers, pass `train_runner(..., optimizer=..., scheduler=..., scheduler_step_on=..., scheduler_target=...)`. First-party `prepare_optimizer(args, model)` + `prepare_scheduler(args, opt)` passes cleanly into `train_runner`: declarative configs return `PlanScheduler` (adopted into `"plan"` with full phase/EMA/fork parity), and `plateau` returns `PlateauPolicy` (bound on `valid_end`). Generic third-party schedulers must bind `scheduler_step_on` explicitly to `optimizer_step` or `valid_end` (`ReduceLROnPlateau` / `PlateauPolicy` require `valid_end`). When `scheduler_target` is provided it is validated as a `ScoreTarget` key and used to select the validation metric on `valid_end`; passing `None` leaves the target unspecified (metric-free stepping unless required by the scheduler).
- Standalone `PlateauPolicy` callers with warmup enabled must call `policy.apply_warmup_step(completed_steps)` after each completed optimizer update during warmup and pass `completed_steps=...` to `policy.step(metric, completed_steps=...)` so validation checks before `warmup_steps` do not trigger plateau decay.

See [ADR-QPIPELINE-0003](../adr/qpipeline/0003-scheduler-step-trigger-semantics.md).

##### Cosine Annealing

```yaml
optim:
  scheduler: cosine
  scheduler_params:
    T_max: 10000 # Optional cosine horizon in optimizer steps; defaults to remaining budget R = B - W
    eta_min: 1.0e-6 # Minimum learning rate
```

```yaml
# Epoch-suffix syntax:
optim:
  scheduler: cosine
  scheduler_params:
    T_max: 5epoch  # Auto-converted to 5 * steps_per_epoch
    eta_min: 1.0e-6
```

| Parameter | Type              | Range | Default | Description                                |
| --------- | ----------------- | ----- | ------- | ------------------------------------------ |
| `T_max`   | Integer or string | ≥ 1   | Remaining budget `R = B - W` | Optional horizon in optimizer steps. Supports epoch-suffix (e.g., `"5epoch"`, `"0.5epoch"`) |
| `eta_min` | Float             | ≥ 0   | 0       | Minimum learning rate                      |

- **Effect**: Learning rate decays from initial value to `eta_min` following a finite-budget cosine curve over `T_max` steps (no periodic bounce-back). When `T_max` is omitted, it defaults to the remaining post-warmup budget `R = B - W`. When `T_max < R`, a trailing `hold` phase keeps the endpoint LR (emitting a `UserWarning` when `eta_min == 0.0`). When `T_max > R`, compilation fails fast with `ValueError`.
- **Unit**: completed optimizer updates (`step_on=optimizer_step`)
- **Applicable For**: Tasks requiring gradual learning rate reduction

##### Step LR

```yaml
optim:
  scheduler: step
  scheduler_params:
    step_size: 1000 # Decay every 1000 scheduler steps
    gamma: 0.1 # Decay factor
```

| Parameter   | Type              | Range | Default | Description                             |
| ----------- | ----------------- | ----- | ------- | --------------------------------------- |
| `step_size` | Integer or string | ≥ 1   | 30      | Decay period in scheduler-step units. Supports epoch-suffix (e.g., `"2epoch"`)    |
| `gamma`     | Float             | > 0   | 0.1     | Positive finite factor multiplying learning rate |

- **Effect**: Every `step_size` scheduler steps, multiply learning rate by `gamma`
- **Default Unit**: completed optimizer updates (`step_on=optimizer_step`)
- **Epoch-Suffix**: Only allowed when `step_on=optimizer_step`.
- **Example**: If lr=0.1, step_size=1000, gamma=0.1, then after 1000 scheduler steps, lr becomes 0.01

##### MultiStep LR

```yaml
optim:
  scheduler: multi_step
  scheduler_params:
    milestones: [1000, 2000, 3000] # Decay scheduler steps
    gamma: 0.1 # Decay factor
```

| Parameter    | Type                 | Range | Default | Description                                                                                                                          |
| ------------ | -------------------- | ----- | ------- | ------------------------------------------------------------------------------------------------------------------------------------ |
| `milestones` | Integer/string Array | ≥ 1   | None    | List of scheduler steps where learning rate decays. Supports epoch-suffix per element (e.g., `["0.3epoch", "0.6epoch", "0.9epoch"]`) |
| `gamma`      | Float                | > 0   | 0.1     | Positive finite decay factor                                                                                                         |

- **Effect**: Adjust learning rate at specified scheduler steps
- **Default Unit**: completed optimizer updates (`step_on=optimizer_step`)
- **Epoch-Suffix**: Only allowed when `step_on=optimizer_step`. Mixed usage (integers and epoch-suffix strings) within the list is supported.
- **Applicable For**: When optimal decay epochs are known

##### ReduceLROnPlateau

```yaml
optim:
  scheduler: plateau
  scheduler_params:
    mode: min
    factor: 0.8
    patience: 10
    min_lr: 1.0e-7
```

| Parameter   | Type    | Range   | Default | Description                                  |
| ----------- | ------- | ------- | ------- | -------------------------------------------- |
| `mode`      | String  | min/max | min     | Optimization direction (min=lower is better) |
| `factor`    | Float   | 0-1     | 0.1     | Decay factor                                 |
| `patience`  | Integer | ≥ 0     | 10      | Validation-end checks to wait before decaying |
| `threshold` | Float   | ≥ 0     | 1e-4    | Minimum threshold for improvement            |
| `min_lr`    | Float   | ≥ 0     | 0       | Minimum learning rate lower bound (`qConfigGen` interactive preset: `1e-6`) |

- **Effect**: When monitored metric shows no improvement for `patience` validation-end checks, multiply learning rate by `factor`
- **Step Policy**: always driven by validation end (`step_on=valid_end`)
- **Applicable For**: Adaptive learning rate adjustment based on validation metrics (Recommended)
- **Relation**: Works best with `runner.early_stop.target`

##### Expression Decay (`expr`)

```yaml
optim:
  scheduler: expr
  scheduler_params:
    expr: "1 / sqrt(1 + 9 * u)"
    T_max: 10000 # Optional horizon in optimizer steps; defaults to remaining budget R = B - W
```

| Parameter | Type              | Range | Default | Description                                                                                         |
| --------- | ----------------- | ----- | ------- | --------------------------------------------------------------------------------------------------- |
| `expr`    | String            | 1–128 chars | None | Safe normalized multiplier $f(u)$ for $u \in [0, 1]$ (zero `eval()`)                                |
| `T_max`   | Integer or string | ≥ 1   | Remaining budget `R = B - W` | Optional horizon in optimizer steps. Supports epoch-suffix (e.g., `"5epoch"`) |

- **Effect**: Computes $u = t / T_{\max}$ over `[0, T_max]` and sets $\text{lr} = \text{base\_lr} \cdot f(u)$. When `T_max` is omitted, it defaults to the remaining post-warmup budget `R = B - W`. When `T_max < R`, a trailing `hold` phase keeps the endpoint LR. When `T_max > R`, compilation fails fast with `ValueError`.
- **Stepping Policy**: Strictly `optimizer_step` (`step_on: valid_end` is rejected). Supports `warmup_params`.
- **Shared Syntax & Caveats**: Uses the exact same safe AST token allowlist, length/node limits, finite non-negative checks, and caveats (relative floor scaling under LR sweeps, bare scientific-notation auto-casting in YAML/CLI) as [`optim.phases` `scheduler: expr`](#phased-optimization).

### warmup_params (Warmup Parameters)

Warmup gradually increases learning rate at the beginning of training to stabilize training.

```yaml
optim:
  warmup_params:
    warmup_steps: 1000 # Absolute steps
    warmup_factor: 0.01 # Initial LR factor
```

or

```yaml
optim:
  warmup_params:
    warmup_epochs: 5 # Converted to steps (legacy)
    warmup_factor: 0.1
```

or

```yaml
# Epoch-suffix syntax (recommended over warmup_epochs):
optim:
  warmup_params:
    warmup_steps: 0.1epoch  # Auto-converted to 0.1 * steps_per_epoch
    warmup_factor: 0.1
```

| Parameter       | Type              | Range | Default | Description                                         |
| --------------- | ----------------- | ----- | ------- | --------------------------------------------------- |
| `warmup_steps`  | Integer or string | ≥ 0   | 0       | Warmup steps. Supports epoch-suffix (e.g., `"0.1epoch"`). Higher priority than `warmup_epochs` |
| `warmup_epochs` | Integer           | ≥ 0     | 0       | Warmup epochs (only used if `warmup_steps` ≤ 0)     |
| `warmup_factor` | Float             | (0, 1] when active; [0, 1] when disabled | 0.1     | Initial learning rate factor (relative to base lr). For zero-start warmup (`start_factor=0.0`), use [`optim.phases`](#phased-optimization) / WSD arrow DSL `warmup(...)` |

- **Effect**:
  - Step 0: lr = base_lr × warmup_factor
  - Step warmup_steps: lr = base_lr
  - Linear interpolation between
- **Relation**:
  - `warmup_steps > 0`: Use directly, ignore `warmup_epochs`
  - `warmup_steps ≤ 0 && warmup_epochs > 0`: Convert to steps (`warmup_epochs × ceil(len(train_loader) / accum_grad)` in `train_runner()`, or via `batches_per_epoch` in direct `prepare_scheduler()`)
  - Both ≤ 0: Warmup disabled

- **Recommendation**:
  - Small models: warmup_steps = 1000
  - Large models/large datasets: warmup_steps = 5000-10000

### ema_params (Exponential Moving Average Parameters)

With EMA enabled, resuming via `ckp_file` requires a non-null `ema_state_dict`.
A missing value raises `ValueError` before restoring any component.
For a new EMA stage, use [weight initialization or offline conversion](../guides/qpipeline.md#enabling-ema-from-a-non-ema-checkpoint).
See [ADR-QPIPELINE-0006](../adr/qpipeline/0006-strict-ema-checkpoint-resume-and-manual-migration.md).

EMA maintains a moving average of model parameters, usually with better generalization.

```yaml
optim:
  ema_params:
    ema: true
    ema_decay: 0.99
    device: cpu          # "cpu" (default) | "model"
    accum_dtype: null    # null (default) | "float32" | "float64"
    auto_offload: false
```

| Parameter      | Type           | Range                             | Default | Description                                                                            |
| -------------- | -------------- | --------------------------------- | ------- | -------------------------------------------------------------------------------------- |
| `ema`          | Boolean        | -                                 | false   | Enable EMA (strict `bool`)                                                             |
| `ema_decay`    | Float          | `(0, 1)` (finite, open interval)  | 0.99    | EMA decay coefficient (closer to 1 = slower change); defaults to `0.99` when omitted   |
| `device`       | String         | `"cpu"`, `"model"`                | `"cpu"` | EMA placement policy: `"cpu"` keeps EMA on host RAM; `"model"` co-locates symmetrically with each rank's training model |
| `accum_dtype`  | String or null | `null`, `"float32"`, `"float64"`  | null    | Optional higher-precision accumulator dtype for EMA updates; global to the EMA run     |
| `auto_offload` | Boolean        | -                                 | false   | Back up training values to CPU and evaluate EMA in place (requires `device: "cpu"`). |

**EMA evaluation and DDP.** Both settings preserve the training model's device, parameter
identities and subsequent gradient synchronization. See [ADR-QPIPELINE-0010](../adr/qpipeline/0010-ddp-gradient-sync-after-ema-evaluation.md).

- Omitted or `false` across all entry points evaluates an independent qEMA copy. An explicit external model with `use_ema=True` also uses that path. No EMA swap occurs for standard evaluation or when EMA is absent.
- `true` uses a temporary CPU backup per rank. Once per EMA pass, copy the native projection from `ema.module` into the original parameters and registered buffers, including non-persistent buffers. Run the task against the training module (direct DDP uses `ddp.module`). Restore values and individual module modes as of swap entry on exit, including partial installation and exceptions. Never replace training storage or change gradients, optimizer state, EMA counters or accumulators. In-place copies advance autograd version counters.
- Require synchronous, exclusive evaluation between updates with an eager training module and a matching CPU shadow. Training parameters stay on the evaluation device. Registered buffers may also reside on CPU. Support non-overlapping strided layouts including channels-last weights, transposes and ordinary stepped slices. Reject meta tensors, unverified overlapping layouts, distinct tensors sharing storage, incompatible aliases, nested DDP and compiled wrappers before local writes.
- Only registered tensors are exchanged. The task must ensure equivalent forward behavior, including unregistered attributes and extra state. Evaluation does not call checkpoint hooks such as `get_extra_state()`. Keep registration stable and avoid retaining live tensor views or backward graphs. Use `false` for sharded models or when these assumptions do not hold.
- `train_runner` checks effective offload, EMA logical placement, and distributed CUDA locality at startup (rejecting non-local CUDA EMA tensors, accumulators, or counters under DDP). Direct distributed callers must agree on EMA presence, offload, logical placement, model selection, `use_ema` and call order. A distributed swap adds one status exchange after local installation and one after normal restoration. Entry rejection and loader exceptions unwind locally without an exit collective. A coordinated entry rejection permits retry once all ranks have rolled back successfully. A failed local restore or failed exit agreement invalidates the affected agent. If any rank cannot restore or communication fails, stop the job without publishing a checkpoint.
- **EMA placement (`device`)**:
  - `"cpu"` (default) keeps persistent EMA state off GPU VRAM. `"model"` co-locates a symmetric rank-local EMA shadow on each rank's training device (`local_rank` GPU under DDP; CPU on CPU-only runs), eliminating model-sized D2H update copies and enabling zero-copy independent EMA evaluation with zero extra DDP swap collectives.
  - `device: "model"` is mutually exclusive with `auto_offload: true` (rejected unconditionally at config validation, JSON schema validation, and runner startup, including CPU-only runs). Declarative YAML does not accept `"cuda"`, raw device indices, or `null` for `device`.
  - `device` is global to the EMA run and excluded from `OptimPhaseConfig` and `plan_digest`: checkpoints are bidirectionally interchangeable between `"cpu"` and `"model"` on `resume` and `fork` (loaded via CPU staging). Downgrading to older strict releases requires removing the `device` key from YAML.
- **Operational compatibility (L0)** from 1.5.5. No state migration, agent restart or interruption to running jobs. Upgrade the package consistently across ranks before launching a new job. Mixed versions within one process group are unsupported. Existing explicit `true` selects in-place evaluation. Select `false` for independent evaluation.

- **Strict validation**: Unknown keys in `optim.ema_params` are rejected (`additionalProperties: false` in `optim.json`, `ValueError` at runtime). `accum_dtype` rejects booleans, aliases (e.g., `"fp64"`, `"double"`), and unsupported dtypes (e.g., `"float16"`, `"bfloat16"`) even when `ema: false`. `device` rejects `null`, booleans, `"cuda"`, raw device indices, and unknown strings even when `ema: false`. Both `accum_dtype` and `device` are global to the EMA run and are not per-phase fields in `OptimPhaseConfig`.
- **Precision mode (`qEMA(..., accum_dtype=...)`)**:
  - `ema.accum_dtype` is a read-only property returning `None`, `torch.float32`, or `torch.float64`. `ema.module` stays in the source model's original parameter dtypes; accumulators are eagerly projected into `ema.module` via blocking in-place `copy_()` after initialization and every update.
  - Checkpoint layout is unchanged (`module.*` + scalar `torch.long` `n_averaged`).
  - **Lossless cross-precision loading**: Effective target dtype is `ema.accum_dtype or param.dtype`. Widening is allowed (FP16/BF16 → FP32/FP64, FP32 → FP64). Narrowing (FP64 → FP32, FP32 → FP16/BF16) and FP16 ↔ BF16 are rejected before mutating EMA state.
  - **Operational compatibility (L0)**: Standard `accum_dtype: null` checkpoints remain compatible with pre-feature readers. Promoted checkpoints written with `accum_dtype: "float64"` (or `"float32"` over FP16/BF16) are **not** safely readable by pre-feature readers, which silently downcast on load; use a release supporting `accum_dtype` when reading promoted checkpoints.
  - **Resource disclosure** ($N$ FP32 params, per rank): with `device: "cpu"` — `4N` persistent host RAM (native) or `12N` (`accum_dtype: "float64"`), `4N`/`8N` checkpoint payload, and `0` persistent GPU VRAM; with `device: "model"` on GPU — `4N` persistent GPU VRAM (native) or `12N` (`accum_dtype: "float64"`), `0` eval GPU delta, and `0` model-sized D2H update traffic.
  - **Unsupported operations in precision mode**: direct external mutation of `ema.module` parameters, `ema.half()`, `ema.float()`, `ema.double()`, `ema.bfloat16()`, `ema.type()`, `ema.to_empty()`, `ema.to(dtype=...)`, `ema.to("meta")`, `assign=True` in `load_state_dict`, `use_buffers=True` combined with `accum_dtype`, `ema._apply(fn)`, `share_memory()`, `set_overwrite_module_params_on_conversion(True)`, and destructive ancestor conversions (`parent.to_empty()`, `parent.half()`).

- **Effect**:
  - During training: Update both main and EMA model
  - During evaluation: Use EMA model for evaluation (optional)
  - Checkpoint saving: Save both `model_state_dict` and `ema_state_dict` in checkpoints; select best checkpoints via `runner.checkpoint.target` (e.g., `ema_val_metric`)

- **Recommended Values**:
  - 0.999: More stable EMA
  - 0.99: Balanced EMA
  - 0.9: Quick response

- **When to Use**:
  - Large datasets: Recommended
  - Dynamic learning rate scheduler: Recommended
  - Small datasets: Optional

---

## runner - Training Runner Configuration

Training runner configuration controls the main training loop, evaluation frequency, checkpoint saving, and early stopping.

### Run Mode: epoch vs step

`qConfig` supports two training modes:

#### Mode 1: Epoch Mode (Recommended)

```yaml
runner:
  run_mode: epoch
  max_epochs: 1000
  eval_interval: 1 # Evaluate every 1 epoch
  early_stop:
    target: val_metric
    patience: 50
    mode: min
```

- **Characteristics**: Process complete dataset once per epoch
- **When to Use**: Most scenarios, especially for moderately-sized datasets
- **Key Parameters**: `max_epochs`, `eval_interval` (counted in epochs)

#### Mode 2: Step Mode

```yaml
runner:
  run_mode: step
  max_steps: 100000 # Maximum 100k steps
  eval_interval: 5000 # Evaluate every 5000 steps
  early_stop:
    target: val_metric
    patience: 5
    mode: min
```

- **Characteristics**: Control training boundaries and periodic actions by completed optimizer updates rather than dataloader iterations
- **When to Use**: Very large datasets, online learning, precise step control
- **Key Parameters**: `max_steps`, `eval_interval` (counted in steps)
- **Note**: In this mode, you must provide at least one of `max_steps` or `max_epochs`. `max_steps` can be provided explicitly, or inferred from `max_epochs`, `len(task.train_loader)`, and `accum_grad` when omitted. If `max_epochs` is specified, it also remains an epoch-level secondary stopping boundary, and training stops when either limit is reached first.
- **Epoch-Suffix Auto-Compute**: In step mode, fields that normally require step counts can use `epoch` suffix syntax (e.g., `eval_interval: 0.5epoch`). The framework automatically converts to steps based on `len(task.train_loader)` and `accum_grad`. See [Epoch-Suffix Syntax](#epoch-suffix-syntax) below.

### Global Step and Optimizer-Step Semantics

`global_step` counts completed optimizer updates. It does not count dataloader iterations, gradient-accumulation microbatches, or individual samples. The counter increments immediately after a successful `optimizer.step()`.

When `accum_grad=N`, an optimizer step normally occurs after every `N` microbatches. If an epoch ends with an incomplete accumulation window, the remaining gradients are applied at epoch end, and that optimizer update also increments `global_step`.

See [ADR-QPIPELINE-0002](../adr/qpipeline/0002-gradient-accumulation-step-semantics.md).

In `run_mode: step`, the following values are measured in completed optimizer steps:

- `global_step`
- `max_steps`
- `eval_interval`
- `save_interval`

### Fields Summary

| Field             | Required | Type    | Range      | Default | Description                   |
| ----------------- | -------- | ------- | ---------- | ------- | ----------------------------- |
| `resume_mode`     | ❌        | String  | resume/fork | resume | Checkpoint restore policy |
| `run_mode`        | ✅        | String  | epoch/step | epoch   | Training mode                 |
| `max_epochs`      | ⚠️        | Integer | ≥ 1        | None    | Required in epoch mode; in step mode, at least one of `max_epochs` or `max_steps` must be provided |
| `max_steps`       | ⚠️        | Integer | ≥ 1        | null    | Effective in step mode; in step mode, at least one of `max_steps` or `max_epochs` must be provided; ignored in epoch mode |
| `eval_interval`   | ❌        | Integer or epoch-suffix string | Integer ≥ 1; suffix coefficient > 0 | 1 | Evaluation interval |
| `save_interval`   | ❌        | Integer, epoch-suffix string, or null | Integer ≥ 1; suffix coefficient > 0 | null | Regular save interval (units follow run_mode) |
| `completion.eval` | ❌        | Boolean | true/false | false | Run normal evaluation at a successful final boundary when needed |
| `completion.save` | ❌        | Boolean | true/false | false | Write a normal regular checkpoint at a successful final boundary when needed |
| `checkpoint.regular_latest_only` | ❌        | Boolean | true/false | true    | Keep only latest regular ckp  |
| `clip_grad`       | ❌        | Float   | ≥ 0.1      | null    | Gradient clipping threshold   |
| `accum_grad`      | ❌        | Integer | ≥ 1        | null    | Gradient accumulation factor  |
| `ddp_eval_dedup`  | ❌        | Boolean | true/false | true    | Remove DDP sampler-padding duplicate samples during eval/infer aggregation |
| `early_stop`      | ✅        | Object  | -          | -       | Early stopping configuration  |
| `checkpoint`      | ❌        | Object  | -          | -       | Best checkpoint configuration |

### resume_mode (Checkpoint Restore)

- `resume` (default) restores saved progress and applicable trackers. Phased resume requires a matching `plan_digest`. On `resume`, preflight rejects mismatches between configured `checkpoint` `(target, mode, min_delta)` and saved `best_model_state_dict`, as well as mismatched `early_stop` target keys against saved `earlystop_state_dict` (`earlystop_state_dict` persists `counters` and `extremums` keys only, not `mode`/patience/bounds). Use `resume_mode='fork'` to change checkpoint or early-stop policy.
- `fork` requires an explicit existing top-level `ckp_file` and a `log_dir` resolving to a different directory from the checkpoint's parent. It restores model, applicable EMA and task state, but copies only `epoch`, `global_step` and `batch_idx_in_epoch` from runner state. Best-model and early-stop trackers and checkpoint rotation start fresh.

Standard checkpoints record `optimizer_param_group_names_hash` when the optimizer parameters belong to the model, and reject mismatched parameter names, grouping, or order before mutating weights on `resume` or `fork`. Plan runs require matching parameter-group names and order. At saved step `S`, a fork must preserve the executed prefix `[0, S)`, ignoring phase names. A forward-only phase (`constant`, `step`, or `multi_step`) spanning `S`—or ending at `S` with `action_at(plan, S) == "keep"`—may move its end to any step ≥ `S` (with discrete `step`/`multi_step` updating `end_lr` accordingly). Started continuous non-constant phases (`linear`, `cosine`, `one_minus_sqrt`, `expr`) retain their original endpoints and curve definition.

For `S > 0`, compare `action_at(plan, S)` for parent and child. A committed reset or switch must match exactly. Parent `keep` permits a new reset or switch, which discards saved optimizer state. Matching actions reuse state subject to the in-place rules above. At `S = 0` there is no executed history to preserve.

### max_epochs / max_steps (Training Boundaries)

```yaml
# Epoch mode:
runner:
  run_mode: epoch
  max_epochs: 100
```

```yaml
# Step mode:
runner:
  run_mode: step
  max_steps: 100000
```

- **max_epochs**:
  - Type: Integer, ≥ 1
  - Description: Maximum number of training epochs
  - Required for epoch mode; in step mode, at least one of `max_epochs` or `max_steps` must be provided

- **max_steps**:
  - Type: Integer or null
  - Description: Maximum number of training steps
  - In step mode, at least one of `max_steps` or `max_epochs` must be provided; `max_steps` may be omitted only when it can be inferred from `max_epochs`, `len(task.train_loader)`, and `accum_grad`; ignored in epoch mode

- **Logic**:
  - `run_mode='epoch'`: Controlled by `max_epochs`
  - `run_mode='step'`: Controlled by explicit `max_steps`, or by an inferred `max_steps` derived from `max_epochs`, train-loader length, and `accum_grad`; `max_epochs` can also remain as a secondary epoch cap
  - `max_steps` in epoch mode is ignored with a warning

See [ADR-QPIPELINE-0001](../adr/qpipeline/0001-runner-boundary-ownership.md).

### eval_interval (Evaluation Interval)

At each boundary the runner reads `task.val_loader` and `task.test_loader` once and shares
the same snapshot across standard and EMA evaluation. Each accepts `None`, one loader, or a nonempty ordered mapping
of names to loaders. The task reduces the full stage result via `post_metrics_to_value`.
Raw loader metrics remain available. Only the test stage may omit its score by returning `None`.

An absent target leaves best-model tracking, patience and metric-driven scheduler state
unchanged. The current score clears while the latest valid score persists. Other boundary
events still run. See [ADR-QPIPELINE-0004](../adr/qpipeline/0004-task-owned-evaluation-semantics.md).

Training-time evaluation (`RunningAgent`) and standalone evaluation/inference
(`evaluate_runner`, `infer_runner`) remain separate execution loops that share
lower-level forward, DDP deduplication, and result primitives rather than a unified
`Evaluator` class, preserving their distinct stage-scoring, `all_duplicate` physical
progress, output-collection, and metric-free inference semantics. Within training,
metric aggregation windows (`train_avg_bank`, `interval_avg_bank`, `train_tensor_bank`)
remain directly owned by `RunningAgent` rather than wrapped in a separate aggregator
class. See [ADR-QPIPELINE-0009](../adr/qpipeline/0009-separate-eval-loops-and-direct-agent-metric-ownership.md).

```yaml
runner:
  eval_interval: 5
```

```yaml
# Epoch-suffix syntax (step mode only):
runner:
  run_mode: step
  eval_interval: 0.5epoch  # Evaluate every half epoch
```

- **Type**: Integer or epoch-suffix string (e.g., `"0.5epoch"`, `"1epoch"`)
- **Default**: 1
- **Description**: Evaluation frequency. The unit of this interval is automatically determined by `run_mode`:
  - If `run_mode='epoch'`: Specifies the number of **epochs** between evaluations. Epoch-suffix syntax is **not** allowed in this mode.
  - If `run_mode='step'`: Specifies the number of **steps** between evaluations. Supports epoch-suffix syntax.
- **Epoch-Suffix**: In step mode, the value is converted to optimizer steps using the rules in [Epoch-Suffix Syntax](#epoch-suffix-syntax).
- **Effect**: Triggers validation evaluation, best model checking, early stopping check
- **Recommendation**:
  - Small datasets: 1-5
  - Large datasets: 10-50

### save_interval (Save Interval)

```yaml
runner:
  save_interval: 1000
```

```yaml
# Epoch-suffix syntax (step mode only):
runner:
  run_mode: step
  save_interval: 1epoch  # Save every epoch
```

- **Type**: Integer, null, or epoch-suffix string (e.g., `"1epoch"`, `"0.5epoch"`)
- **Default**: null (Follows evaluation frequency)
- **Description**: Regular checkpoint saving interval. Units follow `run_mode`. Supports epoch-suffix syntax in step mode (not in epoch mode).
- **Effect**:
  - null: Automatically saves a regular checkpoint every time an evaluation is triggered based on `eval_interval`.
  - Positive integer in epoch mode: Save checkpoint every N epochs
  - Positive integer in step mode: Save checkpoint every N optimizer steps
  - Epoch-suffix in step mode: Converted to optimizer steps using the rules in [Epoch-Suffix Syntax](#epoch-suffix-syntax)

- **Note**:
  - Separate from best model checkpoint
  - Protects against interruption during long training

### checkpoint.regular_latest_only (Keep Latest Regular Checkpoint Only)

Regular and completion checkpoints save finalized progress before advancing the epoch.
Recovery skips consumed batches, advances once at natural exhaustion and rejects invalid
cursors or an empty loader. It never replays finalization. A deliberately shortened epoch
resumes like a partial epoch. Best checkpoints capture selection-time state and can omit
later task changes. See [ADR-QPIPELINE-0005](../adr/qpipeline/0005-checkpoint-progress-cursor-semantics.md).

```yaml
runner:
  checkpoint:
    regular_latest_only: true
```

- **Type**: Boolean
- **Default**: `true`
- **Description**: If `true`, only the most recent regular checkpoint (saved based on `save_interval`) will be kept. Older regular checkpoints will be automatically deleted.
- **Effect**:
  - `true`: Saves disk space by removing stale regular checkpoints.
  - `false`: All regular checkpoints are kept.
- **Note**: This setting lives under `runner.checkpoint` and only affects regular checkpoints, not the "best model" checkpoint, which is always preserved.

### clip_grad (Gradient Clipping)

```yaml
runner:
  clip_grad: 1.0
```

- **Type**: Float or null
- **Default**: null (Disabled)
- **Range**: ≥ 0.1
- **Description**: Maximum allowed gradient norm
- **Effect**:
  - null: No gradient clipping
  - Positive number: Limit gradient norm using torch.nn.utils.clip*grad_norm*

- **When to Use**:
  - RNN/LSTM: Strongly recommended (prevent gradient explosion)
  - Transformer: Recommended (clip_grad=1.0 usually works)
  - CNN: Optional

### accum_grad (Gradient Accumulation)

```yaml
runner:
  accum_grad: 4
```

- **Type**: Integer or null
- **Default**: null
- **Range**: ≥ 1
- **Description**: Accumulate gradients across multiple micro-batches before a real optimizer update.
- **Effect**:
  - null: Disable accumulation
  - 1: Equivalent to no accumulation
  - Integer > 1: Run one `optimizer.step()` every `accum_grad` micro-batches
- **Step-Mode Semantics**:
  - When `run_mode='step'` and accumulation is enabled, `global_step`, `max_steps`, `eval_interval`, and `save_interval` count completed optimizer updates, not micro-batches.
- **Epoch-End Flush**:
  - If the final accumulation window in an epoch is incomplete, the remaining gradients are still applied at epoch end.
- **Normalization** follows the [training loss contract](#training-loss-contract) for every window size.

### Training loss contract

The task defines the statistical unit. The runner normalizes gradients and training reports using the same counts ([ADR-QPIPELINE-0011](../adr/qpipeline/0011-training-loss-normalization.md)). No configuration field selects the denominator.

| `task.batch_loss(...)` return value | Training objective | `accum_grad` |
| --- | --- | --- |
| `{"loss": (value, count)}` | One local mean, possibly combining terms with a common unit | Any |
| `{"loss": value}` | Implicit count 1 per rank and microbatch | Any |
| `{"loss": {"a": (a, na), "b": (b, nb)}}` | Sum of independently normalized means with coefficients already included | null or 1 |

Only `loss` contributes to backward. Every value is a differentiable floating-point scalar tensor. A count is a finite nonnegative scalar independent of gradients and additive across observations. Counts proportional to the denominator are equivalent when the factor stays constant across ranks, updates and reporting windows. Use one nonempty level of named pairs, with stable nonempty string keys on all ranks for the runner lifetime. Ordering is immaterial. Malformed or changing schemas and named losses with accumulation fail before backward.

- For each term with total count `C > 0`, minimize `sum(value * count) / C` over the optimizer window. On ordinary DDP steps the runner packs all counts and validity into one FP64 sum after schema agreement. It multiplies each local mean by `world_size * count / C`, sums the contributions and calls backward once. On one device it sums the active terms.
- With accumulation the runner backpropagates each local mean times its count and divides gradients by `C / world_size` at flush, before clipping. The last partial window uses its actual count. DDP averages gradients. A single device has world size one.
- An absent contribution requires a finite graph-connected zero and count zero. Keep all participating branches connected on every rank. A globally empty head contributes zero. Invalid counts, nonfinite totals and windows with no positive count raise `ValueError` across ranks before any update, scheduler advance, EMA update or step increment. Numeric count errors may wait until flush and receive zero reporting weight immediately.
- Training records each emitted microbatch once. Local `loss` and `current_train_loss` contain the original local value or sum. At table, interval and epoch boundaries each `loss.<key>` is its own count-weighted mean over that reporting window. Aggregate `loss` sums these means. A single pair has only the weighted `loss` meter. Training reserves `loss`, `batch_time` and generated names. Other `batch_metric` entries keep independent counts. Evaluation semantics are unchanged.

At training setup the runner binds recognized mean losses inside dictionaries to empty-safe local means without changing the supplied modules. This includes direct `RunningAgent` and overridden `prepare_loss` paths. Native domains and supported broadcasting determine the mean. Unweighted integer CE excludes ignored positions. Focal includes zero-valued ignored positions. Empty selections and all-ignored integer CE return a differentiable zero for finite inputs. Training does not sanitize nonfinite predictions. DDP RMSE remains unsupported. Explicit sum wrappers pass through and the task must form a mean before returning it.

Standalone `parse_loss_name(..., dpp=True)` retains its distributed wrapper behavior. Unsupported mean wrappers fail at binding with migration instructions. Remove task-side distributed scaling before upgrading. See [examples and migration](../guides/qpipeline.md#training-loss-and-counts).

### early_stop (Early Stopping Configuration)

`runner.early_stop.enabled` defaults to `true`. With `false`, `target` and `patience` are optional and ignored. The runner skips early-stop collectives and neither loads nor saves `earlystop_state_dict`. Best checkpointing remains active.

```yaml
runner:
  early_stop:
    target: val_metric # Monitored metric
    patience: 50 # Wait epochs
    mode: min # Optimization direction
    min_delta: 1.0e-6 # Improvement threshold
```

| Parameter     | Type    | Range   | Default    | Description                                         |
| ------------- | ------- | ------- | ---------- | --------------------------------------------------- |
| `target`      | String  | `train_metric` / `val_metric` / `test_metric` / `ema_val_metric` / `ema_test_metric` | val_metric | Framework `ScoreTarget` key to monitor |
| `patience`    | Integer | ≥ 1     | -          | Evaluation checks to wait before stopping           |
| `mode`        | String  | min/max | min        | min=lower is better, max=higher is better           |
| `min_delta`   | Float   | ≥ 0     | 0.0        | Minimum change to qualify as improvement            |
| `lower_bound` | Float   | -       | null       | Stop if metric falls below this value               |
| `upper_bound` | Float   | -       | null       | Stop if metric rises above this value               |

- **Effect**:
  - Stop training when `target` metric shows no improvement for `patience` evaluation checks
  - Improvement defined as: `old_value - new_value >= min_delta` (mode='min') or `new_value - old_value >= min_delta` (mode='max')

- **Common Configurations**:
  - Standard validation minimization (e.g., loss/MAE): `mode: min, target: val_metric`
  - Standard validation maximization (e.g., accuracy/AUC): `mode: max, target: val_metric`
  - EMA validation tracking: `mode: min, target: ema_val_metric`

- **Relation**: Works best with `ReduceLROnPlateau` scheduler

### checkpoint (Best Checkpoint Configuration)

```yaml
runner:
  checkpoint:
    target: val_metric # Monitored ScoreTarget for best model
    mode: min # Optimization direction
    min_delta: 0.0 # Improvement threshold
```

| Parameter   | Type   | Range   | Default    | Description                                         |
| ----------- | ------ | ------- | ---------- | --------------------------------------------------- |
| `target`    | String | `train_metric` / `val_metric` / `test_metric` / `ema_val_metric` / `ema_test_metric` | val_metric | Framework `ScoreTarget` key to monitor |
| `mode`      | String | min/max | min        | min=lower is better, max=higher is better           |
| `min_delta` | Float  | ≥ 0     | 0.0        | Minimum change to qualify as improvement            |

- **Effect**:
  - Automatically saves the best model checkpoint based on the specified `target` metric.
  - An absent or empty `checkpoint` inherits `target`, `mode`, and `min_delta` from enabled early stopping. With early stopping disabled, it defaults to `val_metric`, `min`, and `0.0`.

### Epoch-Suffix Syntax

When `run_mode=step`, many step-count fields support epoch-suffix syntax to eliminate manual step calculation. The framework automatically converts values like `"0.5epoch"` to optimizer step counts.

The conversion uses the following definitions:

```text
effective_accum_grad = accum_grad if accum_grad is set else 1
optimizer_steps_per_epoch = ceil(len(task.train_loader) / effective_accum_grad)
resolved_steps = max(1, int(epoch_coefficient * optimizer_steps_per_epoch))
```

Conversion rules:

- `len(task.train_loader)` is the number of training microbatches per epoch on the current rank.
- In DDP, data partitioning is already reflected in each rank's loader length. Do not divide by `world_size` again.
- Dividing by `effective_accum_grad` converts microbatch counts to optimizer-step counts.
- `ceil()` accounts for the incomplete accumulation window that is flushed at epoch end.
- Because the epoch coefficient is positive, `int()` rounds a fractional result down to the nearest integer.
- The resolved value is clamped to a minimum of one optimizer step.
- `accum_grad=None` and `accum_grad=1` are equivalent for this conversion.
- When epoch-suffix syntax is used under DDP, all ranks must have identical `len(task.train_loader)` values. The runner raises an error if they differ.

**Supported fields**:

| Field | Allowed in step mode | Allowed in epoch mode |
| ----- | -------------------- | --------------------- |
| `scheduler_params.T_max` | Yes (if `step_on=optimizer_step`) | Yes (if `step_on=optimizer_step`) |
| `scheduler_params.step_size` | Yes (if `step_on=optimizer_step`) | Yes (if `step_on=optimizer_step`) |
| `scheduler_params.milestones` | Yes (if `step_on=optimizer_step`) | Yes (if `step_on=optimizer_step`) |
| `warmup_params.warmup_steps` | Yes | Yes |
| `runner.eval_interval` | Yes | No |
| `runner.save_interval` | Yes | No |

**Constraints**:
- Epoch-suffix is **never** allowed for scheduler parameters when `step_on=valid_end`
- Epoch-suffix is **never** allowed for `eval_interval`/`save_interval` in epoch mode
- If both `warmup_steps` and a scheduler parameter use epoch-suffix, the framework emits a warning reminding that scheduler counting begins after warmup completes

**Example**:

```yaml
runner:
  run_mode: step
  max_steps: 10000
  accum_grad: 2
  eval_interval: 0.25epoch
```

If `len(task.train_loader)=1000` microbatches per rank:

```text
optimizer_steps_per_epoch = ceil(1000 / 2) = 500
eval_interval = max(1, int(0.25 * 500)) = 125
```

Evaluation therefore runs every 125 completed optimizer updates, corresponding to approximately 250 microbatches.

The same conversion also applies to supported scheduler and warmup fields. For example:

```yaml
runner:
  run_mode: step
  max_epochs: 10
  eval_interval: 0.5epoch
  save_interval: 1epoch
  accum_grad: 4

optim:
  scheduler: cosine
  scheduler_params:
    T_max: 5epoch
    eta_min: 1.0e-6
  warmup_params:
    warmup_steps: 0.1epoch
    warmup_factor: 0.01
```

With `len(task.train_loader)=1000` and `accum_grad=4`, `optimizer_steps_per_epoch=250`, so:
- `T_max` = 5 * 250 = 1250 steps
- `eval_interval` = 0.5 * 250 = 125 steps
- `save_interval` = 1 * 250 = 250 steps
- `warmup_steps` = 0.1 * 250 = 25 steps

---

## task - Task Configuration

Task configuration defines the dataset, target variable, and data loading parameters.

### Basic Structure

```yaml
task:
  dataset: maceoff # Dataset identifier
  target: energy # Target variable (optional)
  dataloader:
    batch_size: 32
    eval_batch_size: 64
    num_workers: 4
    pin_memory: true
```

### Field Descriptions

| Field                      | Type          | Description                                                                                             |
| -------------------------- | ------------- | ------------------------------------------------------------------------------------------------------- |
| `dataset`                  | String        | Dataset identifier (e.g., `maceoff`, `qm9`, `md17`)                                                     |
| `target`                   | String        | Target variable label (dataset-dependent, free-form)                                                    |
| `node_aligned_output_keys` | Array[String] | Optional output keys aligned to graph nodes rather than samples (exempt from DDP graph sample-count checks) |
| `dataloader`               | Object        | Data loading configuration                                                                              |

**Note**: The `task` field can theoretically be customized and extended, except for `dataset` and `dataloader` which are reserved fields (required by the framework). Other fields are determined by the specific implementation.

### dataloader Sub-fields

| Field             | Type    | Range | Default | Description                        |
| ----------------- | ------- | ----- | ------- | ---------------------------------- |
| `batch_size`      | Integer | ≥ 1   | -       | Training batch size (Required)     |
| `eval_batch_size` | Integer | ≥ 1   | -       | Evaluation batch size (Optional)   |
| `num_workers`     | Integer | ≥ 0   | 0       | Number of data loading workers     |
| `pin_memory`      | Boolean | -     | true    | Pin memory for faster GPU transfer |

- **batch_size**:
  - Required
  - Larger batch size: More memory but smaller gradient noise
  - Smaller batch size: Less memory but larger gradient noise

- **eval_batch_size**:
  - Usually larger than `batch_size` (no gradient updates needed)
  - Defaults to `batch_size` if not specified

- **num_workers**:
  - 0: Main process loads data (simple but potentially slow)
  - > 0: Multiprocess data loading (recommended, requires compatible data loading)
  - Recommendation: 4-8 (depending on CPU cores)

- **pin_memory**:
  - GPU training: true (faster CPU-GPU transfer)
  - CPU training: false (save memory)

---

## Complete Examples

### Example 1: Basic Epoch Mode Training (Recommended for Beginners)

```yaml
# configs/basic_training.yaml

seed: 42
log_dir: ./logs/basic_experiment
print_freq: 10

task:
  dataset: qm9
  target: homo
  dataloader:
    batch_size: 32
    eval_batch_size: 64
    num_workers: 4
    pin_memory: true

optim:
  loss: mse

  optimizer: adamw
  optimizer_params:
    lr: 1.0e-3
    weight_decay: 1.0e-4

  scheduler: cosine
  scheduler_params:
    T_max: 100
    eta_min: 1.0e-6

  warmup_params:
    warmup_steps: 1000
    warmup_factor: 0.01

runner:
  run_mode: epoch
  max_epochs: 100
  eval_interval: 1
  clip_grad: 1.0
  early_stop:
    target: val_metric
    patience: 20
    mode: min
    min_delta: 1.0e-6
```

### Example 2: Step Mode + EMA

```yaml
# configs/step_mode_with_ema.yaml

seed: 42
log_dir: ./logs/ema_experiment
print_freq: 50

task:
  dataset: maceoff
  target: energy
  dataloader:
    batch_size: 64
    eval_batch_size: 128
    num_workers: 8
    pin_memory: true

optim:
  loss: mse

  optimizer: adamw
  optimizer_params:
    lr: 2.0e-3
    weight_decay: 1.0e-4
    betas: [0.9, 0.999]

  scheduler: plateau
  scheduler_params:
    mode: min
    factor: 0.8
    patience: 5
    min_lr: 1.0e-7

  warmup_params:
    warmup_steps: 5000
    warmup_factor: 0.01

  ema_params:
    ema: true
    ema_decay: 0.99
    auto_offload: false

runner:
  run_mode: step
  max_steps: 100000
  eval_interval: 5000
  save_interval: 10000
  clip_grad: 10.0
  accum_grad: 4
  early_stop:
    target: val_metric
    patience: 3
    mode: min
```

### Example 3: MultiStep Scheduler + Gradient Clipping

```yaml
# configs/multistep_scheduler.yaml

seed: 42
log_dir: ./logs/multistep_experiment
print_freq: 20

task:
  dataset: md17
  dataloader:
    batch_size: 32
    eval_batch_size: 128
    num_workers: 4
    pin_memory: true

optim:
  loss: mae

  optimizer: sgd
  optimizer_params:
    lr: 1.0e-2
    momentum: 0.9
    weight_decay: 1.0e-4

  scheduler: multi_step
  scheduler_params:
    milestones: [30, 60, 90]
    gamma: 0.1

  warmup_params:
    warmup_epochs: 3
    warmup_factor: 0.1

runner:
  run_mode: epoch
  max_epochs: 100
  eval_interval: 2
  clip_grad: 5.0
  early_stop:
    target: val_metric
    patience: 15
    mode: min
```

### Example 4: Resume Training from Checkpoint

```yaml
# configs/resume_training.yaml

seed: 42
log_dir: ./logs/resumed_experiment
print_freq: 10

# Resume from checkpoint (restores all states)
ckp_file: ./logs/previous_experiment/checkpoint_epoch_50.pt

task:
  dataset: qm9
  target: homo
  dataloader:
    batch_size: 32
    eval_batch_size: 64
    num_workers: 4
    pin_memory: true

optim:
  loss: mse
  optimizer: adamw
  optimizer_params:
    lr: 1.0e-3
    weight_decay: 1.0e-4

  scheduler: cosine
  scheduler_params:
    T_max: 100
    eta_min: 1.0e-6

  warmup_params:
    warmup_steps: 1000
    warmup_factor: 0.01

runner:
  run_mode: epoch
  max_epochs: 150
  eval_interval: 1
  clip_grad: 1.0
  early_stop:
    target: val_metric
    patience: 20
    mode: min
```

### Example 5: Transfer Learning (Fine-tuning Pretrained Model)

```yaml
# configs/fine_tuning.yaml

seed: 42
log_dir: ./logs/finetuning_experiment
print_freq: 10

# Load model weights only, reinitialize optimizer and scheduler
init_file: ./pretrained_models/qm9_pretrained.pt

task:
  dataset: md17
  dataloader:
    batch_size: 16
    eval_batch_size: 32
    num_workers: 4
    pin_memory: true

optim:
  loss: mse
  optimizer: adamw
  optimizer_params:
    lr: 1.0e-4 # Smaller learning rate for fine-tuning
    weight_decay: 1.0e-4

  scheduler: cosine
  scheduler_params:
    T_max: 50
    eta_min: 1.0e-7

  warmup_params:
    warmup_steps: 500
    warmup_factor: 0.1

runner:
  run_mode: epoch
  max_epochs: 50
  eval_interval: 1
  clip_grad: 1.0
  early_stop:
    target: val_metric
    patience: 10
    mode: min
```

---

## Configuration Field Interactions

Certain fields in the configuration file have logical relationships with each other. Understanding these interactions is crucial for proper configuration.

### 1. Relationship Between run_mode and Training Control Parameters

#### Impact of run_mode on max_epochs / max_steps

| Scenario                    | run_mode | max_epochs    | max_steps     | Behavior                    |
| --------------------------- | -------- | ------------- | ------------- | --------------------------- |
| Standard epoch mode         | epoch    | Specified     | Not specified | Stop at max_epochs          |
| Standard step mode          | step     | Not specified | Specified     | Stop at max_steps           |
| Inferred step mode          | step     | Specified     | Not specified | Infer `max_steps` from loader length and stop at the inferred step boundary or `max_epochs`, whichever comes first |
| Dual-boundary step mode       | step   | Specified     | Specified     | Stop at whichever limit arrives first |
| Misconfiguration in epoch mode | epoch | Not specified | Specified     | Warning: max_steps ignored  |

**Special Behaviors**:

- **max_epochs in step mode**: Specifying `max_epochs` in step mode enables an optional second stopping boundary; the run stops when either `max_steps` or `max_epochs` is reached first
- **max_steps omitted in step mode**: If `max_epochs` is provided and `len(task.train_loader)` is available as a positive integer, the runner infers `max_steps` from `optimizer_steps_per_epoch * max_epochs`, where `optimizer_steps_per_epoch` also respects `accum_grad`
- **max_steps in epoch mode**: Specifying `max_steps` in epoch mode is **ignored** by the framework; only `max_epochs` is effective

#### Impact of run_mode on eval_interval Meaning

```yaml
# Epoch mode: Evaluate every 5 epochs
runner:
  run_mode: epoch
  eval_interval: 5

# Step mode: Evaluate every 5000 steps
runner:
  run_mode: step
  eval_interval: 5000
```

**Important**: The unit of `eval_interval` automatically switches based on `run_mode`:

- `run_mode=epoch`: Counted in epochs
- `run_mode=step`: Counted in steps

#### Impact of run_mode on save_interval Meaning

```yaml
# Epoch mode: Follows eval trigger
runner:
  run_mode: epoch
  eval_interval: 5 
  save_interval: null # Will save every 5 epochs

# Step mode: Specific interval overrides eval follow behavior
runner:
  run_mode: step
  eval_interval: 2000
  save_interval: 10000 # Will strictly save every 10000 steps
```

**Key Interactions**:

- If `save_interval` is `null` (default), it automatically matches the evaluation frequency. The actual intervals will adapt to the `run_mode`:
  - `run_mode=epoch`: Saves a regular checkpoint along with validation every `eval_interval` epochs.
  - `run_mode=step`: Saves a regular checkpoint along with validation every `eval_interval` steps.
- If `save_interval` is set to a specific positive Integer, it is executed in the same unit as the current `run_mode`:
  - `run_mode=epoch`: every N epochs
  - `run_mode=step`: every N optimizer steps

### 2. Priority Between warmup_steps and warmup_epochs in warmup_params

```yaml
# Priority: warmup_steps > warmup_epochs
optim:
  warmup_params:
    warmup_steps: 1000 # This takes precedence
    warmup_epochs: 5 # Ignored
```

**Rules**:

- If `warmup_steps > 0`: Use `warmup_steps` directly, ignore `warmup_epochs`
- If `warmup_steps ≤ 0` and `warmup_epochs > 0`: Automatically convert `warmup_epochs` to steps
  - Conversion formula: `warmup_steps = warmup_epochs × batches_per_epoch`
  - Requires framework to obtain `batches_per_epoch` from the data loader
- If both ≤ 0: Warmup is disabled

**Recommendation**: Always prefer `warmup_steps` to avoid depending on `batches_per_epoch` conversion

### 3. Relationship Between early_stop and checkpoint

```yaml
runner:
  early_stop:
    target: val_metric # Monitored ScoreTarget
    mode: min # Optimization direction
    patience: 20

# Corresponding checkpoint configuration (automatically derived by framework)
# checkpoint:
#   target: val_metric
#   mode: min
```

Set a separate [checkpoint criterion](#checkpoint-best-checkpoint-configuration) to track a different `ScoreTarget` or direction.

### 3.1 Default Monitored Target Contract

The framework's canonical default monitored target key is `val_metric`. This key is derived from the task's `post_metrics_to_value(result, *, stage)` hook, which returns a single scalar representing the task's primary validation objective. Existing tasks that implement `post_metrics_to_value(result)` remain supported.

**Allowed `ScoreTarget` values**: `train_metric`, `val_metric`, `test_metric`, `ema_val_metric`, `ema_test_metric`.

**Semantic rules**:

- When `target` is omitted inside a non-empty component config (`early_stop`, non-empty `checkpoint`, or plateau scheduler), that component defaults to `val_metric`. An omitted, `null`, or empty `runner.checkpoint` block instead inherits `target`, `mode`, and `min_delta` from enabled `early_stop` (falling back to `val_metric`, `min`, `0.0` when early stopping is disabled).
- `target` is an optional override mechanism for advanced use cases where different components should monitor different `ScoreTarget` streams (e.g., early stop on `val_metric` while best-checkpoint tracks `ema_val_metric`)
- Non-empty component configs resolve their own `target` independently; there is no global resolution chain

**Per-component defaults**:

| Component | Field | Default |
| --------- | ----- | ------- |
| Early stopping | `early_stop.target` | `val_metric` |
| Best checkpoint | `checkpoint.target` | `val_metric` |
| Plateau scheduler | `scheduler_params.target` | `val_metric` |

### 4. Adaptation Between scheduler and run_mode

`run_mode` does not directly decide scheduler units.

- All declarative YAML schedules (`OptimPlan`): strictly `optimizer_step` (`step_on: valid_end` is rejected; use epoch suffixes such as `10epoch` when epoch-denominated lengths are desired)
- `plateau`: strictly `valid_end` (via `PlateauSpec` + `PlateauPolicy`)
- Python-injected custom schedulers: explicit `optimizer_step` or `valid_end` binding

#### Cosine Annealing With Optimizer-Step Semantics

```yaml
optim:
  scheduler: cosine
  scheduler_params:
    T_max: 100000           # Optional; defaults to remaining post-warmup budget R = B - W
    eta_min: 1.0e-6
```

**Correlation**:

- For declarative schedules, set `T_max`, `step_size`, and `milestones` in completed optimizer-update units (or use epoch suffixes such as `10epoch`)
- If gradient accumulation is enabled, one scheduler step still corresponds to one real `optimizer.step()`, not one micro-batch

#### Plateau Scheduler (Adaptive)

```yaml
optim:
  scheduler: plateau
  scheduler_params:
    target: val_metric # Monitored ScoreTarget (should match early_stop.target)
    patience: 5
    factor: 0.8
```

**Key Relation**:

- `scheduler.target` and `early_stop.target` should **remain consistent**
- Plateau scheduler automatically adjusts learning rate based on metric
- Plateau always steps on validation end and does not support `optimizer_step`
- If monitored metric shows no long-term improvement, learning rate gradually decreases

### 5. Mutual Exclusivity Between ckp_file and init_file

```yaml
# Cannot specify both; behavior when both are specified:
ckp_file: ./checkpoint_epoch_50.pt # Restores complete training state
init_file: ./pretrained_weights.pt # Loads only model weights
```

**Exclusivity Rules**:

- If both are specified, framework **prioritizes ckp_file**, ignoring init_file
- ckp_file: Restores model + optimizer + scheduler + training state (epoch/step/best_metric)
- init_file: Loads only model weights; optimizer and scheduler are reinitialized

**Use Cases**:

- Resuming interrupted training: Use `ckp_file`
- Transfer learning/fine-tuning: Use `init_file`

### 6. Relationship Between clip_grad and Model Type

| Model Type  | Recommended Value | Description                            |
| ----------- | ----------------- | -------------------------------------- |
| RNN/LSTM    | 1.0-5.0           | Prevents gradient explosion (required) |
| Transformer | 1.0               | Balances stability and performance     |
| GNN         | 0.5-1.0           | Adjust based on graph structure        |
| CNN         | null              | Usually not needed                     |

**Boundary Behaviors**:

- `clip_grad: null` or unspecified: Disable gradient clipping
- `clip_grad: 0`: Ineffective (use null to disable)
- `clip_grad < 0.1`: Over-clipping may cause training failure

### 7. Relationship Between batch_size and Learning Rate

**Rule of Thumb**:

- Increase batch_size → Learning rate should increase proportionally
- Decrease batch_size → Learning rate should decrease proportionally
- Typical adjustment: $\text{new\_lr} = \text{old\_lr} \times \frac{\text{new\_batch\_size}}{\text{old\_batch\_size}}$

**Example**:

```yaml
# Scenario 1: Small batch size
dataloader:
  batch_size: 16
optim:
  optimizer_params:
    lr: 1.0e-4              # Relatively small learning rate

# Scenario 2: Large batch size
dataloader:
  batch_size: 256
optim:
  optimizer_params:
    lr: 1.0e-3              # Proportionally higher learning rate
```

### 8. Relationship Between distributed and pin_memory

```yaml
# GPU distributed training
pin_memory: true            # Enable memory pinning for faster data transfer

# CPU training or memory-constrained
pin_memory: false           # Disable to save memory
```

**Key Points**:

- Framework automatically adapts behavior based on `device` and `distributed`
- Users do not need to manually specify `distributed` (framework auto-detects)
- `pin_memory` should be manually adjusted based on hardware configuration

### 9. Boundary Behaviors in Special Scenarios

#### Scenario A: step mode + Both max_epochs and max_steps Specified

```yaml
runner:
  run_mode: step
  max_epochs: 100 # Upper limit
  max_steps: 50000 # Upper limit
  eval_interval: 5000 # Evaluate every 5000 steps
```

**Behavior**:

- Training stops when `global_step >= max_steps`
- Training also stops when `epoch >= max_epochs`, whichever limit is reached first
- The runner logs that `max_epochs` is active as a secondary stopping boundary in step mode
- Epoch counters still advance normally, and in this configuration they also participate in stopping

#### Scenario B: warmup_steps > max_steps

```yaml
runner:
  run_mode: step
  max_steps: 100
optim:
  warmup_params:
    warmup_steps: 5000 # Warmup period longer than total training steps
```

**Behavior**:

- Fails fast with a configuration error (`ValueError`) when `warmup_steps >= total_steps` (`W >= B`)
- Does not auto-correct; adjust `warmup_steps < total_steps` before training

#### Scenario C: eval_interval > max_steps

```yaml
runner:
  run_mode: step
  max_steps: 1000
  eval_interval: 5000 # Evaluation interval exceeds total steps
```

**Behavior**:

- May not trigger any evaluation (except possibly at training end)
- Framework logs warning
- Recommend setting `eval_interval < max_steps`

---
