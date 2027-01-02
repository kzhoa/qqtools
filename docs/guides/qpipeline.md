# qpipeline User Guide

`qpipeline` (`qqtools.plugins.qpipeline`) is a minimal PyTorch training-loop scaffold. You implement the project-specific model and task logic, while `qpipeline` handles config-driven startup, train/validation loops, metric aggregation, and checkpointing.

## Minimal Training Entry

```python
import torch
from qqtools.plugins.qpipeline import prepare_cmd_args, qPipeline
from qqtools.torch.nn import qMLP


class MyTask:
    def __init__(self, args):
        # Your custom data logic goes here
        self.train_loader, self.val_loader = build_loaders(args)

    def batch_forward(self, model, batch):
        return {"pred": model(batch.x)}

    def batch_loss(self, out, batch, loss_fn):
        loss = loss_fn(out["pred"], batch.y)
        return {"loss": (loss, len(batch.y))}

    def batch_metric(self, out, batch):
        mae = (out["pred"] - batch.y).abs().mean()
        return {"mae": (mae, len(batch.y))}

    def post_metric_to_err(self, result):
        return result["mae"]


class MyPipeline(qPipeline):
    @staticmethod
    def prepare_model(args):
        return qMLP([16, 8, 1])

    @staticmethod
    def prepare_task(args):
        return MyTask(args)


if __name__ == "__main__":
    args = prepare_cmd_args()
    pipe = MyPipeline(args, train=True)
    pipe.fit()
```

## Training loss and counts

Keep the single-device formula in `batch_loss`. Return a local mean and how much data it represents. The runner uses the count for DDP, gradient accumulation and training logs. A bare tensor gives each rank and microbatch weight one.

For example, if the model predicts three numbers per row, native MSE averages all `3 * N` errors. Either `N` or `3 * N` works as the count while the width stays fixed. For the mean **sum of squares per row**, compute `(pred - target).square().sum(-1).mean()` and return `N`. Changing only the count cannot change the local formula.

| What the local loss averages | Count to return |
| --- | --- |
| Masked or broadcast elementwise errors | Number of contributing elements after selection or broadcasting |
| Vector norms such as `l2mae` | Number of vectors |
| Integer-target cross entropy | Positions excluding `ignore_index` |
| Probability-target cross entropy | Positions excluding the class axis |
| Built-in focal loss | All unreduced positions, including ignored entries with zero loss |
| Weighted observations | Sum of their effective weights |

**Several terms with the same unit** can share one count. For two means over the same examples, return `{"loss": (0.2 * a + 0.8 * b, len(batch.y))}`. This supports accumulation.

**Different units** need one pair per term. With `optim.loss: {energy: mse, force: l1}` and accumulation disabled, a task can average energy per graph and force per valid atom with fixed-width components.

```python
def batch_loss(self, out, batch, loss_fn):
    valid = batch.valid
    e = loss_fn["energy"](out["energy"], batch.energy)
    f = loss_fn["force"](out["force"][valid], batch.force[valid])
    return {"loss": {"energy": (0.2 * e, len(batch.energy)), "force": (0.8 * f, valid.sum())}}
```

Each term contributes once to a single backward pass. With unit coefficients, suppose two graphs have energy errors 1 and 3 and force means 2 and 8 over one and three atoms. The mean of the two graph totals is `(3 + 11) / 2 = 7`. Independent means give `(1 + 3) / 2 + (2 + 24) / 4 = 8.5`. Choose the statistical unit that matches the intended objective. With `accum_grad > 1`, only a shared count is supported.

Keep the same names on every rank and step. For an empty selection return a graph-connected zero and count zero. Built-in training losses do this for finite inputs. For third-party losses, guard the empty selection **before** taking its mean, for example with `selected.sum() if selected.numel() == 0 else criterion(selected, target)`. An entirely empty optimizer window fails. For large counts use a wide enough reduction, such as FP32, before summing or multiplying. Upcasting an already overflowing scalar cannot recover the value or its gradient.

Training reports `loss.energy` and `loss.force` with their coefficients included. Each uses its own counts across the reporting window. Their sum is `loss`. To show a raw value or use another weighting, return a separate key from `batch_metric`. Other top-level entries in `batch_loss` are auxiliary.

**Upgrading from 1.5.5**. Keep tasks that already return a local mean and matching count. Remove manual world-size factors, count collectives and flattening workarounds. Check unequal batches against one concatenated batch. Pass recognized wrappers to the runner for local binding. If a custom wrapper cannot be adapted, pass its local criterion directly and supply the count in the task. See the [full contract](../spec/qconfig.md#training-loss-contract).

## Live Progress with qexp

Because `qpipeline` enforces a stable entry contract, it pairs directly with [qexp](qexp.md) for queued execution:

```bash
qexp run -- python entry.py --config configs/train.yaml
```

When `qexp` launches a standard `qpipeline` training script, live progress is connected automatically without adding a callback, reporter, progress path, or `qpipeline` configuration change. Inspect the running Task with:

```bash
qexp show TASK_ID
qexp show TASK_ID --watch
qexp logs TASK_ID --follow
```

For a new Task, enable the independent progress viewer and metric snapshots with `qexp run --live-progress -- python entry.py --config configs/train.yaml`. Use `qexp show TASK_ID --details` for all reported metrics, or add `--watch` for a refreshing detailed view. To make this the default for future submissions to a Group, run `qexp group set GROUP --live-progress`.

```text
Progress status: available
Stage: validation
Progress: 20/100 batch (20.0%)
Message: Dataset B · EMA · Epoch 4/10
Progress reported: 2026-09-18 16:00:25 UTC (35s ago)
```

### Reporting Interval and Custom Producers

Progress reporting defaults to one update every 30 seconds. A Project with many concurrent Tasks can trade freshness for lower local and shared filesystem write pressure:

```bash
qexp project config show progress
qexp project config set progress --interval 60
```

The setting applies to subsequent launches and retries; already-running Attempts keep the interval resolved when they launched. The interval controls write frequency, not a visibility deadline: producer, agent, scan, and filesystem delays can make an update visible later.

Applications outside `qpipeline` can report already-computed numeric metrics with:

```python
import qqtools.qexp.progress as progress

progress.update(stage="train", current=step, metrics={"loss": loss_value})
```

Custom producers can atomically replace the injected `QEXP_PROGRESS_PATH` mailbox using the v3 wire format and honor `QEXP_PROGRESS_INTERVAL_SECONDS`. Progress reports are advisory and do not change training output or control. During a machine-rolling upgrade, upgraded agents and viewers can still read progress from outgoing Attempts; older viewers may omit basic progress from newly launched v3 Attempts until their package is upgraded.

### Viewer Semantics

`qexp show --watch` refreshes a compact terminal-only view every two seconds and rejects `--format`. Finite `logs` and `logs --follow` preserve raw application bytes on stdout; diagnostics and stream boundaries use stderr. Both `show --watch` and `logs --follow` wait for later retries, including when no retry arrives. For scripts that must finish, use `wait TASK_ID` followed by `show TASK_ID` or `logs TASK_ID --attempt NUMBER`.

The refresh interval changes viewer reads, not the application's progress reporting policy. Closing either viewer never stops training. Buffered application output can still appear late, and finite `qexp logs TASK_ID` remains available for a later complete read. The watch frame always includes its canonical Project directory; a direct implicit watch also shows the selection source, whereas an explicitly bound viewer shows Project identity without claiming a caller's source.

## Configuration and CLI Overrides

For one-off runtime config edits, `qpipeline` supports dotted CLI overrides after normal parser handling:

```bash
python entry.py \
  --config configs/train.yaml \
  --task.dataloader.eval_batch_size 32 \
  --task.val_split val_ood \
  --runner.fast_dev_run
```

Configuration follows a standard YAML structure. See [qConfig Reference](../spec/qconfig.md) for details.

## HybridMuon (Built-in Muon + AdamW)

For models dominated by dense 2D linear layers, switch `optim.optimizer` to `hybrid_muon` without changing scheduler or checkpoint configuration:

```yaml
optim:
  loss: mse
  optimizer: hybrid_muon
  optimizer_params:
    lr: 0.001
    weight_decay: 0.01
    ns_dtype: auto       # FP64->FP64, FP32->FP32 on every device; opt into bfloat16 on native-BF16 CUDA
    adamw_lr_scale: 1.0  # desired_aux_lr / master_lr
  scheduler: cosine
  scheduler_params: {T_max: 60000, eta_min: 1.0e-5}
```

### Routing and model hooks

`qpipeline` automatically assigns a trainable parameter to Muon iff `p.ndim == 2 and min(p.shape) >= 8`, it is not owned directly by `nn.Embedding`, `nn.EmbeddingBag`, `nn.LayerNorm`, or `nn.RMSNorm` (preserving weight-tied embeddings), and it is not excluded by model hooks. Narrow readout matrices such as `Linear(256, 1)` or `Linear(256, 3)` automatically stay on AdamW. Declare wider domain-specific matrix exceptions via `no_muon() -> Iterable[str]` or `no_muon_deep() -> Iterable[str]`; weight-decay exemptions stay orthogonal via `no_decay()` / `no_decay_deep()`:

```python
class MyModel(nn.Module):
    def no_muon_deep(self):
        return {"readout.weight", "rbf.centers"}

    def no_decay_deep(self):
        return [name for name, p in self.named_parameters() if p.ndim < 2]
```

### Scaling auxiliary AdamW learning rate

`adamw_lr_scale` equals `desired_aux_lr / master_lr`. If you raise the master `lr` above an AdamW baseline while keeping auxiliary parameters (embeddings, readout heads, norms, biases, scalar scales) at their prior LR, reduce `adamw_lr_scale` proportionally—for example, raising master `lr` from `0.001` to `0.005` with `adamw_lr_scale: 0.2` preserves an auxiliary LR of `0.001`. Note that this multiplier also scales auxiliary decoupled weight decay, and preserves a prior schedule trajectory only when the master schedule (including absolute floors) scales proportionally.

### Standalone Python API and numerical exception contract

```python
import torch
from qqtools.torch.optim import HybridMuon, NonFiniteGradientError

optimizer = HybridMuon(
    [
        {"params": [hidden.weight], "use_muon": True},
        {"params": [head.weight], "use_muon": False},
        {"params": [hidden.bias, head.bias], "use_muon": False, "weight_decay": 0.0},
    ],
    lr=0.001,
    weight_decay=0.01,
)
```

`NonFiniteGradientError(FloatingPointError)` is the sole exception granting the optimizer's pre-write zero-mutation guarantee: when all participating parameters and existing optimizer states are finite while at least one participating gradient is non-finite, `step()` leaves parameters, state keys/tensors, step counters, and group metadata untouched. All other exceptions (`FloatingPointError` for existing parameter/state corruption or post-write arithmetic failures, `ValueError` for contract violations, OOM, etc.) carry no rollback guarantee—discard the session and recover from checkpoint. `qpipeline` remains fail-closed; standalone DDP callers wishing to skip bad-gradient steps must coordinate a global finite check *before* any rank enters `step()`.

`hybrid_muon` and `rmsprop` are also supported in `optim.phases` and arrow-DSL schedules, including in-place `hybrid_muon` `ns_dtype` / `adamw_lr_scale` changes and clean switches to or from `adamw`, `adam`, `sgd`, or `rmsprop` (for `rmsprop`, toggling `momentum` between `0` and `> 0` or toggling `centered` requires `reset_optimizer: true`).

## Schedule-Free AdamW (Built-in `ScheduleFreeAdamW`)

For horizon-agnostic runs where you want to evaluate or fork into a longer budget (e.g., 60K → 120K steps) without choosing a WSD cooldown schedule up front, set `optim.optimizer: schedule_free_adamw` with `scheduler: null` and `ema_params: {ema: false}`:

```yaml
optim:
  loss: mse
  optimizer: schedule_free_adamw
  optimizer_params:
    lr: 0.0025
    warmup_steps: 1000
    weight_decay: 0.0
  scheduler: null
  ema_params:
    ema: false
```

- **Automatic train/eval/checkpoint projection**: `qpipeline` enters training weights $y_t$ once at loop start, projects symmetrically across all DDP ranks to evaluation weights $x_t$ for validation, best/regular/completion saves (holding one shared projection across coincident best and regular saves), and exits normal successful runs (`max_steps`, `max_epochs`, or `early_stop`) at $x_t$ for direct post-fit evaluation or inference.
- **Standalone Python API**: `from qqtools.torch.optim import ScheduleFreeAdamW` exposes explicit `.train()` and `.eval()` mode transitions (starting in eval mode; `step()` requires `.train()` and grants the same pre-write zero-mutation `NonFiniteGradientError` guarantee). Live weights must be dense FP32/FP64 on CPU or CUDA.
- **Restrictions**: `schedule_free_adamw` is root-only (no `optim.phases`, no arrow DSL, no external scheduler/warmup, no qEMA). On failed or interrupted runs (`NaNDetectedError`, `KeyboardInterrupt`), recover from a saved checkpoint rather than assuming live weights are at $x_t$.

## Phased Optimization & Checkpoint Forking

For a 10,000-update run, warm up for 1,000 updates, hold the learning rate for 7,000, then decay to zero over 2,000. Add these settings to your training config.

```yaml
log_dir: ./logs/parent
runner:
  run_mode: step
  max_steps: 10000
  save_interval: 6000
optim:
  optimizer: adamw
  optimizer_params: {lr: 0.001}
  scheduler: "warmup(1k) -> stable() -> cosine(2k)"
```

To start cooldown at step 6,000, fork from that checkpoint. Apply these changes to the parent config, using the actual checkpoint filename. The new budget includes the completed updates, leaving 5,000 stable updates after warmup and 2,000 for cooldown.

```yaml
log_dir: ./logs/cooldown
ckp_file: ./logs/parent/epoch0_step6000.pt
runner:
  resume_mode: fork
  max_steps: 8000
```

For a separate run with an AdamW → SGD switch and independent annealing per stage, use the stage-local arrow DSL under `optim.phases`. Enable EMA from the start when overriding `ema_decay` in a later stage.

```yaml
runner:
  run_mode: step
  max_steps: 160000
optim:
  optimizer: adamw
  optimizer_params: {lr: 0.001, weight_decay: 0.0001}
  ema_params: {ema: true, ema_decay: 0.99}
  phases:
    stage1:
      steps: 120k
      scheduler: "warmup(1k) -> stable() -> cosine(20k, eta_min=1e-5)"
    stage2:
      optimizer: sgd
      optimizer_params: {lr: 0.02, momentum: 0.9}
      ema_decay: 0.999
      scheduler: "stable() -> cosine(10k, eta_min=1e-6)"
```

Stage-local arrow DSL lowers directly to flat leaves (`{stage}_{index}_{verb}`, such as `stage1_0_warmup`, `stage1_1_stable`, `stage1_2_cosine`, `stage2_0_stable`, `stage2_1_cosine`). It produces the same `plan_digest` and supports bidirectional checkpoint `resume` and `fork` with the equivalent flat `optim.phases` mapping. Do not pass `scheduler_params` alongside a stage-local arrow DSL string (even `{}` or `null`). When a stage omits outer `steps` and `until`, an all-explicit inner DSL derives `Fixed(sum(inner))` automatically, while a stage containing `stable()` fills the remaining global budget (at most one unresolved stage globally).

For a standalone loop with the first schedule, use the unified `OptimPlan` / `OptimController` API (or `prepare_scheduler(args, optimizer, batches_per_epoch=0, *, total_steps=None)` when managing a standalone optimizer; `qWarmupScheduler` has been removed in `1.6.0`).

```python
from qqtools.plugins.qpipeline import OptimController, ParamGroupLayout, compile_optim_plan

plan = compile_optim_plan(optim, total_steps=10000)
controller = OptimController.from_fresh(plan, ParamGroupLayout.from_model(model))
```

Call `controller.zero_grad()` before accumulation, then `controller.step()` after backpropagation and `controller.step_once()` (or `controller.after_update(completed_steps=step)`) after each completed update (including EMA). With EMA, pass a `set_ema_decay` callback to `from_fresh`. Read `controller.phase_index` or `controller.phase_name` when tracking the active phase in a standalone loop.

For direct Python composition, the standard 3-line pattern `opt = prepare_optimizer(args, model); sched = prepare_scheduler(args, opt); train_runner(..., optimizer=opt, scheduler=sched, args=args)` adopts declarative `PlanScheduler` runs into the `"plan"` runtime (preserving full `optim.phases`, EMA decay, and bidirectional fork compatibility with pure YAML runs) and runs `PlateauPolicy` or custom PyTorch schedulers under the `"bound"` runtime. For third-party schedulers, bind `scheduler_step_on` explicitly to `"optimizer_step"` or `"valid_end"` (`ReduceLROnPlateau` / `PlateauPolicy` require `"valid_end"`), and set `scheduler_target` to a valid `ScoreTarget` key (or `None` to leave it unspecified). In standalone loops using `PlateauPolicy` with warmup, call `policy.apply_warmup_step(completed_steps)` after each optimizer update and pass `completed_steps=...` to `policy.step(metric, completed_steps=...)`.

In `qpipeline`, tasks that need stage- or phase-aware forward logic or loss switching (for example, `create_graph` toggles during forward or `SmoothL1` during warmup/stable and `L1` during `cooldown`) should opt into the unified read-only `BatchContext` on `batch_forward` and/or `batch_loss`:

```python
import torch.nn as nn
from qqtools.plugins.qpipeline import BatchContext, Stage, qPipeline, qTaskBase


class PhasedLossTask(qTaskBase):
    LOSS_BY_PHASE = {"warmup": "smooth_l1", "stable": "smooth_l1", "cooldown": "l1"}

    def batch_forward(self, model, batch_data, *, ctx: BatchContext):
        # Under eval/infer torch.no_grad(), enter torch.enable_grad() locally if
        # computing input gradients (e.g. forces) with create_graph=(ctx.stage is Stage.TRAIN).
        return {"pred": model(batch_data["x"])}

    def batch_loss(self, out, batch_data, loss_fn, *, ctx: BatchContext):
        phase_name = ctx.optim_phase.name
        loss = loss_fn[self.LOSS_BY_PHASE[phase_name]](out["pred"], batch_data["y"])
        return {"loss": (loss, len(batch_data["y"]))}


class PhasedLossPipeline(qPipeline):
    @staticmethod
    def prepare_loss(args):
        return {"smooth_l1": nn.SmoothL1Loss(), "l1": nn.L1Loss()}
```

`Stage` includes `TRAIN`, `VAL`, `TEST`, and `INFER` (`infer_runner`). Evaluation entry points (`evaluate_runner`, `qPipeline.evaluate_once`, and `RunningAgent.evaluate_loader`) accept only `Stage.VAL` and `Stage.TEST` (normalizing `"val"`/`"test"` strings and rejecting `Stage.TRAIN` and `Stage.INFER` with `ValueError`). Across all evaluation and inference stages (including in-loop `RunningAgent._evaluate_loader`), `BatchContext` masks `epoch`, `global_step`, and `optim_phase` to `None`, while `batch_index` and `total_batches` reflect the rank-local prepared loader (including DDP padded eval forwards, or `None` for unsized standalone loaders).

`BatchContext(*, stage, batch_index, total_batches, epoch=None, global_step=None, optim_phase=None)` is keyword-only and frozen. The keyword parameter `ctx` is reserved for injection on `batch_forward` and `batch_loss`:

- **Opt-in**: explicit `ctx` after the core positional arguments (e.g. `def batch_forward(self, model, batch_data, ctx=None):` or `*, ctx`) opts in and replaces any custom default value with the injected `BatchContext`.
- **Rejected (`ValueError` at initialization)**: conflicting positional-or-keyword `ctx` in a core slot (e.g. `def batch_forward(self, model, ctx):` or `def batch_loss(self, out, batch_data, ctx):`) and keyword-prebound `functools.partial(..., ctx=...)` (including wrapped in `staticmethod`/`classmethod`).
- **Non-opt-in legacy signatures**: positional-only core parameters (e.g. `def batch_forward(self, model, ctx, /):`) and variadic keyword parameters (`**kwargs`, `**meta`, `**ctx`).

Under DDP with `find_unused_parameters=False`, keep `batch_forward(..., *, ctx)` parameter-graph-preserving across ranks (conditional skipping of parameterized branches requires downstream DDP/model handling).

Use explicit leaf-name mappings in `BatchContext` tasks when matching by phase name: top-level shorthand schedules emit `warmup`, `main`, and `hold`; flat `optim.phases` uses the declared phase names; top-level arrow DSL generates `phase_{i}_{verb}`; and stage-local arrow DSL generates `{stage}_{i}_{verb}` (avoid fragile prefix regexes). In all declarative `OptimPlan` runs, `ctx.optim_phase` is populated during `Stage.TRAIN` and masked to `None` during evaluation and inference. For example:

```python
LOSS_BY_PHASE = {
    "stage1_0_warmup": "smooth_l1",
    "stage1_1_stable": "smooth_l1",
    "stage1_2_cosine": "smooth_l1",
    "stage2_0_stable": "l1",
    "stage2_1_cosine": "l1",
}
```

Because `batch_metric` and `post_metrics_to_value` remain phase-independent, tasks using phase-dependent `batch_forward` or `batch_loss` remain responsible for keeping forward outputs and checkpoint/early-stop metrics (such as MAE) comparable across phases. Because `BatchContext` reports the pre-step coordinates directly on each training microbatch (shared by identity when both hooks opt in), phase-aware logic stays aligned across gradient accumulation, mid-epoch resume, and checkpoint fork without task-side hook relays. See [ADR-QPIPELINE-0007](../adr/qpipeline/0007-readonly-task-contexts-and-phase-boundary.md).

In the runner, read `RunningAgent.optimizer` when needed. This read-only property follows optimizer replacements.

**`1.6.0` checkpoint contract (clean break)**: All declarative YAML schedules (`null`/`constant`, `cosine`, `linear`, `one_minus_sqrt`, `expr`, `step`, `multi_step`, arrow DSL, and `optim.phases`) lower through `compile_optim_plan(...)` into one flat immutable `OptimPlan` executed by `OptimController` (with `cosine` and `expr` `T_max` optional, defaulting to remaining post-warmup budget `R = B - W`). Every `1.6.0` checkpoint records top-level `qqtools_version` (`__version__`, provenance/diagnostics only—never hard-blocks compatible patch upgrades), uniform `optim_runtime_kind` (`"plan"` | `"bound"`), single-clock `state`, and flat `optimizer_state_dict`, with `optim_plan_state` (`param_group_names_hash`, `plan`, plus `hybrid_layout_hash` when `hybrid_muon` is used; no internal `version` or duplicate `completed_steps` field) for plan runs. `1.6.0` rejects `<1.6.0` training checkpoints (missing `optim_runtime_kind`) before mutating model or optimizer state. **Operational compatibility & recovery**: explicit owner-approved **L3** clean break for `qpipeline` `1.6.0` training-state checkpoints; supported source versions: `1.6.0+` (structural validation with `qqtools_version` provenance); mixed-version range: homogeneous versions required within a DDP job; normal/recovery path: finish in-flight `1.5.x` training runs on `1.5.6` or initialize fresh `1.6.0` runs from legacy checkpoints via weight-only `init_file`; workload continuity / interruption budget: `qpipeline` training runs drain before upgrading to `1.6.0`, while `qexp` daemon/supervision protocol is unchanged (**L0** unaffected).

The WSD arrow DSL supports five flat verbs (`warmup`, `stable`, `linear`, `cosine`, `one_minus_sqrt`). For custom fixed-budget curves or discrete `step`/`multi_step` schedules inside multi-stage runs, use structured `optim.phases` (e.g. `scheduler: expr` with `expr: "1 / sqrt(1 + 9 * u)"`, zero `eval()`), and inspect the `entry` column in the startup `format_plan_summary()` table for boundary jumps. Standalone top-level `scheduler: expr` (`expr` + optional `T_max`) shares the same safe AST `u in [0, 1]` curve syntax as `optim.phases` `expr` and steps strictly on `optimizer_step`. See the [phase rules](../spec/qconfig.md#phased-optimization) and [fork constraints](../spec/qconfig.md#resume_mode-checkpoint-restore).

## How qEMA copies a model

Models without a reconstruction hook use Python's `copy.deepcopy`. This preserves
settings resolved during construction inside `qt.ctx`. A copy can retain compiled
objects or temporarily duplicate GPU storage before moving to CPU.

If copying fails or the EMA model needs an eager build, implement the optional
zero-argument `clone_structure()` method. For example, if `self.config` contains
all resolved settings and `from_config` accepts a `use_compile` option, add this
method to your model.

```python
def clone_structure(self):
    config = copy.deepcopy(self.config)
    config["use_compile"] = False
    return type(self).from_config(config)
```

Import `copy` in your model module. Return a fresh, uncompiled module with
independent parameters and buffers. Preserve dtypes, internal weight tying,
non-persistent buffers and other settings that affect the forward pass, even
outside the original context. qEMA loads the source state with `strict=True`.
It also checks parameter and buffer names in registration order (native
parameters pair positionally while native buffers synchronize by full
registered name). Keep this order stable. Test both models in evaluation mode
on the same input before the first update. Matching names and shapes alone
cannot establish equivalent behavior.

qEMA uses `clone_structure()` when defined and falls back to `copy.deepcopy`
otherwise. Errors on the selected path stop initialization.

## Higher-Precision EMA Accumulation (`accum_dtype`)

When `ema_decay` is close to `1` (for example `0.999` or `0.9999`) or model
parameters use FP16/BF16, native-dtype EMA updates can stall because
`(1 - decay) * (w - a)` rounds below half an ULP. Opt in to a persistent
higher-precision accumulator without changing evaluation dtypes:

```yaml
optim:
  ema_params:
    ema: true
    ema_decay: 0.999
    device: cpu            # "cpu" (default) | "model"
    accum_dtype: float64   # null (default) | "float32" | "float64"
    auto_offload: false
```

`optim.ema_params` validates strictly: unknown keys are rejected, `ema_decay`
must be a finite number strictly in `(0, 1)` (default `0.99`), `device` accepts
`"cpu"` (default) or `"model"` (mutually exclusive with `auto_offload: true`),
and both `device` and `accum_dtype` are global to the EMA run (not per-phase).
Direct callers can pass `qEMA(model, decay=..., device=..., accum_dtype=torch.float64)`.

**Choosing the EMA memory and speed budget.**
- Leave `device: cpu` and `auto_offload: false` (default) to keep persistent EMA off GPU VRAM and evaluate a separate EMA copy temporarily moved onto the GPU.
- Set `device: model` (with `auto_offload: false`) when GPU VRAM has room for one extra set of weights (`4N` for native FP32, or `12N` with `accum_dtype: float64`) and per-step EMA update latency matters. Each rank keeps a symmetric local EMA shadow on its training device (`local_rank` GPU under DDP), avoiding model-sized D2H copies during updates and running zero-copy independent EMA evaluation without swap collectives. Checkpoints stay bidirectionally compatible between `device: cpu` and `device: model` on `resume` and `fork`.
- If both models do not fit on the GPU during evaluation, keep `device: cpu` and set `auto_offload: true`.
On a single device and under DDP, this backs up training weights and buffers to CPU,
copies the CPU EMA values into their existing storage and restores the training state
after the pass. Training gradients stay on the GPU. Allow extra time for transfers
and enough device memory for the validation batch and any input gradients.

For 500 million FP32 parameters with negligible buffers, budget about 1.86 GiB of
extra host RAM per rank for the backup. Including the CPU shadow, this is about
3.73 GiB per rank with native EMA or 7.45 GiB with a separate FP64 accumulator.

Use this option between completed updates with an eager model and a matching CPU
shadow. The task receives the training module (`ddp.module` under DDP). Keep
`false` if the task expects a qEMA wrapper, needs concurrent access to training
weights or changes module structure. CPU buffers, channels-last weights and transposed
buffers are supported. The swap leaves unregistered attributes and checkpoint extra
state alone. Choose `false` if these can differ between the training and EMA models.
Direct distributed evaluation must select the same path on every rank. Retry a rejected
swap only after all ranks have restored their training values and communication is healthy.
See the [EMA contract](../spec/qconfig.md#ema_params-exponential-moving-average-parameters).

**Upgrading from 1.5.5.** That release can silently disable DDP gradient synchronization
when it moves the model to CPU and back. Set `auto_offload: false` on 1.5.5. After
upgrading all ranks, an existing explicit `true` uses the in-place path. If replicas
already diverged, restart from a synchronized checkpoint before the affected evaluation.

- **Eval & checkpoints**: `ema.module` stays in the source model's parameter
  dtypes and receives eager blocking projections (`copy_()`) after init and each
  update. Checkpoint keys stay unchanged (`module.*` + `n_averaged`).
- **Cross-precision loading**: Lossless widening is allowed (FP16/BF16 →
  FP32/FP64, FP32 → FP64). Narrowing and FP16 ↔ BF16 are rejected before
  mutating state.
- **Compatibility**: Pre-feature readers cannot safely load promoted checkpoints
  (they silently downcast on load).
- **Resource cost** ($N$ FP32 params, per rank): `device: cpu` uses `4N`
  persistent host RAM (native) or `12N` (`accum_dtype: float64`), `4N`/`8N`
  checkpoint payload, and `0` persistent GPU VRAM; `device: model` on GPU uses
  `4N` persistent GPU VRAM (native) or `12N` (`accum_dtype: float64`), `0` eval
  GPU delta, and `0` model-sized D2H update copies.
- **Unsupported in precision mode**: direct external mutation of `ema.module`
  parameters, `ema.half()`/`float()`/`double()`/`bfloat16()`/`type()`/
  `to_empty()`/`to(dtype=...)`/`to("meta")`, `assign=True`, `use_buffers=True`
  with `accum_dtype`, `ema._apply(fn)`, `share_memory()`,
  `set_overwrite_module_params_on_conversion(True)`, and destructive ancestor
  conversions (`parent.to_empty()`, `parent.half()`).
- **Restore scope**: Standard CPU-staged checkpoint restoration does not cover
  out-of-contract custom optimizers holding unassociated GPU tensors or
  storage-shared tensor views across `_move_to_device`.

## Enabling EMA from a non-EMA checkpoint

### Start a new EMA stage from model weights

Use `init_file` (or implement `task.init_train_model(self, model, args)`)
instead of `ckp_file`. `qPipeline.init_for_train()` loads the weights into the
model before constructing `qEMA`, so the EMA copy is automatically seeded from
those weights.

Note that `init_file` loads into the unwrapped logical model using
`torch.load(..., weights_only=True)`, and `task.init_train_model` takes
precedence over `init_file` when implemented. If the source checkpoint was saved
from a DDP-wrapped model (carrying a leading `module.` prefix) or contains
custom pickled objects, strip the DDP wrapper prefix first or load it inside
`task.init_train_model`.

### Preserve optimizer and progress state with an offline conversion

To keep optimizer, scheduler and progress state, add `ema_state_dict` offline before
resuming. [qEMA](../../src/qqtools/plugins/qpipeline/entry_utils/qema.py) wraps the
unwrapped model. Its state contains one `module.<name>` per model parameter or buffer
and a scalar `torch.long` counter named `n_averaged`.

- Set `saved_with_ddp=True` only for a DDP checkpoint. Strip one wrapper prefix when
  constructing EMA keys. Leave `model_state_dict` intact and match the original DDP
  wrapping when you resume.
- Set `n_averaged` to 1 to include the seed in the next average, or 0 to replace it
  with the weights from the first update.
- When switching checkpoint or early-stop targets from `val_metric` to `ema_val_metric`,
  reset the trackers and best-file metadata as shown below. This keeps the new tracker
  from comparing incompatible scores or deleting the previous best file.

Save the converted checkpoint to a separate file so you can recover the original.

```python
import torch

src = "path/to/non_ema_checkpoint.pt"
dst = "path/to/ema_bootstrapped_checkpoint.pt"
saved_with_ddp = False  # Set True if `src` was saved from a DDP-wrapped model
switching_target_to_ema = False  # Set True if changing target to `ema_val_metric`

# Pass weights_only=False on trusted local checkpoints if task_state_dict contains custom objects.
ckp = torch.load(src, map_location="cpu")
model_sd = ckp["model_state_dict"]

if saved_with_ddp and not all(k.startswith("module.") for k in model_sd):
    raise ValueError(
        "saved_with_ddp=True, but model_state_dict has keys without a leading 'module.' prefix."
    )

ema_sd = {}
for key, tensor in model_sd.items():
    logical_key = key[len("module.") :] if saved_with_ddp else key
    ema_sd[f"module.{logical_key}"] = tensor.detach().clone()

# Use 1 to treat the seeded weights as the initial EMA average immediately,
# or 0 to re-copy from the live model on the first optimizer step.
ema_sd["n_averaged"] = torch.tensor(1, dtype=torch.long)
ckp["ema_state_dict"] = ema_sd

if switching_target_to_ema:
    ckp.pop("best_model_state_dict", None)
    ckp.pop("earlystop_state_dict", None)
    if isinstance(ckp.get("state"), dict):
        ckp["state"]["best_epoch"] = 0
        ckp["state"]["best_step"] = 0
        ckp["state"]["best_monitored_key"] = None
        ckp["state"]["best_monitored_metric"] = None
        ckp["state"]["best_model_metrics_snapshot"] = {}
        ckp["state"]["best_ckp_file"] = None

torch.save(ckp, dst)
```

After patching `dst` once, resume normally with `ckp_file: dst` and `ema: true`.
Subsequent checkpoints saved by `CheckpointManager` naturally include
`ema_state_dict`.
