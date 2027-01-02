# qpipeline

qpipeline builds training and evaluation workflows on top of the project's torch
utilities. For configuration fields and optimizer-step semantics, see the
[configuration guide](../../../../docs/spec/qconfig.md).

## Command-line arguments

Load a configuration with `python train.py --config /path/to/config.yml` and
`prepare_cmd_args()`. A `patch` callback can register additional parser arguments:

```python
import argparse

from qqtools.plugins.qpipeline import prepare_cmd_args


def patch(parser: argparse.ArgumentParser):
    parser.add_argument("--file", type=str)
    return parser


args = prepare_cmd_args(patch=patch)
file = args.file
```

Explicit parser arguments, including those registered by `patch`, are consumed
by argparse first. Remaining dotted options such as `--a.b.c value` or
`--a.b.c=value` override the configuration after YAML and explicit arguments are
merged. Dotted overrides have the highest precedence. Flag-only dotted options
are allowed only for boolean-safe targets. Values beginning with `-` must use
`=`, for example `--task.threshold=-0.5`.

```bash
python train.py \
  --config configs/train.yaml \
  --task.dataloader.eval_batch_size 32 \
  --task.val_split val_ood \
  --runner.fast_dev_run
```

## Pipeline initialization and caches

Pass prepared task and model instances, or subclass `qPipeline` and implement
`prepare_task(args)` and `prepare_model(args)`:

```python
from qqtools.plugins.qpipeline import qPipeline


# prepare_model and prepare_task are application-defined functions.
pipe = qPipeline(args, mode="train", task=prepare_task(args), model=prepare_model(args))


class MyPipeline(qPipeline):
    prepare_model = staticmethod(prepare_model)
    prepare_task = staticmethod(prepare_task)


pipe = MyPipeline(args, mode="train")
```

Both preparation methods receive the configuration arguments. The pipeline
places the model on the configured device and invokes `task.to(args.device)`
when the task implements that optional method.

In training mode, a `qTaskBase` subclass may also implement the optional hook
`init_train_model(self, model, args) -> None` for custom model initialization or
non-strict/partial weight loading. `qPipeline.init_for_train()` invokes it after
device placement (passing the unwrapped `nn.Module` under DDP) and before `qEMA`
is constructed, so initialized weights also seed the initial EMA copy. When
implemented, `init_train_model` takes precedence over the default
`args.init_file` loader—if the task needs `args.init_file`, it should read it
inside the hook. If `args.ckp_file` is also set, checkpoint resume in the runner
subsequently overrides the initialized weights. `init_train_model` is not called
during `init_for_test()`.

To persist custom task or run metadata in checkpoints, implement `state_dict()`
(and optionally `load_state_dict()` for resume/fork restoration) on your
`qTaskBase` subclass—`CheckpointManager` saves it under
`checkpoint["task_state_dict"]`—or store model-coupled metadata in the model's
`state_dict()`. `pipe.regist_middleware(callback)` invokes a callback with the
pipeline; it also accepts a list or tuple of callbacks.

### Loading model or EMA weights from checkpoints

Use `load_checkpoint_weights(model, checkpoint, *, weights="model")` to install
either `model_state_dict` (`weights="model"`, default) or projected
`ema_state_dict` (`weights="ema"`) from a qpipeline checkpoint file or
already-loaded read-only mapping directly into an ordinary `nn.Module` (without
constructing a temporary `qEMA` shadow or resuming EMA history):

```python
from qqtools.plugins.qpipeline import load_checkpoint_weights

load_checkpoint_weights(model, "best_epoch4_step200.pt", weights="ema")
```

For standalone CLI evaluation or inference (`--test`), pass `--ckp-weights`
(`model` or `ema`; default `model`):

```bash
python train.py --config configs/eval.yaml --test --ckp best_epoch4_step200.pt --ckp-weights ema
```

- `ckp_weights` is an invocation-time runtime option: it is rejected in YAML
  config files, excluded from written `config.yaml` / `config_ckprecover.yaml`
  snapshots, rejected in training mode, and requires `ckp_file` when explicitly
  specified in test mode.
- `weights="ema"` validates the `qEMA` envelope (`n_averaged` and `module.*`
  keys), strips the `module.` wrapper prefix with rebased `_metadata`, and
  installs persistent model state in place via PyTorch's native
  `load_state_dict(..., strict=True, assign=False)` in the target model's
  parameter dtypes; non-persistent buffers are not serialized by PyTorch and
  retain their destination initialization.
- Once weights are loaded, the model is an ordinary `nn.Module`: standalone
  `evaluate_runner()` and `qPipeline.evaluate_once()` always report results in
  the `"standard"` model slot (`val_metric` / `test_metric`), and
  `load_checkpoint_weights()` composes directly with `evaluate_runner()`,
  `infer_runner()`, weight export (`torch.save(model.state_dict(), ...)`), and
  fresh-training EMA warm-start inside `qTaskBase.init_train_model()`.

## Training logs and metrics

Run termination, evaluation, and epoch completion are distinct events. They may
refer to the same metrics without representing the same boundary.

### Structured metrics JSONL

On rank zero, enabled metrics logging writes `metrics.jsonl` under the runner's
save directory. Each line is an independent `train_batch`, `evaluation`, or
successful `checkpoint_saved` event. `log_granularity` selects evaluation and/or
batch records; evaluation logging is enabled by default. If metrics logging is
disabled, absence of a JSONL record does not prove an evaluation did not occur.

For machine consumption, use the structured `evaluation` records when enabled
rather than scraping display tables. They include `epoch`, `global_step`, and
an `evaluation` tree preserving model, stage, and loader identities and stage
scores (see [Structured multi-loader evaluation](#structured-multi-loader-evaluation)).
CSV metrics logging is no longer supported.

### Readable evaluation and checkpoint output

The current display uses `[Evaluation]` for the control summary and
`[Evaluation Metrics]` for the metric table. The summary includes epoch, step,
learning rate (`n/a` when unavailable), the target, and available best-model
state. A new best includes its delta and a `Checkpoint: best requested` marker.
That marker is a request, not proof that a checkpoint was saved; successful
saves produce a separate `[Checkpoint Saved]` INFO record and, when enabled,
a `checkpoint_saved` JSONL event.

The metric table contains available `train:interval` metrics, stage scores, and
per-loader metrics, including EMA variants. Older `[Eval Summary]` and
`[Eval Summary Table]` examples do not describe the current display.

Periodic evaluation uses `eval_interval` in epochs for `run_mode=epoch` and
completed optimizer updates for `run_mode=step`. Step mode can evaluate several
times within one epoch. Completion actions can also request evaluation at the
final successful boundary; see [training completion actions](#training-completion-actions).
If the runner detects NaN training loss before a selected evaluation, it fails
with `nan_detected` instead of executing that evaluation.

### Epoch result summaries

A committed epoch emits `--- Epoch N Results ---`, a `[train]` line when training
metrics are available, and `[val]` / `[test]` lines with explicit provenance:

| Source | Meaning |
| --- | --- |
| `current_eval` | Evaluation ran at this epoch-end boundary and produced the score |
| `latest_eval_reuse` | The score is cached from an earlier evaluation |
| `missing` | No corresponding score is available; the value is `n/a` |

The distinction concerns the epoch-end boundary, not whether evaluation ran
somewhere earlier in the same epoch. A mid-epoch evaluation can therefore be
followed by an epoch summary marked `latest_eval_reuse`. An epoch summary is
not evidence of a new evaluation.

Evaluation at an epoch-end boundary precedes the epoch result summary. Reaching
`max_steps` mid-epoch can terminate training without an epoch summary. Epoch
numbers are zero-based internal counters; the committed summary identifies the
epoch just completed.

### Run terminal events

The outer `train_runner` boundary classifies managed run termination and emits
one terminal record on that path:

| Status | Reasons |
| --- | --- |
| `finished` | `max_steps`, `max_epochs`, `early_stop` |
| `stopped` | `user_interrupt` |
| `failed` | `oom`, `exception`, `nan_detected`, `logger_failure` |

Readable text has the form `Training <status>: reason=<reason>`. Normal returned
results include `terminal_event` with `status`, `reason`, `text`, `epoch`, and
`step`; when an exception is attached, it includes `exception_type`. The
`early_stopped` result is true only for `early_stop`, not interruption or other
termination reasons. Exception paths may emit the event and then re-raise,
so they do not necessarily return a result dictionary.

The terminal payload does not include the original exception message or
traceback; other error logging can include diagnostic information. A hard
process kill or failure before the managed run boundary does not guarantee a
terminal record. These records describe the training run, not qexp Task/Attempt
authority, and are not terminal events in the metrics JSONL stream.

## Training completion actions

`runner.completion` can request normal final-boundary work when a successful
training conclusion does not match the periodic intervals:

```yaml
runner:
  completion:
    eval: true
    save: true
```

Both values default to `false`. `eval` performs the normal evaluation flow,
including validation listeners and best-model tracking. `save` writes a normal
regular checkpoint, not a weights-only or best-checkpoint export. Actions run
only after a processed boundary that finishes through a limit or early stop;
they do not run after interruption, NaN detection, or an exception.

## Checkpoint progress and training resume

Set `args.ckp_file` (CLI `--ckp` / `--ckp-file`) and call `qPipeline.fit()` to
resume training. Leaving `ckp_file` omitted or `None` starts fresh (except in
`runner.resume_mode: fork`, which always requires an existing file); passing an
empty string, missing path, or directory fails fast with `FileNotFoundError`
(settled as `BoundaryDispatchError` across DDP ranks) before log/recovery files
are written. Checkpoints are published atomically via a same-filesystem staging
file and `os.replace()` before rotating any superseded regular or best file.
The runner restores model, optimizer, scheduler, EMA, runner,
best-tracker, early-stop, and task state when present. The standalone
`qqtools.recover()` utility loads component state; it does not start the
qpipeline training loop or normalize its progress cursor.

The nested checkpoint `state` records consumed progress: `epoch` identifies the
saved epoch and `batch_idx_in_epoch` is the number of consumed batches. For a
seven-batch epoch, a natural epoch-end regular/completion checkpoint contains
`epoch=0, batch_idx_in_epoch=7`, with task `on_epoch_end` changes already saved.
The file is named `epoch0_stepN.pt`, and its checkpoint event uses epoch 0.
The live runner advances its epoch only after the selected save succeeds.
Completion-only saves use this same boundary epoch naming.

Recovery handles the next position before checking run limits, setting the
sampler epoch, or calling `on_epoch_start`. A cursor equal to the loader length
advances the epoch once and resets the cursor to zero; a smaller cursor skips
the consumed batches in the saved epoch. `global_step` is preserved. Negative,
non-integer, or out-of-range cursors fail, as does an empty training loader.
These rules apply in both epoch and step modes; step-mode intervals still count
optimizer updates, including when gradient accumulation is enabled.

Use the same dataset, loader length, batch size, and sampling configuration for
resume. Cursor recovery alone does not reconstruct shuffle/RNG state or
mid-epoch metric accumulators. This contract guarantees progress interpretation
and the saved component state, not bitwise equivalence for arbitrary tasks.

Best checkpoints are saved immediately after validation selects the model.
They restore the validation-time model and other persisted component state.
They may also resume training through `ckp_file`, using the same cursor rule,
but do not contain later epoch-finalization task mutations. Simple tasks can
continue directly. Tasks that require those mutations must reconstruct them
explicitly or use a regular/completion checkpoint. Recovery never replays
validation, scheduler steps, or task epoch-end callbacks.

An epoch explicitly shortened with `LoopDirective(end_epoch=True)` before
loader exhaustion is outside the exact epoch-boundary recovery guarantee for
all checkpoint types. Its cursor is indistinguishable from a mid-epoch save:
recovery continues that epoch from the saved batch, potentially consuming
previously omitted batches and later finalizing the same epoch again. No
special detection or rejection is performed.

In distributed training, rank-local epoch-finalization errors are settled
before regular/completion persistence. Any such failure prevents the save and
epoch advance on all participating ranks. Task mutations are not rolled back;
a failed run must restart from a persisted checkpoint. An already saved best
model remains available.

See [ADR-QPIPELINE-0005](../../../../docs/adr/qpipeline/0005-checkpoint-progress-cursor-semantics.md)
for the checkpoint ordering decision.

## Tasks and metric aggregation

A task connects dataset and model behavior through runner-defined interfaces.
Subclass `qTaskBase`, call its initializer, and prepare `train_loader`,
`val_loader`, and `test_loader`. Validation and test loaders may be `None`, one
DataLoader, or a non-empty `dict[str, DataLoader]` evaluated in insertion order
(mapping keys become loader labels; a single unnamed loader uses `name=None`).

### Structured multi-loader evaluation

Every evaluation API (`RunningAgent.evaluate`, `evaluate_runner`, `qPipeline.evaluate_once`,
and evaluation event contexts `context.evaluation`) returns a structured `EvaluationResult`
tree (`models -> stages -> loaders`, with `LoaderEvaluation.outputs` attached when
`return_outputs=True`) instead of flat metric dictionaries. YAML targets (`train_metric`,
`val_metric`, `test_metric`, `ema_val_metric`, `ema_test_metric`) resolve strictly to
task-derived stage scores via `evaluation.target_value(...)`; raw loader metrics never
drive checkpointing, early stop, or scheduling directly.

```python
def post_metrics_to_value(self, result, *, stage):
    if stage is Stage.VAL:
        return (result["in_domain"]["mae"] + result["ood"]["mae"]) / 2
    if stage is Stage.TEST:
        return result["benchmark"]["mae"]
    return result["loss"]
```

`qPipeline.infer()` and `evaluate_once()` remain single-loader actions: when `task.test_loader`
is a mapping, pass the selected loader explicitly rather than omitting the dataloader argument;
`evaluate_once(stage=Stage.VAL)` always requires an explicit dataloader.
Training-time evaluation (`RunningAgent`) and standalone `evaluate_runner` / `infer_runner`
remain separate execution loops sharing lower-level forward, DDP dedup, and result primitives
rather than a unified `Evaluator` class; training metric windows (`train_avg_bank`,
`interval_avg_bank`, `train_tensor_bank`) remain directly owned by `RunningAgent` (see
[ADR-QPIPELINE-0009](../../../../docs/adr/qpipeline/0009-separate-eval-loops-and-direct-agent-metric-ownership.md)).

Required methods are `batch_forward`, `batch_metric`, `batch_loss`, and
`post_metrics_to_value`:

```python
from collections.abc import Mapping
from typing import Any

from qqtools.plugins.qpipeline import Stage, qTaskBase


class MyTask(qTaskBase):
    def __init__(self, train_loader, val_loader=None, test_loader=None):
        super().__init__()
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader

    def batch_forward(self, model, batch_data):
        # Return the model output mapping for this application's data.
        raise NotImplementedError

    def batch_metric(self, out, batch_data):
        # Return {metric_name: (metric_value, sample_count)}.
        raise NotImplementedError

    def batch_loss(self, out, batch_data, loss_fn):
        # Return {"loss": (loss_value, sample_count)}.
        raise NotImplementedError

    def post_metrics_to_value(self, result: Mapping[str, Any], *, stage: Stage) -> float:
        # This example assumes one unnamed evaluation loader producing "mae".
        if stage in (Stage.VAL, Stage.TEST):
            return result["mae"]
        return result["loss"]
```

### Training loss

Return a differentiable local mean and its effective count in `loss`. The runner uses the
count for both gradient normalization and reporting. With accumulation disabled, a
mapping such as `{"loss": {"a": (a, na), "b": (b, nb)}}` gives each term its own
denominator. The runner calls backward once and reports `loss.a`, `loss.b` and their
sum. Use a graph-connected zero and count zero for missing observations. Remove
task-side DDP scaling. See the [training loss contract](../../../../docs/spec/qconfig.md#training-loss-contract)
and [examples](../../../../docs/guides/qpipeline.md#training-loss-and-counts).

### Metric hook signature

`Stage` is the shared enum with `TRAIN`, `VAL`, `TEST`, and `INFER` values. The
hook receives the stage's metric mapping and returns its task-derived score,
separately from raw loader metrics. Named loaders supply nested mappings; see
[Structured multi-loader evaluation](#structured-multi-loader-evaluation) above.

The framework binds `post_metrics_to_value` by parameter name once during runner
initialization, before training or evaluation. `result` is required; `stage` is
optional. A hook declared as `post_metrics_to_value(self, result)` remains
supported. Rename parameter aliases such as `metrics` to `result`.

When declared, `stage` may be positional-or-keyword or keyword-only and may appear
before or after `result`. The only accepted parameter names are `result` and
`stage`; parameters must be explicit. Unknown names, positional-only parameters,
`*args`, and `**kwargs` are rejected. Runtime calls reuse the bound resolver
without inspecting the signature again.

The public hook contract is `-> float`. For `Stage.TEST`, returning `None` omits
the stage score while retaining raw test metrics.

`evaluate_runner(...)`, `qPipeline.evaluate_once(...)`, and
`RunningAgent.evaluate_loader(...)` accept only `Stage.VAL` and `Stage.TEST`
(default `stage: Stage = Stage.TEST` on `evaluate_runner` and `evaluate_once`).
String values `"val"` and `"test"` are normalized to `Stage` enum members;
`Stage.TRAIN`, `Stage.INFER`, and unknown values raise `ValueError`.
`infer_runner` runs internally with `Stage.INFER`. For example,
`pipeline.evaluate_once(pipeline.task.val_loader, stage=Stage.VAL)` selects
validation semantics; `evaluate_once(stage=Stage.VAL)` raises `ValueError` if
`dataloader` is omitted rather than falling back to `task.test_loader`. These
are single-loader actions: pass a selected loader explicitly when the task's
test loaders are a mapping.

### Read-only batch context

`batch_forward(self, model, batch_data)` and `batch_loss(self, out, batch_data, loss_fn)`
may optionally opt into one unified read-only `BatchContext` by declaring an explicit
`ctx` parameter (keyword-only or positional-or-keyword after the core positional
arguments):

```python
from qqtools.plugins.qpipeline import BatchContext


def batch_forward(self, model, batch_data, *, ctx: BatchContext): ...
def batch_loss(self, out, batch_data, loss_fn, *, ctx: BatchContext): ...
```

`BatchContext(*, stage, batch_index, total_batches, epoch=None, global_step=None, optim_phase=None)`
is a frozen value object shared by identity between `batch_forward` and `batch_loss`
during a training microbatch when both opt in. Training clock and phase fields are
strictly masked to `None` across all evaluation and inference stages (including
in-loop `RunningAgent._evaluate_loader`):

| Field | `Stage.TRAIN` | `Stage.VAL` / `Stage.TEST` | `Stage.INFER` |
| --- | --- | --- | --- |
| `stage` | `Stage.TRAIN` | `Stage.VAL` / `Stage.TEST` | `Stage.INFER` |
| `batch_index` | 0-based index in epoch | 0-based rank-local prepared loader index (includes DDP padded forwards) | Same as eval |
| `total_batches` | Rank-local epoch `len(train_loader)` | Rank-local prepared loader `len`, or `None` if unsized standalone loader | Same as eval |
| `epoch` | 0-based current epoch (`int`) | `None` | `None` |
| `global_step` | Pre-step completed optimizer updates (`int`) | `None` | `None` |
| `optim_phase` | `OptimPhaseInfo(index, name)` for all declarative `OptimPlan` runs (`warmup`/`main`/`hold`, `{stage}`, `phase_{i}_{verb}`, `{stage}_{i}_{verb}`); `None` for metric-driven plateau and Python-injected runtimes | `None` | `None` |

The keyword parameter name `ctx` is reserved for framework injection on `batch_forward`
and `batch_loss`. The runner inspects signatures during initialization (never on the
training hot path):

- **Opt-in**: declaring an explicit `ctx` after the core positional arguments (e.g.
  `def batch_forward(self, model, batch_data, ctx=None):` or `*, ctx`) opts into
  framework injection; any custom default value is replaced by the injected
  `BatchContext`.
- **Rejected (`ValueError` at initialization)**: conflicting positional-or-keyword `ctx`
  in a core slot (e.g. `def batch_forward(self, model, ctx):` or
  `def batch_loss(self, out, batch_data, ctx):`), as well as keyword-prebound
  `functools.partial(..., ctx=...)` (including wrapped in `staticmethod`/`classmethod`).
- **Non-opt-in legacy signatures**: positional-only core parameters (e.g.
  `def batch_forward(self, model, ctx, /):`) and variadic keyword parameters
  (`**kwargs`, `**meta`, `**ctx`).

Tasks that omit `ctx` keep the legacy positional call path with zero context allocation.

- **Input/force gradients**: Evaluation and inference execute under `torch.no_grad()`.
  Tasks that compute input gradients with `create_graph=(ctx.stage is Stage.TRAIN)`
  must locally enter `torch.enable_grad()`.
- **DDP caveat (`find_unused_parameters=False`)**: `batch_forward(..., *, ctx)` is
  intended for parameter-graph-preserving control (noise/masking, teacher-forcing,
  `create_graph` toggles, conditioning). Conditional skipping of parameterized branches
  under DDP requires downstream DDP/model handling.

`BatchContext` carries immutable loop coordinates only—never `RunningState`, `model`,
`optimizer`, or mutable handles—and is intentionally scoped to `batch_forward` and
`batch_loss`. `batch_metric` and `post_metrics_to_value` hook signatures stay
phase-independent, though tasks using phase-dependent `batch_forward` or `batch_loss`
remain responsible for keeping forward outputs and checkpoint/early-stop metrics
comparable across phases. See
[ADR-QPIPELINE-0007](../../../../docs/adr/qpipeline/0007-readonly-task-contexts-and-phase-boundary.md).

Under DDP, opting into `ctx` extends startup agreement to verify identical opt-in
status across `(batch_forward, batch_loss)` and ordered `phase_names` across ranks
without adding training collectives. Because `optim_phase.name` reflects the currently
requested effective plan while `plan_digest` remains name-agnostic across resume,
fork, and WSD DSL/mapping forms, tasks whose behavior depends on phase names should
use structured `optim.phases`, map names explicitly (failing fast on unknown names),
and persist any task-owned policy fingerprint in `task.state_dict()` if strict policy
identity checks on resume are required.

### Batch and task lifecycle

The runner moves batch data to the device, applies `pre_batch_forward`, calls
`batch_forward`, then applies `post_batch_forward`. It collects metrics and,
when training, loss. Aggregated metrics feed `post_metrics_to_value`; resulting
stage scores drive the configured checkpoint, scheduler, and early-stop targets.
Override the pre/post methods when the application needs input or output adaptation.

Supported task lifecycle hooks are declared on `qTaskBase`, listed in
`OPTIONAL_METHODS`, and use fixed typed contexts:

| Hook | Context | Available fields |
| --- | --- | --- |
| `on_epoch_start` | `TaskEpochStartContext` | `epoch`, `global_step`, `total_batches` |
| `on_train_batch_end` | `TaskTrainBoundaryContext` | `epoch`, `global_step`, `batch_index`, `total_batches`, `did_optimizer_step`, `lr`, `batch_metrics` |
| `on_validation_end` | `TaskValidationContext` | `epoch`, `global_step`, `evaluation`, `is_best`, `previous_best`, `lr` |
| `on_epoch_end` | `TaskEpochEndContext` | `completed_epoch`, `global_step`, `epoch_metrics` |
| `on_early_stop` | `StopCommittedFact` | `source`, `message`, `epoch`, `global_step` |

Signatures use `def on_hook(self, ctx: ContextType) -> None` (passed
positionally, so subclasses may choose any parameter name; unlike
`BatchContext` on `batch_forward`/`batch_loss`, which is keyword-bound to
`ctx`). Contexts are frozen typed snapshots with read-only metric mappings.
They do not expose `model`, `optimizer`, the runner, `RunningState`, or a
generic signal (see
[ADR-QPIPELINE-0007](../../../../docs/adr/qpipeline/0007-readonly-task-contexts-and-phase-boundary.md)).
The early-stop hook observes an already-committed stop decision.

Task hooks may observe context and perform task-owned boundary work, but cannot
rewrite the main loop, request checkpoints, or register dynamic events. Methods
outside the declared lifecycle surface are not supported lifecycle hooks.

## Runner extension boundaries

Task lifecycle listeners react within uncommitted boundaries without controlling
training. Observers consume committed facts. `RunnerHooks` provides single-slot
lifecycle capabilities frozen during runner composition. These contracts are
distinct; registration, removal, or replacement is not allowed during a run.

The standard `CheckpointPlugin` occupies `after_validation` and `boundary_cursor`.
It calls `CheckpointManager`, writes `best_ckp_file`,
and projects checkpoint text/JSONL records. `RunningAgent` does not receive
checkpoint paths and has no command handler or checkpoint-saved notification.
DDP validates that all ranks have identical frozen hook plans before training.

## DDP evaluation deduplication

`runner.ddp_eval_dedup` handles DDP eval/infer padding that repeats logical samples
to align per-rank step counts. qPipeline automatically creates an execution view
for a one-step tail mismatch without changing the user's loader. Synthetic
occurrences are removed before gathering metrics and outputs.

This is not general-purpose deduplication. Intentional sampler repetition is not
guaranteed to survive as distinct outputs. With deduplication disabled, mismatched
rank step counts fail before forward. Automatic padding requires an observable
map-style sampler or batch sampler with stable sample identities; unsupported
custom loaders fail diagnostically rather than entering a collective.

## Automatic weight-decay exclusions

When `optim.optimizer_params.weight_decay > 0`, optimizer preparation traverses
the model to discover parameters excluded from weight decay. Implement one of
these methods on an `nn.Module`:

- `no_decay() -> List[str]`: local parameter names; traversal continues into children.
- `no_decay_deep() -> List[str]`: names including dotted descendant paths; traversal
  stops at this module, which owns the declaration for its entire subtree.

```python
from typing import List

from torch import nn


class MyLayerNorm(nn.LayerNorm):
    def no_decay(self) -> List[str]:
        return ["weight", "bias"]
```

For a backbone, `no_decay_deep()` might return `['cls_token', 'pos_embed',
'blocks.0.norm1.weight', 'blocks.0.norm1.bias']`; the list must cover its intended
subtree exclusions. If both methods exist, only `no_decay_deep` applies.

For native optimizers (`adamw`, `adam`, `sgd`), `no_decay` discovery is a no-op
when weight decay is zero or omitted (omitted `weight_decay` defaults to `0.0`
across all framework-constructed optimizers, including `AdamW`, overriding
PyTorch's `0.01` default; see
[ADR-QPIPELINE-0008](../../../../docs/adr/qpipeline/0008-zero-default-weight-decay-semantics.md)).
Frozen parameters are excluded from optimizer groups, and unknown parameter names
warn and are skipped. When exclusions exist, the regular and exempt groups share
other optimizer settings but use configured weight decay and zero respectively.
Without exclusions, a native optimizer retains a single group. By contrast,
`hybrid_muon` always runs both `no_muon` and `no_decay` discovery and preserves
distinct non-empty `(use_muon, decay_exempt)` parameter-group slots (up to four)
even when `weight_decay` is `0.0`, keeping checkpoint layouts stable across decay
changes. `schedule_free_adamw` uses standard `no_decay` discovery, trains at
live weights `y_t`, automatically projects symmetrically across ranks to
evaluation weights `x_t` for validation, checkpoints, and successful post-fit
exit, and is root-only (disallowing `optim.phases`, external schedulers/warmup,
and qEMA).

## Configuration and phased optimization

`$BASE` inherits configuration files (duplicate explicit keys within the same YAML mapping are rejected on qConfig load); `log_dir` selects the logs, checkpoints, and metrics location; `ckp_file` selects a checkpoint (in `1.6.0`, every checkpoint records `qqtools_version`, `optim_runtime_kind`, and `optim_plan_state` for plan runs). See the [configuration specification](../../../../docs/spec/qconfig.md) for supported fields, dtype/EMA settings, and [phased optimization](../../../../docs/spec/qconfig.md#phased-optimization) (unified `OptimPlan` lowering for top-level shorthand, arrow DSL, and `optim.phases`, supporting `adamw`, `adam`, `sgd`, `rmsprop`, and `hybrid_muon`). Applications needing custom batch dtype conversion can perform it in `pre_batch_forward`.
