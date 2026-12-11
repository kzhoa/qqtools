---
doc_type: adr
adr_id: ADR-QPIPELINE-0006
status: accepted
updated_at: 2026-12-11
archived_at:
supersedes: []
superseded_by:
---

# ADR-QPIPELINE-0006: Strict EMA Checkpoint Resume and Official Manual Checkpoint Migration Pattern

- Status: Accepted
- Date: 2026-12-11
- Owners: qpipeline maintainers

## Context

`qpipeline` separates training weight initialization (`init_file` /
`task.init_train_model`) from exact interrupted-training resume (`ckp_file`).
When EMA is enabled (`optim.ema_params.ema: true`),
[qPipeline.init_for_train](../../../src/qqtools/plugins/qpipeline/qpipeline.py)
constructs `qEMA` from the freshly initialized model before
[CheckpointManager.load](../../../src/qqtools/plugins/qpipeline/runner/runner_utils/ckp_manager.py)
runs.

Previously, `CheckpointManager.load()` silently skipped restoring `ema_model`
when `ema_state_dict` was missing from the checkpoint, leaving `ema_model` at
unrestored step-0 weights while the main model restored to epoch `N`.

Two runtime feature directions were evaluated to support "training without EMA
first, then enabling EMA later":

1. Planned delayed EMA scheduling (`start_epoch` / `start_step` in `qConfig`
   plus runner update/evaluation gating and monotonic resume logic).
2. Runtime opt-in fallback in `CheckpointManager.load()` to seed `qEMA` from
   `model_state_dict` when `ema_state_dict` is absent.

Both options introduce disproportionate permanent configuration and
state-machine complexity for a rare cross-mode workflow, and runtime fallback
also interacts hazardously with persisted control state (`earlystop_state_dict`,
`best_model_state_dict`, and `state.best_*` fields when switching monitored
targets to `ema_val_metric`).

## Decision

1. **Enforce fail-fast strictness in `CheckpointManager.load()`:**
   When `ema_model is not None`, `checkpoint.get("ema_state_dict")` must be
   present and non-null. Otherwise, `CheckpointManager.load()` raises
   `ValueError` before mutating model, optimizer, scheduler, or runner state.
2. **Do not add delayed-EMA or non-EMA-resume runtime features:**
   `qpipeline` does not add `optim.ema_params.start_epoch`,
   `optim.ema_params.start_step`, or runtime missing-EMA fallback options to
   `qConfig`, `CheckpointManager`, or `RunningAgent`.

## Officially Recommended User Patterns

### Pattern 1: Start a new EMA stage without preserving old optimizer state (preferred)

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

### Pattern 2: Resume a non-EMA `ckp_file` with `ema: true` via offline checkpoint patching

When a user genuinely needs to enable EMA on an existing non-EMA checkpoint
while keeping optimizer, scheduler, and progress cursor state, the official
pattern is to manually patch the `.pt` checkpoint file offline once before
resuming, writing the exact `ema_state_dict` structure expected by
[qEMA](../../../src/qqtools/plugins/qpipeline/entry_utils/qema.py):

- `qEMA` always wraps the **unwrapped** logical model, so `ema_state_dict`
  must contain:
  - `module.<param_or_buffer_name>` for every entry of the unwrapped model
    `state_dict` (do not retain an extra DDP wrapper `module.` prefix);
  - `n_averaged`: a scalar `torch.long` tensor. Use `torch.tensor(1, dtype=torch.long)`
    to treat the seeded weights as sample 1 and begin `lerp_` averaging
    immediately on the next optimizer step (or `torch.tensor(0, dtype=torch.long)`
    to overwrite `ema_model` with the post-step model on the first update).
- **DDP wrapper prefix:** `CheckpointManager.save()` stores `model.state_dict()`
  directly. Checkpoints saved from a DDP-wrapped model carry a leading
  `module.` wrapper prefix; checkpoints saved from a non-DDP model do not.
  When `saved_with_ddp=True`, strip only the single leading DDP wrapper prefix
  `"module."` before prepending `qEMA`'s `"module."` prefix. Patching only adds
  `ema_state_dict`; `model_state_dict` itself must still match the target run's
  DDP wrapping (single-GPU vs DDP) when loaded by `CheckpointManager.load()`.
- **Monitored target changes:** If the resumed run switches
  `runner.checkpoint.target` or `runner.early_stop.target` from `val_metric` to
  `ema_val_metric`, remove `best_model_state_dict` and `earlystop_state_dict`
  and reset the `best_*` metadata fields inside `ckp["state"]` so tracker
  target keys do not conflict on load and checkpoint rotation does not delete
  the previous pre-EMA best file.

Example offline migration script:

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

## Consequences

- `ckp_file` keeps a single, unambiguous exact-resume contract with fail-fast
  protection against silent EMA corruption.
- `qConfig`, `qConfigGen`, `RunningAgent`, and `CheckpointManager` avoid
  permanent schema and state-machine complexity for a rare cross-mode edge case.
- Users who need mid-run EMA enablement on a non-EMA checkpoint have a
  clear, documented, framework-independent migration path.

## Related Documents

- [ADR-QPIPELINE-0005](0005-checkpoint-progress-cursor-semantics.md)
- [qpipeline README](../../../src/qqtools/plugins/qpipeline/readme.md)
