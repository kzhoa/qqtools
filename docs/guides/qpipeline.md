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

    def batch_loss(self, out, batch):
        loss = torch.nn.functional.mse_loss(out["pred"], batch.y)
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

Custom producers can atomically replace the injected `QEXP_PROGRESS_V3_PATH` mailbox using the v3 wire format and honor `QEXP_PROGRESS_INTERVAL_SECONDS`. Progress reports are advisory and do not change training output or control. During a machine-rolling upgrade, upgraded agents and viewers can still read progress from outgoing Attempts; older viewers may omit basic progress from newly launched v3 Attempts until their package is upgraded.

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
