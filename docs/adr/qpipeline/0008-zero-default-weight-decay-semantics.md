---
doc_type: adr
adr_id: ADR-QPIPELINE-0008
status: accepted
updated_at: 2026-12-30
---

# ADR-QPIPELINE-0008: Explicit zero default for omitted `weight_decay`

When `optim.optimizer_params.weight_decay` is omitted, `qpipeline` defaults it to `0.0`
across all framework-constructed optimizers—including `AdamW`, deliberately differing
from PyTorch's `torch.optim.AdamW` default (`0.01`). An implicit non-zero decay on one
optimizer violates explicit regularization intent, introduces silent trajectory changes
between standard and phased optimization, and silently bypasses `no_decay()`
parameter-group discovery when an omitted field is treated as zero. Normalizing omitted
`weight_decay` to `0.0` keeps standard mode, phased optimization, `OptimizerParamsConfig`,
and `no_decay()` splitting consistent under one rule; callers injecting a pre-built
PyTorch optimizer into `train_runner()` retain PyTorch's constructor defaults.
