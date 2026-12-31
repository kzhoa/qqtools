from __future__ import annotations

import inspect
from typing import TYPE_CHECKING, Any, Optional

import torch
from torch.utils.data import DataLoader

import qqtools as qt

from .types import RunMode

if TYPE_CHECKING:
    import torch.nn as nn

    from ...types import BatchContext

_DATALOADER_INIT_PARAMS = frozenset(inspect.signature(DataLoader.__init__).parameters)


def _loader_runtime_kwargs(loader: DataLoader, *, include_in_order: bool = True) -> dict[str, Any]:
    """Extract version-safe PyTorch DataLoader runtime kwargs for derived loaders."""
    kwargs: dict[str, Any] = {
        "num_workers": loader.num_workers,
        "pin_memory": loader.pin_memory,
        "timeout": loader.timeout,
        "worker_init_fn": loader.worker_init_fn,
        "multiprocessing_context": loader.multiprocessing_context,
        "generator": loader.generator,
        "prefetch_factor": loader.prefetch_factor if loader.num_workers > 0 else None,
    }
    if "pin_memory_device" in _DATALOADER_INIT_PARAMS and hasattr(loader, "pin_memory_device"):
        kwargs["pin_memory_device"] = loader.pin_memory_device
    if include_in_order and "in_order" in _DATALOADER_INIT_PARAMS and hasattr(loader, "in_order"):
        kwargs["in_order"] = loader.in_order
    return kwargs


def move_batch_to_device(batch_data, device: torch.device):
    """Move batch data to device, handling various data structures."""
    if batch_data is None:
        return batch_data

    if hasattr(batch_data, "to"):
        return batch_data.to(device)
    if isinstance(batch_data, dict):
        return qt.qDict({k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch_data.items()})
    if isinstance(batch_data, (tuple, list)):
        return type(batch_data)(v.to(device) if isinstance(v, torch.Tensor) else v for v in batch_data)
    return batch_data


def _getattr_or_default(obj: Any, key: str, default: Any = None) -> Any:
    """Get attribute value and fallback when missing or None."""
    value = getattr(obj, key, None)
    if value is not None:
        return value
    return default() if callable(default) else default


def _is_periodic_trigger(
    run_mode: RunMode,
    interval: Optional[int],
    global_step: int,
    epoch: int,
    is_epoch_end: bool,
) -> bool:
    """Check if a periodic event should fire for current train state."""
    if interval is None or interval <= 0:
        return False

    if run_mode == RunMode.STEP:
        return global_step > 0 and global_step % interval == 0

    return is_epoch_end and (epoch + 1) % interval == 0


def forward_batch(task: Any, model: nn.Module, batch_data: Any, ctx: BatchContext | None = None) -> tuple[Any, Any]:
    """Run task pre_batch_forward, batch_forward (with optional ctx), and post_batch_forward."""
    batch_data = task.pre_batch_forward(batch_data)
    out = task.batch_forward(model, batch_data) if ctx is None else task.batch_forward(model, batch_data, ctx=ctx)
    return task.post_batch_forward(out, batch_data), batch_data
