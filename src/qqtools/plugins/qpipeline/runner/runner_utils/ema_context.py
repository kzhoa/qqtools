import itertools
from collections.abc import Iterator
from contextlib import contextmanager

import torch
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel

from ...entry_utils.no_decay import unwrap_logical_model
from ...entry_utils.qema import normalize_concrete_device, qEMA
from ...qlogger import qLogger


def _topological_modules(model: nn.Module) -> list[nn.Module]:
    order: list[nn.Module] = []
    visited: set[int] = set()
    stack: list[tuple[nn.Module, bool]] = [(model, False)]
    while stack:
        module, expanded = stack.pop()
        if expanded:
            order.append(module)
            continue
        module_id = id(module)
        if module_id in visited:
            continue
        visited.add(module_id)
        stack.append((module, True))
        for child in reversed(list(module.children())):
            if id(child) not in visited:
                stack.append((child, False))
    order.reverse()
    return order


@contextmanager
def preserve_module_modes(model: nn.Module) -> Iterator[None]:
    """Restore each submodule's training mode after evaluation, even on error."""
    modes = [(module, module.training) for module in _topological_modules(model)]
    try:
        yield
    finally:
        for module, training in modes:
            if module.training != training:
                module.train(training)


def _unsupported(reason: str) -> ValueError:
    return ValueError(f"Cannot evaluate EMA in place: {reason}. Use auto_offload=False.")


def _non_overlapping(tensor: torch.Tensor) -> bool:
    """Prove that each stride steps beyond the span of the faster dimensions."""
    if tensor.is_contiguous() or tensor.numel() == 0:
        return True
    span = 1
    for stride, size in sorted(zip(tensor.stride(), tensor.shape)):
        if size > 1:
            if stride < span:
                return False
            span += (size - 1) * stride
    return True


def _swap_pairs(target: nn.Module, shadow: nn.Module, device: torch.device) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Match registered state by name and alias group, including non-persistent buffers."""
    device = normalize_concrete_device(device)
    storage_ranges = {}
    pairs = []
    for collection, live_tensors, shadow_tensors in (
        ("parameters", target.named_parameters, shadow.named_parameters),
        ("buffers", target.named_buffers, shadow.named_buffers),
    ):
        live = dict(live_tensors(remove_duplicate=False))
        projected = dict(shadow_tensors(remove_duplicate=False))
        if live.keys() != projected.keys():
            raise _unsupported(f"{collection} mismatch at {sorted(live.keys() ^ projected.keys())!r}")

        live_names = {}
        shadow_names = {}
        for name, dst in live.items():
            src = projected[name]
            canonical = live_names.setdefault(id(dst), name)
            if shadow_names.setdefault(id(src), name) != canonical:
                raise _unsupported(f"inconsistent weight tying at {name!r}")
            if canonical != name:
                continue
            host_buffer = collection == "buffers" and dst.device.type == "cpu"
            if src.device.type != "cpu" or dst.is_meta or (dst.device != device and not host_buffer):
                raise _unsupported(f"unexpected devices for {name!r}: training={dst.device}, EMA={src.device}")
            if dst.shape != src.shape or dst.dtype != src.dtype:
                raise _unsupported(f"shape or dtype mismatch at {name!r}")
            for tensor in (dst, src):
                if (
                    type(tensor) not in (torch.Tensor, nn.Parameter)
                    or tensor.is_quantized
                    or tensor.layout != torch.strided
                    or not _non_overlapping(tensor)
                ):
                    raise _unsupported(f"expected a non-overlapping strided tensor at {name!r}")
                if tensor.numel():
                    storage = tensor.untyped_storage()
                    start = storage.data_ptr()
                    storage_ranges.setdefault(tensor.device, []).append((start, start + storage.nbytes(), name))
            pairs.append((dst, src))
    # External buffers can overlap even when their storage base addresses differ.
    for ranges in storage_ranges.values():
        ranges.sort()
        for (_, end, left), (start, _, right) in itertools.pairwise(ranges):
            if start < end:
                raise _unsupported(f"shared storage at {left!r} and {right!r}")
    return pairs


def _bindings(model: nn.Module) -> dict[tuple[str, str], tuple]:
    """An in-place restore cannot repair a forward that replaced a registered tensor."""
    return {
        (kind, name): (id(t), t.device, t.data_ptr(), t.shape, t.dtype, t.stride())
        for kind, named in (("parameter", model.named_parameters), ("buffer", model.named_buffers))
        for name, t in named(remove_duplicate=False)
    }


class EMAOffloadContext:
    """Select the independent EMA copy or temporarily install its values in the training model."""

    def __init__(
        self,
        main_model: nn.Module,
        ema_model: qEMA | None,
        device: torch.device,
        logger: qLogger | None = None,
        auto_offload: bool = False,
    ):
        self.main_model = main_model
        self.ema_model = ema_model
        self.device = device
        self.logger = logger
        self._auto_offload_enabled = auto_offload and ema_model is not None
        self._active = False
        self._poisoned = False

    def invalidate(self) -> None:
        """Local or peer restoration failed, so the training state is no longer trustworthy."""
        self._poisoned = True

    def check_ready(self) -> None:
        if self._poisoned:
            raise RuntimeError("EMA restoration failed. Restart from a safe checkpoint.")
        if self._active:
            raise RuntimeError("Cannot start training or evaluation during an in-place EMA evaluation")

    def uses_swap(self, model: nn.Module, use_ema: bool) -> bool:
        return self._auto_offload_enabled and use_ema and model is self.main_model

    @contextmanager
    def _swap(self, shadow: nn.Module) -> Iterator[nn.Module]:
        target = self.main_model
        if isinstance(target, DistributedDataParallel):
            target = target.module
        modes = []
        for name, module in target.named_modules():
            if unwrap_logical_model(module) is not module or getattr(module, "_compiled_call_impl", None) is not None:
                raise _unsupported(f"nested DDP or compiled module at {name!r}")
            modes.append((module, module.training))
        pairs = _swap_pairs(target, shadow, torch.device(self.device))
        bindings = _bindings(target)
        backups = [dst.detach().to("cpu", copy=True) for dst, _ in pairs]

        @torch.no_grad()
        def restore() -> None:
            try:
                for (dst, _), backup in zip(pairs, backups, strict=True):
                    dst.copy_(backup)
            finally:
                for module, training in modes:
                    module.training = training
            if _bindings(target) != bindings:
                raise RuntimeError("Training tensor bindings changed during EMA evaluation")

        self._active = True
        try:
            # Protect even the first copy. Device conversions can disconnect DDP's reducer.
            with torch.no_grad():
                for dst, src in pairs:
                    dst.copy_(src)
            yield target
        finally:
            try:
                restore()
            except BaseException:
                self.invalidate()
                raise
            finally:
                backups.clear()
                self._active = False

    @contextmanager
    def __call__(self, model: nn.Module, use_ema: bool) -> Iterator[nn.Module]:
        self.check_ready()
        if not use_ema or self.ema_model is None:
            yield model
            return

        if self.uses_swap(model, use_ema):
            with self._swap(self.ema_model.module) as active:
                yield active
            return

        target_device = normalize_concrete_device(self.device)
        proj = getattr(self.ema_model, "module", self.ema_model)
        param_devices = {p.device for p in proj.parameters()}
        buffer_devices = {b.device for b in proj.buffers()}
        all_devices = param_devices | buffer_devices
        if not all_devices:
            yield self.ema_model
            return
        if all_devices == {target_device} or (
            param_devices == {target_device} and buffer_devices <= {target_device, torch.device("cpu")}
        ):
            yield self.ema_model
            return
        if len(all_devices) > 1:
            raise ValueError(
                f"Cannot move mixed-device EMA model ({sorted(str(d) for d in all_devices)}) "
                f"to '{target_device}' for evaluation."
            )

        original_device = next(iter(all_devices))
        if self.logger is not None:
            self.logger.debug(f"Moving EMA model from '{original_device}' to '{target_device}' for evaluation.")
        self.ema_model.to(target_device)
        try:
            yield self.ema_model
        finally:
            self.ema_model.to(original_device)
            if self.logger is not None:
                self.logger.debug(f"Moved EMA model back to '{original_device}' after evaluation.")
