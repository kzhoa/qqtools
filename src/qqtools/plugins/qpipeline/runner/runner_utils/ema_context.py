import itertools
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Optional

import torch
import torch.nn as nn

from ...entry_utils.qema import qEMA
from ...qlogger import qLogger


def _unwrap_model(model: nn.Module) -> nn.Module:
    if isinstance(model, torch.nn.parallel.DistributedDataParallel):
        return model.module
    return model


class EMAOffloadContext:
    """Context manager factory for optional main-model offloading during EMA evaluation."""

    def __init__(
        self,
        main_model: nn.Module,
        ema_model: Optional[qEMA],
        device: torch.device,
        logger: Optional[qLogger] = None,
        auto_offload: bool = True,
    ):
        self.main_model = main_model
        self.ema_model = ema_model
        self.device = device
        self.logger = logger

        self._auto_offload_enabled = auto_offload and self.ema_model is not None

    def _log(self, msg: str) -> None:
        if self.logger is not None:
            self.logger.debug(msg)

    @contextmanager
    def __call__(self, model: nn.Module, use_ema: bool) -> Iterator[nn.Module]:
        if not use_ema or self.ema_model is None:
            yield model
            return

        use_offload = self._auto_offload_enabled and (model is self.main_model)
        offload_target = _unwrap_model(self.main_model)
        is_offloaded = False
        try:
            if use_offload:
                self._log("Offloading model parameters to 'cpu' for EMA evaluation.")
                offload_target.cpu()
                is_offloaded = True
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            has_moved_ema = False
            original_device: Optional[torch.device] = None
            try:
                first_tensor = next(itertools.chain(self.ema_model.parameters(), self.ema_model.buffers()), None)
                original_device = None if first_tensor is None else first_tensor.device
                if original_device is not None and original_device != self.device:
                    self._log(f"Moving EMA model from '{original_device}' to '{self.device}' for evaluation.")
                    self.ema_model.to(self.device)
                    has_moved_ema = True
                yield self.ema_model
            finally:
                if has_moved_ema:
                    self._log(f"Moving EMA model back to '{original_device}' after evaluation.")
                    self.ema_model.to(original_device)
        finally:
            if is_offloaded:
                self._log(f"Restoring model parameters to '{self.device}' after evaluation.")
                offload_target.to(self.device)
