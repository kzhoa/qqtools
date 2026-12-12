"""Equivariant magnetic-component-shared dropout for channel-last tensors ``(..., (lmax + 1)**2, C)``."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .functional import _infer_lmax, scale_by_degree


class Dropout(nn.Module):
    """SO(3)/O(3)-equivariant dropout sharing masks across magnetic components ``m = -l, ..., +l``.

    Samples one independent Bernoulli mask per ``(..., degree, channel)`` entry and broadcasts
    it across all ``2l + 1`` order components of degree ``l`` via ``qnn.functional.scale_by_degree``.
    """

    def __init__(self, p: float = 0.1):
        super().__init__()
        if not (0.0 <= p < 1.0):
            raise ValueError(f"Dropout probability must be in [0, 1), got {p}")
        self.p = float(p)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.p == 0.0:
            return x
        lmax = _infer_lmax(x.shape[-2])
        mask_shape = (*x.shape[:-2], lmax + 1, x.shape[-1])
        mask = F.dropout(torch.ones(mask_shape, dtype=x.dtype, device=x.device), p=self.p, training=True)
        return scale_by_degree(x, mask)

    def extra_repr(self) -> str:
        return f"p={self.p}"


__all__ = ["Dropout"]
