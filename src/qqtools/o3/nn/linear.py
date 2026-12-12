"""Degree-wise equivariant linear layer for channel-last tensors ``(..., (lmax + 1)**2, C)``."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..core.layout import degree_slices


class Linear(nn.Module):
    """Independent channel mixing per spherical-harmonic degree ``l = 0, ..., lmax``.

    Applies ``y_{l, m} = x_{l, m} @ W_l^T + delta_{l, 0} * b`` to channel-last spherical tensors
    of shape ``(..., (lmax + 1)**2, in_channels)``. Bias is applied exclusively to the invariant
    scalar sector ``l = 0`` (``0e`` under O(3)) to preserve equivariance.

    Parameters
    ----------
    in_channels : int
        Input channel width ``C_in`` (uniform across degrees ``0..lmax``).
    out_channels : int
        Output channel width ``C_out`` (uniform across degrees ``0..lmax``).
    lmax : int
        Maximum spherical-harmonic degree (inclusive).
    bias : bool, default=True
        If ``True``, adds a learnable bias of shape ``(out_channels,)`` to the ``l = 0`` sector only.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        lmax: int,
        bias: bool = True,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        if not isinstance(lmax, int) or isinstance(lmax, bool) or lmax < 0:
            raise ValueError(f"Expected nonnegative integer lmax, got {lmax!r}")
        if (
            not isinstance(in_channels, int)
            or isinstance(in_channels, bool)
            or not isinstance(out_channels, int)
            or isinstance(out_channels, bool)
            or in_channels <= 0
            or out_channels <= 0
        ):
            raise ValueError(f"Channels must be positive integers, got in={in_channels!r}, out={out_channels!r}")
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.lmax = lmax
        self.magnetic_dim = (lmax + 1) ** 2

        factory_kwargs = {"device": device, "dtype": dtype}
        self.weight = nn.Parameter(torch.empty((lmax + 1, self.out_channels, self.in_channels), **factory_kwargs))
        if bias:
            self.bias = nn.Parameter(torch.empty(self.out_channels, **factory_kwargs))
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        bound = 1.0 / math.sqrt(self.in_channels)
        with torch.no_grad():
            self.weight.uniform_(-bound, bound)
            if self.bias is not None:
                self.bias.uniform_(-bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim < 2 or x.shape[-2] != self.magnetic_dim or x.shape[-1] != self.in_channels:
            raise ValueError(
                f"Expected input shape (..., {self.magnetic_dim}, {self.in_channels}), got {tuple(x.shape)}"
            )
        slices = degree_slices(self.lmax)
        parts = [
            F.linear(x[..., slices[0], :], self.weight[0], self.bias),
            *[F.linear(x[..., sl, :], self.weight[l]) for l, sl in enumerate(slices[1:], start=1)],
        ]
        return torch.cat(parts, dim=-2)

    def extra_repr(self) -> str:
        return (
            f"in_channels={self.in_channels}, out_channels={self.out_channels}, "
            f"lmax={self.lmax}, bias={self.bias is not None}"
        )


__all__ = ["Linear"]
