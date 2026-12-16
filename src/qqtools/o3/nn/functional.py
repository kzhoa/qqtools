"""Functional equivariant primitives for modern channel-last tensors ``(..., (lmax + 1)**2, C)``."""

from __future__ import annotations

from typing import Literal

import torch

from ..core.layout import degree_slices
from .rotation import edge_wigner_D


def _infer_lmax(magnetic_dim: int) -> int:
    """Infer ``lmax`` from ``(lmax + 1)**2`` without ``math.isqrt`` (Dynamo-safe under ``dynamic=True``)."""
    for l in range(32):
        if (l + 1) * (l + 1) == magnetic_dim:
            return l
    raise ValueError(f"Expected magnetic dimension (lmax + 1)**2 (lmax <= 31), got {magnetic_dim}")


def scale_by_degree(x: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Apply per-degree weights ``(..., lmax + 1, C)`` to spherical features ``(..., (lmax + 1)**2, C)``.

    Each order component ``m in [-l, +l]`` of degree ``l`` is multiplied by ``weights[..., l, :]``,
    preserving SO(3)/O(3) equivariance. Channel dimension supports broadcasting (e.g. ``(..., lmax + 1, 1)``).
    """
    if x.ndim < 2 or weights.ndim < 2:
        raise ValueError(f"Expected tensors with ndim >= 2, got x.ndim={x.ndim}, weights.ndim={weights.ndim}")
    lmax = int(weights.shape[-2]) - 1
    expected_mag = (lmax + 1) * (lmax + 1)
    if lmax < 0 or x.shape[-2] != expected_mag:
        raise ValueError(
            f"Degree mismatch: weights has {weights.shape[-2]} degrees (expected x.shape[-2]={expected_mag}), "
            f"but got x.shape[-2]={x.shape[-2]}"
        )
    parts = [x[..., sl, :] * weights[..., l : l + 1, :] for l, sl in enumerate(degree_slices(lmax))]
    return torch.cat(parts, dim=-2)


def split_by_degree(x: torch.Tensor, dim: int = -2) -> tuple[torch.Tensor, ...]:
    """Split a spherical tensor along magnetic axis ``dim`` of size ``(lmax + 1)**2`` into ``(l=0, l=1, ..., l=lmax)`` views."""
    lmax = _infer_lmax(x.shape[dim])
    sizes = tuple(2 * l + 1 for l in range(lmax + 1))
    return torch.split(x, sizes, dim=dim)


_MIN_EPS = 1e-24


def _degree_magnitude_impl(
    x: torch.Tensor,
    *,
    lmax: int,
    reduction: Literal["l2", "rms"],
    eps: float,
    signed_scalar: bool,
) -> torch.Tensor:
    orig_dtype = x.dtype
    x_work = x.float() if orig_dtype in (torch.float16, torch.bfloat16) else x

    if lmax == 0:
        if signed_scalar:
            return x
        return torch.sqrt(x_work.square() + eps).to(orig_dtype)

    parts = []
    for l, sl in enumerate(degree_slices(lmax)):
        xl = x_work[..., sl, :]
        if l == 0 and signed_scalar:
            parts.append(xl)
        else:
            sq = xl.square().sum(dim=-2, keepdim=True)
            if reduction == "rms":
                sq = sq * (1.0 / (2 * l + 1))
            parts.append(torch.sqrt(sq + eps))
    return torch.cat(parts, dim=-2).to(orig_dtype)


def degree_magnitude(
    x: torch.Tensor,
    *,
    reduction: Literal["l2", "rms"] = "l2",
    eps: float = 1e-6,
    signed_scalar: bool = False,
) -> torch.Tensor:
    """Compute smooth, zero-gradient-safe per-degree invariant magnitudes for ``(..., (lmax + 1)**2, C)`` tensors.

    Returns a tensor of shape ``(..., lmax + 1, C)`` where degree ``l`` is:
    - ``sqrt(sum_m x_{l, m}^2 + eps)`` when ``reduction="l2"``,
    - ``sqrt(mean_m x_{l, m}^2 + eps)`` when ``reduction="rms"``,
    - ``x_{0, 0}`` unchanged for ``l = 0`` when ``signed_scalar=True``.

    Placing ``eps > 0`` inside the square root keeps both first- and second-order derivatives
    strictly finite at ``x_l == 0``. Dynamic ``lmax`` inference supports ``lmax <= 31``;
    for higher degrees, use :class:`qqtools.o3.nn.DegreeMagnitude` with an explicit ``lmax``.
    """
    if x.ndim < 2:
        raise ValueError(f"Expected tensor with ndim >= 2, got ndim={x.ndim}")
    if reduction not in ("l2", "rms"):
        raise ValueError(f"Expected reduction in ('l2', 'rms'), got {reduction!r}")
    if isinstance(eps, bool) or not isinstance(eps, (int, float)) or not (_MIN_EPS <= eps < float("inf")):
        raise ValueError(f"Expected finite eps >= {_MIN_EPS:g}, got {eps!r}")
    if not isinstance(signed_scalar, bool):
        raise ValueError(f"Expected bool signed_scalar, got {signed_scalar!r}")

    lmax = _infer_lmax(x.shape[-2])
    return _degree_magnitude_impl(x, lmax=lmax, reduction=reduction, eps=eps, signed_scalar=signed_scalar)


__all__ = ["scale_by_degree", "split_by_degree", "degree_magnitude", "edge_wigner_D"]
