"""Functional equivariant primitives for modern channel-last tensors ``(..., (lmax + 1)**2, C)``."""

from __future__ import annotations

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


__all__ = ["scale_by_degree", "split_by_degree", "edge_wigner_D"]
