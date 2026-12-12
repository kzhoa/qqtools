"""Equiangular S^2 spherical-harmonic transform primitives (pure functional, zero nn.Module)."""

from __future__ import annotations

import math
from typing import Literal

import torch

from .harmonics import solid_harmonics
from .layout import order_truncation_index
from .rotations import yx_to_vector

GridScaling = Literal["orthonormal", "degree_balanced", "component_balanced"]

_GRID_SCALING_HINT = (
    "Expected 'orthonormal' (standard SHT), "
    "'degree_balanced' (equal expected power per degree), or "
    "'component_balanced' (common sqrt(4*pi/(lmax+1)) multiplier across degrees)."
)


def transform_matrices(
    lmax: int,
    resolution: tuple[int, int],
    *,
    mmax: int | None = None,
    scaling: GridScaling = "orthonormal",
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return synthesis and quadrature analysis matrices shaped ``(n_beta, n_alpha, M)``.

    ``M = (lmax + 1)**2`` when ``mmax`` is ``None`` or ``lmax``, and the retained
    degree-major subspace size ``sum_{l=0}^{lmax} (2 * min(l, mmax) + 1)`` when
    ``mmax < lmax`` (with no hidden rescaling).

    Parameters
    ----------
    lmax : int
        Maximum spherical-harmonic degree.
    resolution : tuple[int, int]
        ``(n_beta, n_alpha)`` equiangular grid resolution with even ``n_beta >= 2 * (lmax + 1)``
        and ``n_alpha >= 2 * mmax + 1``.
    mmax : int or None, default=None
        Optional maximum azimuthal order ``|m| <= mmax`` retained in the transform.
        Defaults to ``lmax`` (full bandwidth).
    scaling : {"orthonormal", "degree_balanced", "component_balanced"}, default="orthonormal"
        Grid synthesis/analysis scaling convention (distinct from pointwise ``solid_harmonics`` scaling):
        - ``"orthonormal"``: standard SHT with synthesis factor ``1``.
        - ``"degree_balanced"``: synthesis factor ``sqrt(4*pi / ((lmax + 1) * (2l + 1)))``.
        - ``"component_balanced"``: synthesis factor ``sqrt(4*pi / (lmax + 1))``.
    """
    if not isinstance(lmax, int) or isinstance(lmax, bool) or lmax < 0:
        raise ValueError(f"Expected nonnegative integer lmax, got {lmax!r}")
    mmax_val = lmax if mmax is None else mmax
    if not isinstance(mmax_val, int) or isinstance(mmax_val, bool) or not (0 <= mmax_val <= lmax):
        raise ValueError(f"Expected integer 0 <= mmax <= lmax, got mmax={mmax!r}, lmax={lmax!r}")

    n_beta, n_alpha = resolution
    if n_beta % 2 or n_beta <= 0 or n_alpha <= 0:
        raise ValueError("S^2 grid requires an even positive n_beta and positive n_alpha")
    if lmax + 1 > n_beta // 2:
        raise ValueError(f"n_beta must be at least 2 * (lmax + 1) ({2 * (lmax + 1)}), got {n_beta}")
    if n_alpha < 2 * mmax_val + 1:
        raise ValueError(f"n_alpha must be at least 2 * mmax + 1 ({2 * mmax_val + 1}), got {n_alpha}")

    dtype = dtype or torch.get_default_dtype()
    beta = (torch.arange(n_beta, dtype=dtype, device=device) + 0.5) / n_beta * math.pi
    alpha = torch.arange(n_alpha, dtype=dtype, device=device) / n_alpha * (2.0 * math.pi)
    points = yx_to_vector(alpha[None, :], beta[:, None])
    Y = solid_harmonics(points, lmax, scaling="orthonormal")

    # Clenshaw-Curtis / Driscoll-Healy midpoint quadrature on beta, uniform on alpha
    odd = 2 * torch.arange(n_beta // 2, dtype=dtype, device=device) + 1
    weights = (torch.sin(beta[:, None] * odd) / odd).sum(dim=1) * beta.sin()
    weights = weights * (2.0 / (n_beta * n_alpha))

    if scaling == "orthonormal":
        synth, analy = Y, Y * (4.0 * math.pi * weights[:, None, None])
    elif scaling in ("degree_balanced", "component_balanced"):
        synthesis = points.new_full((lmax + 1,), math.sqrt(4.0 * math.pi / (lmax + 1)))
        if scaling == "degree_balanced":
            synthesis = synthesis / (2 * torch.arange(lmax + 1, device=device) + 1).to(dtype).sqrt()
        analysis = 4.0 * math.pi / synthesis
        degrees = torch.arange(lmax + 1, device=device)
        index = degrees.repeat_interleave(2 * degrees + 1, output_size=(lmax + 1) ** 2)
        synth, analy = Y * synthesis[index], Y * analysis[index] * weights[:, None, None]
    else:
        raise ValueError(f"Unknown s2grid scaling {scaling!r}. {_GRID_SCALING_HINT}")

    if mmax_val < lmax:
        idx = list(order_truncation_index(lmax, mmax_val))
        synth = synth[:, :, idx].contiguous()
        analy = analy[:, :, idx].contiguous()
    return synth, analy


def to_grid(coeffs: torch.Tensor, synthesis: torch.Tensor) -> torch.Tensor:
    """Transform spherical-harmonic coefficients ``(..., M, C)`` to S^2 grid ``(..., n_beta, n_alpha, C)``."""
    return torch.einsum("bai,...ic->...bac", synthesis, coeffs)


def from_grid(values: torch.Tensor, analysis: torch.Tensor) -> torch.Tensor:
    """Transform S^2 grid values ``(..., n_beta, n_alpha, C)`` to coefficients ``(..., M, C)``."""
    return torch.einsum("bai,...bac->...ic", analysis, values)


__all__ = ["transform_matrices", "to_grid", "from_grid"]
