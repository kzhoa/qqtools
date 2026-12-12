"""Layout helpers for channel-last spherical tensors ``(..., M, C)``.

Supports degree-major (contiguous ``l = 0..lmax`` with ``m = -l..+l``) and
order-major (grouped by ``m = 0``, then ``+m`` / ``-m`` for ``m = 1..mmax``)
orderings, plus azimuthal order truncation ``|m| <= mmax``.
"""

from __future__ import annotations

import math

import torch


def degree_slices(lmax: int) -> tuple[slice, ...]:
    """Contiguous slices on the harmonic axis ``dim=-2`` for degrees ``0..lmax``."""
    if not isinstance(lmax, int) or isinstance(lmax, bool) or lmax < 0:
        raise ValueError(f"Expected nonnegative integer lmax, got {lmax!r}")
    return tuple(slice(l * l, (l + 1) ** 2) for l in range(lmax + 1))


def order_truncation_index(lmax: int, mmax: int) -> tuple[int, ...]:
    """Indices into ``0..(lmax + 1)**2 - 1`` selecting components with ``|m| <= mmax`` in degree-major order."""
    if not isinstance(lmax, int) or isinstance(lmax, bool) or lmax < 0:
        raise ValueError(f"Expected nonnegative integer lmax, got {lmax!r}")
    if not isinstance(mmax, int) or isinstance(mmax, bool) or not (0 <= mmax <= lmax):
        raise ValueError(f"Expected integer 0 <= mmax <= lmax, got mmax={mmax!r}, lmax={lmax!r}")
    idx: list[int] = []
    for l in range(lmax + 1):
        base = l * l
        m_lim = min(l, mmax)
        for m in range(-m_lim, m_lim + 1):
            idx.append(base + l + m)
    return tuple(idx)


def order_major_index(lmax: int, mmax: int | None = None) -> tuple[int, ...]:
    """Indices into ``0..(lmax + 1)**2 - 1`` reordering components into order-major layout.

    Order-major layout lists ``m = 0`` (degrees ``0..lmax``), followed for each
    ``m = 1..mmax`` by ``+m`` (degrees ``m..lmax``) and ``-m`` (degrees ``m..lmax``).
    """
    if not isinstance(lmax, int) or isinstance(lmax, bool) or lmax < 0:
        raise ValueError(f"Expected nonnegative integer lmax, got {lmax!r}")
    mmax_val = lmax if mmax is None else mmax
    if not isinstance(mmax_val, int) or isinstance(mmax_val, bool) or not (0 <= mmax_val <= lmax):
        raise ValueError(f"Expected integer 0 <= mmax <= lmax, got mmax={mmax!r}, lmax={lmax!r}")
    idx: list[int] = []
    for l in range(lmax + 1):
        idx.append(l * l + l)
    for m in range(1, mmax_val + 1):
        for l in range(m, lmax + 1):
            idx.append(l * l + l + m)
        for l in range(m, lmax + 1):
            idx.append(l * l + l - m)
    return tuple(idx)


def order_rescale_factors(
    lmax: int,
    mmax: int,
    *,
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Per-component rescale factor ``sqrt((2l + 1) / (2*mmax + 1))`` for truncated degrees ``l > mmax``.

    Returned tensor has length ``(lmax + 1)**2`` in degree-major order.
    """
    if not isinstance(lmax, int) or isinstance(lmax, bool) or lmax < 0:
        raise ValueError(f"Expected nonnegative integer lmax, got {lmax!r}")
    if not isinstance(mmax, int) or isinstance(mmax, bool) or not (0 <= mmax <= lmax):
        raise ValueError(f"Expected integer 0 <= mmax <= lmax, got mmax={mmax!r}, lmax={lmax!r}")
    target_dtype = torch.get_default_dtype() if dtype is None else dtype
    factors = torch.ones((lmax + 1) ** 2, dtype=target_dtype, device=device)
    if mmax < lmax:
        for l in range(mmax + 1, lmax + 1):
            factors[l * l : (l + 1) ** 2] = math.sqrt((2 * l + 1) / (2 * mmax + 1))
    return factors


__all__ = [
    "degree_slices",
    "order_truncation_index",
    "order_major_index",
    "order_rescale_factors",
]
