"""Stateless edge-local Wigner-D rotation matrices for SO(2) local-frame convolutions."""

from __future__ import annotations

import torch

from ..core.layout import order_major_index
from ..core.rotations import align_to_y
from ..core.wigner import _wigner_D_blocks


def edge_wigner_D(
    edge_vec: torch.Tensor,
    lmax: int,
    *,
    mmax: int | None = None,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute local-frame Wigner-D transform pair ``(to_local, to_global)`` for edges ``edge_vec``.

    Aligns each edge vector to the ``+y`` polar axis via :func:`qqtools.o3.rotations.align_to_y`
    and reorders local components into order-major layout: ``m = 0`` (degrees ``0..lmax``),
    followed for each ``m = 1..mmax`` by ``+m`` (degrees ``m..lmax``) then ``-m`` (degrees ``m..lmax``).

    Smooth almost everywhere on ``S^2``: the transverse reference gauge switches at
    ``|u_y| = 0.9`` (so ``to_local`` itself has a roll jump there, while SO(2)-equivariant
    downstream operators remain smooth across the switch).

    Parameters
    ----------
    edge_vec : torch.Tensor
        Edge displacement vectors of shape ``(..., 3)``.
    lmax : int
        Maximum spherical-harmonic degree (inclusive).
    mmax : int or None, default=None
        Optional maximum order ``|m| <= mmax`` retained in the local frame.
        Defaults to ``lmax`` (no truncation).
    eps : float, default=1e-8
        Positive zero-length edge threshold below which the rotation falls back to identity.

    Returns
    -------
    to_local : torch.Tensor
        Shape ``(..., M_local, (lmax + 1)**2)`` mapping global degree-major features to local order-major features.
    to_global : torch.Tensor
        Shape ``(..., (lmax + 1)**2, M_local)`` (transpose of ``to_local``) mapping local features back to global.
    """
    if not isinstance(lmax, int) or isinstance(lmax, bool) or lmax < 0:
        raise ValueError(f"Expected nonnegative integer lmax, got {lmax!r}")
    if mmax is not None and (not isinstance(mmax, int) or isinstance(mmax, bool)):
        raise TypeError(f"mmax must be an integer or None, got {mmax!r}")
    mmax_val = lmax if mmax is None else mmax
    if not (0 <= mmax_val <= lmax):
        raise ValueError(f"Expected 0 <= mmax <= lmax, got mmax={mmax_val}, lmax={lmax}")
    if eps <= 0:
        raise ValueError(f"eps must be positive, got {eps}")

    R = align_to_y(edge_vec, eps=eps)

    full_dim = (lmax + 1) ** 2
    W = edge_vec.new_zeros((*edge_vec.shape[:-1], full_dim, full_dim))
    # qq: Shared dual-chart Euler + analytic l=0,1 shortcuts (~1.6x-2.7x faster vs per-degree loop).
    # See `perf/speed/qo3/ab_edge_wigner_d.py` for benchmark details.
    blocks = _wigner_D_blocks(range(lmax + 1), R)
    for l in range(lmax + 1):
        sl = slice(l * l, (l + 1) ** 2)
        W[..., sl, sl] = blocks[l]

    idx = list(order_major_index(lmax, mmax_val))
    to_local = W[..., idx, :].contiguous()
    to_global = to_local.transpose(-1, -2).contiguous()
    return to_local, to_global


__all__ = ["edge_wigner_D"]
