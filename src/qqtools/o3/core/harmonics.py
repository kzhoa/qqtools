"""Stateless real Cartesian solid harmonics (degrees 0..11) for PyTorch and torch.compile."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal

import torch

from ._polynomials import _eval_solid_harmonics

Scaling = Literal["unit_rms", "orthonormal", "unit_norm"]

_SCALING_HINT = (
    "Expected 'unit_rms' (RMS=1 per component on S^2), "
    "'orthonormal' (L2-orthonormal on S^2), or "
    "'unit_norm' (||Y_l(u)||_2=1 per degree)."
)


def solid_harmonics(
    x: torch.Tensor,
    lmax: int | None = None,
    *,
    degrees: Sequence[int] | None = None,
    scaling: Scaling = "unit_rms",
) -> torch.Tensor:
    """Evaluate real Cartesian solid harmonics on vectors ``x`` of shape ``(..., 3)``.

    Polar axis is ``+y`` with ascending order ``m = -l, ..., +l``
    (so ``l = 1`` aligns directly with Cartesian ``(x, y, z)``).

    Note
    ----
    This function evaluates homogeneous polynomials directly on ``x`` and does not
    normalize input vectors internally. If spherical harmonics on the unit sphere are
    desired, normalize ``x`` beforehand (for example, ``F.normalize(x, dim=-1)`` or
    ``x / (x.norm(dim=-1, keepdim=True) + eps)``).

    Parameters
    ----------
    x : torch.Tensor
        Cartesian vectors of shape ``(..., 3)``.
    lmax : int or None, default=None
        Evaluate all degrees ``0, 1, ..., lmax`` contiguously (shape ``(..., (lmax + 1)**2)``).
        Mutually exclusive with ``degrees``.
    degrees : Sequence[int] or None, default=None
        Evaluate only the requested degrees in order (each in ``0..11``).
        Mutually exclusive with ``lmax``.
    scaling : {"unit_rms", "orthonormal", "unit_norm"}, default="unit_rms"
        Output basis scaling on the unit sphere ``||u|| = 1``:
        - ``"unit_rms"``: ``sqrt(E_u[Y_lm(u)^2]) = 1``.
        - ``"orthonormal"``: ``int_{S^2} Y_lm Y_{l'm'} dOmega = delta_{ll'} delta_{mm'}``.
        - ``"unit_norm"``: ``||Y_l(u)||_2 = 1`` for every degree ``l``.
    """
    if x.shape[-1] != 3:
        raise ValueError(f"Expected Cartesian vectors with last dim 3, got shape {tuple(x.shape)}")
    if scaling not in ("unit_rms", "orthonormal", "unit_norm"):
        raise ValueError(f"Unknown solid_harmonics scaling {scaling!r}. {_SCALING_HINT}")
    if (lmax is None) == (degrees is None):
        raise ValueError("Specify exactly one of 'lmax' or 'degrees'")

    if lmax is not None:
        if not isinstance(lmax, int) or isinstance(lmax, bool) or not 0 <= lmax <= 11:
            raise ValueError(f"Expected integer lmax in [0, 11], got {lmax!r}")
        deg_tuple: tuple[int, ...] = tuple(range(lmax + 1))
        max_deg = lmax
        full_range = True
    else:
        assert degrees is not None
        deg_tuple = tuple(degrees)
        if not deg_tuple or any(not isinstance(d, int) or isinstance(d, bool) or not 0 <= d <= 11 for d in deg_tuple):
            raise ValueError("Expected a nonempty sequence of integer degrees in [0, 11]")
        max_deg = max(deg_tuple)
        full_range = deg_tuple == tuple(range(max_deg + 1))

    sh = _eval_solid_harmonics(max_deg, x[..., 0], x[..., 1], x[..., 2])
    if scaling == "unit_norm":
        return torch.cat([sh[..., d * d : (d + 1) ** 2] / math.sqrt(2 * d + 1) for d in deg_tuple], dim=-1)
    if not full_range:
        sh = torch.cat([sh[..., d * d : (d + 1) ** 2] for d in deg_tuple], dim=-1)
    if scaling == "orthonormal":
        sh = sh / math.sqrt(4.0 * math.pi)
    return sh


__all__ = ["solid_harmonics"]
