"""Buffer-backed equiangular S^2 spherical-harmonic transform module for channel-last tensors."""

from __future__ import annotations

from typing import Literal

import torch

from ..core import s2grid
from ..core.layout import order_rescale_factors, order_truncation_index

GridRescale = Literal["none", "reciprocal", "symmetric"]


def _check_int(value: int, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an integer, got {value!r}")
    return value


class S2Grid(torch.nn.Module):
    """Buffer-backed equiangular S^2 transform for channel-last tensors ``(..., M, C)``.

    Delegates quadrature math to ``qo3.s2grid`` while owning non-persistent synthesis/analysis
    buffers (computed in FP64 before casting to ``dtype``) and optional ``mmax`` truncation.
    Retained coefficients use degree-major ordering.

    Parameters
    ----------
    lmax : int
        Maximum spherical-harmonic degree.
    resolution : tuple[int, int] or None, default=None
        ``(n_beta, n_alpha)`` equiangular grid resolution. Defaults to the minimal exact
        quadrature resolution ``(2 * (lmax + 1), 2 * mmax + 1)``.
    mmax : int or None, default=None
        Maximum azimuthal order ``|m| <= mmax`` retained. Defaults to ``lmax``.
    scaling : {"orthonormal", "degree_balanced", "component_balanced"}, default="orthonormal"
        Grid synthesis/analysis scaling convention passed to ``qo3.s2grid.transform_matrices``.
    rescale : {"none", "reciprocal", "symmetric"}, default="none"
        Optional order-truncation rescaling for degrees ``l > mmax`` using
        ``s_l = sqrt((2l + 1) / (2*mmax + 1))``:
        - ``"none"``: standard unrescaled SHT (exact orthonormal subspace when ``scaling="orthonormal"``).
        - ``"reciprocal"``: multiply synthesis by ``s_l`` and divide analysis by ``s_l`` (round-trip gain ``1``).
        - ``"symmetric"``: multiply both synthesis and analysis by ``s_l`` (round-trip gain ``s_l**2``).
    """

    def __init__(
        self,
        lmax: int,
        resolution: tuple[int, int] | None = None,
        *,
        mmax: int | None = None,
        scaling: s2grid.GridScaling = "orthonormal",
        rescale: GridRescale = "none",
        dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
    ):
        super().__init__()
        self.lmax = _check_int(lmax, "lmax")
        self.mmax = self.lmax if mmax is None else _check_int(mmax, "mmax")
        if self.lmax < 0 or not (0 <= self.mmax <= self.lmax):
            raise ValueError(f"Expected 0 <= mmax <= lmax, got mmax={self.mmax}, lmax={self.lmax}")
        if rescale not in ("none", "reciprocal", "symmetric"):
            raise ValueError(f"Unknown rescale mode {rescale!r}; expected 'none', 'reciprocal', or 'symmetric'")

        if resolution is None:
            resolution = (2 * (self.lmax + 1), 2 * self.mmax + 1)
        n_beta = _check_int(resolution[0], "resolution[0]")
        n_alpha = _check_int(resolution[1], "resolution[1]")
        self.resolution = (n_beta, n_alpha)
        self.scaling = scaling
        self.rescale: GridRescale = rescale

        target_dtype = dtype or torch.get_default_dtype()
        with torch.inference_mode(False):
            synth, analy = s2grid.transform_matrices(
                self.lmax,
                self.resolution,
                mmax=self.mmax,
                scaling=scaling,
                dtype=torch.float64,
                device="cpu",
            )
            if self.mmax < self.lmax and rescale != "none":
                idx = list(order_truncation_index(self.lmax, self.mmax))
                scale = order_rescale_factors(self.lmax, self.mmax, dtype=torch.float64, device="cpu")[idx]
                synth = (synth * scale).contiguous()
                if rescale == "reciprocal":
                    analy = (analy / scale).contiguous()
                else:  # symmetric
                    analy = (analy * scale).contiguous()
            synth = synth.to(dtype=target_dtype, device=device)
            analy = analy.to(dtype=target_dtype, device=device)
        self.register_buffer("synthesis", synth, persistent=False)
        self.register_buffer("analysis", analy, persistent=False)

    def to_grid(self, coeffs: torch.Tensor) -> torch.Tensor:
        """Transform spherical-harmonic coefficients ``(..., M, C)`` to grid ``(..., n_beta, n_alpha, C)``."""
        return s2grid.to_grid(coeffs, self.synthesis)

    def from_grid(self, values: torch.Tensor) -> torch.Tensor:
        """Transform S^2 grid values ``(..., n_beta, n_alpha, C)`` to coefficients ``(..., M, C)``."""
        return s2grid.from_grid(values, self.analysis)

    def extra_repr(self) -> str:
        return (
            f"lmax={self.lmax}, mmax={self.mmax}, resolution={self.resolution}, "
            f"scaling={self.scaling!r}, rescale={self.rescale!r}"
        )


__all__ = ["S2Grid"]
