"""Equivariant normalization and invariant degree-magnitude layers for ``(..., (lmax + 1)**2, C)`` tensors."""

from __future__ import annotations

import math
from typing import Literal

import torch
import torch.nn as nn

from .functional import _MIN_EPS, _degree_magnitude_impl, _infer_lmax


def _validate_bool(name: str, value: object) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"Expected bool {name}, got {value!r}")
    return value


def _validate_scalar_floor(lmax: int, scalar_floor: float) -> float:
    if (
        isinstance(scalar_floor, bool)
        or not isinstance(scalar_floor, (int, float))
        or not math.isfinite(scalar_floor)
        or scalar_floor < 0.0
    ):
        raise ValueError(f"Expected finite scalar_floor >= 0, got {scalar_floor!r}")
    if lmax == 0 and scalar_floor != 0.0:
        raise ValueError(f"scalar_floor must be 0.0 when lmax=0, got {scalar_floor!r}")
    return float(scalar_floor)


class DegreeMagnitude(nn.Module):
    """Smooth, zero-gradient-safe per-degree invariant magnitude extractor for ``(..., (lmax + 1)**2, C)`` tensors.

    Parameters
    ----------
    lmax : int | None, default=None
        Optional maximum spherical-harmonic degree. When specified, validates
        ``x.shape[-2] == (lmax + 1)**2``; when ``None``, infers ``lmax`` dynamically (up to ``lmax <= 31``).
    reduction : {'l2', 'rms'}, default='l2'
        Whether to compute per-degree Euclidean magnitude ``sqrt(sum_m x_{l,m}^2 + eps)``
        or RMS magnitude ``sqrt(mean_m x_{l,m}^2 + eps)``.
    eps : float, default=1e-6
        Strictly positive smoothing constant inside the square root.
    signed_scalar : bool, default=False
        If ``True``, passes the ``l = 0`` scalar component through unchanged (preserving sign).
    """

    def __init__(
        self,
        lmax: int | None = None,
        *,
        reduction: Literal["l2", "rms"] = "l2",
        eps: float = 1e-6,
        signed_scalar: bool = False,
    ):
        super().__init__()
        if lmax is not None and (not isinstance(lmax, int) or isinstance(lmax, bool) or lmax < 0):
            raise ValueError(f"Expected nonnegative integer lmax or None, got {lmax!r}")
        if reduction not in ("l2", "rms"):
            raise ValueError(f"Expected reduction in ('l2', 'rms'), got {reduction!r}")
        if isinstance(eps, bool) or not isinstance(eps, (int, float)) or not math.isfinite(eps) or eps < _MIN_EPS:
            raise ValueError(f"Expected finite eps >= {_MIN_EPS:g}, got {eps!r}")
        _validate_bool("signed_scalar", signed_scalar)

        self.lmax = lmax
        self.magnetic_dim = None if lmax is None else (lmax + 1) ** 2
        self.reduction: Literal["l2", "rms"] = reduction
        self.eps = float(eps)
        self.signed_scalar = signed_scalar

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim < 2:
            raise ValueError(f"Expected tensor with ndim >= 2, got ndim={x.ndim}")
        if self.lmax is not None:
            if x.shape[-2] != self.magnetic_dim:
                raise ValueError(
                    f"Expected input magnetic dimension {self.magnetic_dim} (lmax={self.lmax}), got {x.shape[-2]}"
                )
            lmax = self.lmax
        else:
            lmax = _infer_lmax(x.shape[-2])
        return _degree_magnitude_impl(
            x, lmax=lmax, reduction=self.reduction, eps=self.eps, signed_scalar=self.signed_scalar
        )

    def extra_repr(self) -> str:
        return f"lmax={self.lmax}, reduction={self.reduction!r}, eps={self.eps}, signed_scalar={self.signed_scalar}"


class _BaseEquivariantNorm(nn.Module):
    """Shared validation, base buffers, and affine parameters for SO(3)/O(3)-equivariant norms."""

    def __init__(
        self,
        num_channels: int,
        *,
        lmax: int,
        center: bool = True,
        eps: float = 1e-5,
        affine: bool = True,
        bias: bool = True,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        if not isinstance(num_channels, int) or isinstance(num_channels, bool) or num_channels <= 0:
            raise ValueError(f"Expected positive integer num_channels, got {num_channels!r}")
        if not isinstance(lmax, int) or isinstance(lmax, bool) or lmax < 0:
            raise ValueError(f"Expected nonnegative integer lmax, got {lmax!r}")
        _validate_bool("center", center)
        _validate_bool("affine", affine)
        _validate_bool("bias", bias)
        if isinstance(eps, bool) or not isinstance(eps, (int, float)) or not math.isfinite(eps) or eps < _MIN_EPS:
            raise ValueError(f"Expected finite eps >= {_MIN_EPS:g}, got {eps!r}")

        self.num_channels = int(num_channels)
        self.lmax = int(lmax)
        self.magnetic_dim = (self.lmax + 1) ** 2
        self.center = center
        self.eps = float(eps)
        self.affine = affine

        factory_kwargs = {"device": device, "dtype": dtype}
        buf_dtype = torch.float32 if dtype is None else dtype

        # Slot-to-degree mapping: [0, 1, 1, 1, 2, 2, 2, 2, 2, ...]
        expand_idx = [l for l in range(self.lmax + 1) for _ in range(2 * l + 1)]
        self.register_buffer(
            "_expand_index",
            torch.tensor(expand_idx, dtype=torch.long, device=device),
            persistent=False,
        )

        # Scalar selector mask [1, 0, ..., 0] of shape (magnetic_dim, 1) (0/1 exact in all dtypes)
        scalar_mask = torch.zeros((self.magnetic_dim, 1), dtype=buf_dtype, device=device)
        scalar_mask[0, 0] = 1.0
        self.register_buffer("_scalar_mask", scalar_mask, persistent=False)

        if affine:
            self.weight = nn.Parameter(torch.empty((self.lmax + 1, self.num_channels), **factory_kwargs))
            if bias:
                self.bias = nn.Parameter(torch.empty(self.num_channels, **factory_kwargs))
            else:
                self.register_parameter("bias", None)
        else:
            self.register_parameter("weight", None)
            self.register_parameter("bias", None)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        with torch.no_grad():
            if self.weight is not None:
                self.weight.fill_(1.0)
            if self.bias is not None:
                self.bias.zero_()

    def _prepare_input(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.dtype, torch.dtype]:
        if x.ndim < 2 or x.shape[-2] != self.magnetic_dim or x.shape[-1] != self.num_channels:
            raise ValueError(
                f"Expected input shape (..., {self.magnetic_dim}, {self.num_channels}), got {tuple(x.shape)}"
            )
        orig_dtype = x.dtype
        work_dtype = torch.float32 if orig_dtype in (torch.float16, torch.bfloat16) else orig_dtype
        x_work = x.to(work_dtype) if work_dtype != orig_dtype else x
        return x_work, orig_dtype, work_dtype

    def _center_scalar(self, x_work: torch.Tensor, work_dtype: torch.dtype) -> torch.Tensor:
        if not self.center:
            return x_work
        return x_work - x_work[..., :1, :].mean(dim=-1, keepdim=True) * self._scalar_mask.to(work_dtype)

    def _apply_affine(self, out: torch.Tensor, work_dtype: torch.dtype) -> torch.Tensor:
        if self.weight is not None:
            w = torch.index_select(self.weight.to(work_dtype), 0, self._expand_index)
            out = out * w
        if self.bias is not None:
            out = out + self.bias.to(work_dtype) * self._scalar_mask.to(work_dtype)
        return out


class JointNorm(_BaseEquivariantNorm):
    """Joint SO(3)/O(3)-equivariant RMS normalization across all degrees ``l = 0..lmax``.

    Shares a single RMS denominator across all spherical-harmonic degrees. A nonzero scalar
    contribution can stabilize the shared denominator when higher-degree components vanish at
    high-symmetry atomic sites.

    Mathematical definition
    -----------------------
    Let ``x_tilde_0 = x_0 - mean_c(x_0)`` if ``center=True`` else ``x_0``, and ``x_tilde_l = x_l``
    for ``l >= 1``. Using component-mean semantics over magnetic orders ``m = -l, ..., +l``::

        p_l = (1 / (2*l + 1)) * sum_{m=-l}^{l} x_tilde_{l, m}^2
        m_l = mean_c(p_l)
        m_all = (1 / (lmax + 1)) * sum_l m_l                   (degree_balance=True)
              = (1 / (lmax + 1)**2) * sum_l (2*l + 1) * m_l    (degree_balance=False)
        y_l = w_l * x_tilde_l / sqrt(m_all + eps) + delta_{l, 0} * b

    Both ``center`` and ``bias`` act strictly on ``l = 0``. When ``affine=False``, ``weight`` and
    ``bias`` are ``None`` (aligned with ``torch.nn.LayerNorm``).
    """

    def __init__(
        self,
        num_channels: int,
        *,
        lmax: int,
        center: bool = True,
        degree_balance: bool = True,
        eps: float = 1e-5,
        affine: bool = True,
        bias: bool = True,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ):
        super().__init__(
            num_channels,
            lmax=lmax,
            center=center,
            eps=eps,
            affine=affine,
            bias=bias,
            device=device,
            dtype=dtype,
        )
        _validate_bool("degree_balance", degree_balance)
        self.degree_balance = degree_balance

        # Integer denominators preserve exact rational weights across .to(bf16) and .double()
        if degree_balance:
            deg_denom = [(self.lmax + 1) * (2 * l + 1) for l in range(self.lmax + 1) for _ in range(2 * l + 1)]
        else:
            deg_denom = [self.magnetic_dim] * self.magnetic_dim
        self.register_buffer(
            "_degree_denom",
            torch.tensor(deg_denom, dtype=torch.long, device=device).unsqueeze(-1),
            persistent=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_work, orig_dtype, work_dtype = self._prepare_input(x)
        x_centered = self._center_scalar(x_work, work_dtype)
        m_all = (x_centered.square() / self._degree_denom.to(work_dtype)).sum(dim=-2, keepdim=True)
        m_all = m_all.mean(dim=-1, keepdim=True)
        out = x_centered * torch.rsqrt(m_all + self.eps)
        return self._apply_affine(out, work_dtype).to(orig_dtype)

    def extra_repr(self) -> str:
        return (
            f"{self.num_channels}, lmax={self.lmax}, center={self.center}, "
            f"degree_balance={self.degree_balance}, eps={self.eps}, "
            f"affine={self.affine}, bias={self.bias is not None}"
        )


class SeparableNorm(_BaseEquivariantNorm):
    """Separable SO(3)/O(3)-equivariant norm: independent ``l = 0`` norm and joint ``l >= 1`` RMS norm.

    Mathematical definition
    -----------------------
    Let ``x_tilde_0 = x_0 - mean_c(x_0)`` if ``center=True`` else ``x_0``, and ``x_tilde_l = x_l``
    for ``l >= 1``. Using component-mean semantics over magnetic orders ``m = -l, ..., +l``::

        p_l = (1 / (2*l + 1)) * sum_{m=-l}^{l} x_tilde_{l, m}^2
        m_l = mean_c(p_l)
        y_0 = w_0 * x_tilde_0 / sqrt(m_0 + eps) + b

    For ``l >= 1`` (when ``lmax >= 1``)::

        m_high = (1 / lmax) * sum_{l=1}^{lmax} m_l                         (degree_balance=True)
               = (1 / ((lmax + 1)**2 - 1)) * sum_{l=1}^{lmax} (2*l+1)*m_l  (degree_balance=False)
        y_l = w_l * x_l / sqrt(m_high + scalar_floor * m_0 + eps)

    Degenerates cleanly to scalar norm when ``lmax == 0`` (requires ``scalar_floor == 0.0``).
    Both ``center`` and ``bias`` act strictly on ``l = 0``.
    """

    def __init__(
        self,
        num_channels: int,
        *,
        lmax: int,
        center: bool = True,
        degree_balance: bool = True,
        scalar_floor: float = 0.0,
        eps: float = 1e-5,
        affine: bool = True,
        bias: bool = True,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ):
        super().__init__(
            num_channels,
            lmax=lmax,
            center=center,
            eps=eps,
            affine=affine,
            bias=bias,
            device=device,
            dtype=dtype,
        )
        _validate_bool("degree_balance", degree_balance)
        self.degree_balance = degree_balance
        self.scalar_floor = _validate_scalar_floor(self.lmax, scalar_floor)

        if self.lmax >= 1:
            if degree_balance:
                high_denom = [self.lmax * (2 * l + 1) for l in range(1, self.lmax + 1) for _ in range(2 * l + 1)]
            else:
                high_denom = [self.magnetic_dim - 1] * (self.magnetic_dim - 1)
            self.register_buffer(
                "_high_degree_denom",
                torch.tensor(high_denom, dtype=torch.long, device=device).unsqueeze(-1),
                persistent=False,
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_work, orig_dtype, work_dtype = self._prepare_input(x)

        x0 = x_work[..., :1, :]
        x0_centered = x0 - x0.mean(dim=-1, keepdim=True) if self.center else x0
        m0 = x0_centered.square().mean(dim=-1, keepdim=True)
        y0 = x0_centered * torch.rsqrt(m0 + self.eps)
        if self.weight is not None:
            y0 = y0 * self.weight[0:1].to(work_dtype)
        if self.bias is not None:
            y0 = y0 + self.bias.to(work_dtype)

        if self.lmax == 0:
            return y0.to(orig_dtype)

        xh = x_work[..., 1:, :]
        m_high = (xh.square() / self._high_degree_denom.to(work_dtype)).sum(dim=-2, keepdim=True)
        m_high = m_high.mean(dim=-1, keepdim=True)
        denom_high = m_high + self.scalar_floor * m0 + self.eps if self.scalar_floor > 0.0 else m_high + self.eps
        yh = xh * torch.rsqrt(denom_high)
        if self.weight is not None:
            wh = torch.index_select(self.weight.to(work_dtype), 0, self._expand_index[1:])
            yh = yh * wh

        return torch.cat([y0, yh], dim=-2).to(orig_dtype)

    def extra_repr(self) -> str:
        return (
            f"{self.num_channels}, lmax={self.lmax}, center={self.center}, "
            f"degree_balance={self.degree_balance}, scalar_floor={self.scalar_floor}, "
            f"eps={self.eps}, affine={self.affine}, bias={self.bias is not None}"
        )


class DegreeNorm(_BaseEquivariantNorm):
    """Per-degree SO(3)/O(3)-equivariant RMS normalization for ``(..., (lmax + 1)**2, C)`` tensors.

    Mathematical definition
    -----------------------
    Let ``x_tilde_0 = x_0 - mean_c(x_0)`` if ``center=True`` else ``x_0``, and ``x_tilde_l = x_l``
    for ``l >= 1``. Using component-mean semantics over magnetic orders ``m = -l, ..., +l``::

        p_l = (1 / (2*l + 1)) * sum_{m=-l}^{l} x_tilde_{l, m}^2
        m_l = mean_c(p_l)
        y_0 = w_0 * x_tilde_0 / sqrt(m_0 + eps) + b
        y_l = w_l * x_l / sqrt(m_l + scalar_floor * m_0 + eps)   (for l >= 1)

    Degenerates cleanly to scalar norm when ``lmax == 0`` (requires ``scalar_floor == 0.0``).
    Both ``center`` and ``bias`` act strictly on ``l = 0``.
    """

    def __init__(
        self,
        num_channels: int,
        *,
        lmax: int,
        center: bool = True,
        scalar_floor: float = 0.0,
        eps: float = 1e-5,
        affine: bool = True,
        bias: bool = True,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ):
        super().__init__(
            num_channels,
            lmax=lmax,
            center=center,
            eps=eps,
            affine=affine,
            bias=bias,
            device=device,
            dtype=dtype,
        )
        self.scalar_floor = _validate_scalar_floor(self.lmax, scalar_floor)
        buf_dtype = torch.float32 if dtype is None else dtype

        if self.lmax >= 1:
            per_deg_ind = torch.zeros((self.lmax + 1, self.magnetic_dim), dtype=buf_dtype, device=device)
            for l in range(self.lmax + 1):
                per_deg_ind[l, l * l : (l + 1) * (l + 1)] = 1.0
            self.register_buffer("_per_degree_indicator", per_deg_ind, persistent=False)
            self.register_buffer(
                "_per_degree_mult",
                torch.tensor([2 * l + 1 for l in range(self.lmax + 1)], dtype=torch.long, device=device).unsqueeze(-1),
                persistent=False,
            )

            high_deg_mask = torch.ones((self.lmax + 1, 1), dtype=buf_dtype, device=device)
            high_deg_mask[0, 0] = 0.0
            self.register_buffer("_high_degree_deg_mask", high_deg_mask, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_work, orig_dtype, work_dtype = self._prepare_input(x)
        x_centered = self._center_scalar(x_work, work_dtype)

        if self.lmax == 0:
            m0 = x_centered.square().mean(dim=-1, keepdim=True)
            out = x_centered * torch.rsqrt(m0 + self.eps)
            return self._apply_affine(out, work_dtype).to(orig_dtype)

        if x.device.type in ("cuda", "cpu", "xpu"):
            with torch.amp.autocast(device_type=x.device.type, enabled=False):
                p = torch.matmul(
                    self._per_degree_indicator.to(work_dtype), x_centered.square()
                ) / self._per_degree_mult.to(work_dtype)
        else:
            p = torch.matmul(self._per_degree_indicator.to(work_dtype), x_centered.square()) / self._per_degree_mult.to(
                work_dtype
            )
        m = p.mean(dim=-1, keepdim=True)
        if self.scalar_floor > 0.0:
            denom = m + (self.scalar_floor * m[..., :1, :]) * self._high_degree_deg_mask.to(work_dtype) + self.eps
        else:
            denom = m + self.eps

        inv_rms = torch.index_select(torch.rsqrt(denom), -2, self._expand_index)
        out = x_centered * inv_rms
        return self._apply_affine(out, work_dtype).to(orig_dtype)

    def extra_repr(self) -> str:
        return (
            f"{self.num_channels}, lmax={self.lmax}, center={self.center}, "
            f"scalar_floor={self.scalar_floor}, eps={self.eps}, "
            f"affine={self.affine}, bias={self.bias is not None}"
        )


__all__ = ["DegreeMagnitude", "JointNorm", "SeparableNorm", "DegreeNorm"]
