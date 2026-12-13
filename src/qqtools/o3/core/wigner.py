"""Wigner D matrices, SO(3) generators, and 3j/6j coupling tensors (zero nn.Module)."""

from __future__ import annotations

import functools
import math

import torch

from ._coupling import racah_cg_coeff, wigner_6j
from .rotations import matrix_to_yxy


def _default_dtype_device(dtype, device):
    return (torch.get_default_dtype() if dtype is None else dtype), (
        torch.device("cpu") if device is None else torch.device(device)
    )


def _su2_generators_fp64(j: int) -> torch.Tensor:
    m = torch.arange(-j, j, dtype=torch.float64, device="cpu")
    raising = torch.diag(-torch.sqrt(j * (j + 1) - m * (m + 1)), diagonal=-1)
    m = torch.arange(-j + 1, j + 1, dtype=torch.float64, device="cpu")
    lowering = torch.diag(torch.sqrt(j * (j + 1) - m * (m - 1)), diagonal=1)
    m = torch.arange(-j, j + 1, dtype=torch.float64, device="cpu")
    return torch.stack(
        [
            0.5 * (raising + lowering),
            torch.diag(1j * m),
            -0.5j * (raising - lowering),
        ],
        dim=0,
    )


def _complex_basis(
    l: int, *, dtype: torch.dtype | None = None, device: torch.device | str | None = None
) -> torch.Tensor:
    """Unitary change-of-basis matrix ``Q`` mapping real to complex spherical harmonics (``v_C = Q @ v_R``)."""
    q = torch.zeros((2 * l + 1, 2 * l + 1), dtype=torch.complex128, device="cpu")
    for m in range(-l, 0):
        q[l + m, l + abs(m)] = 1.0 / math.sqrt(2.0)
        q[l + m, l - abs(m)] = -1j / math.sqrt(2.0)
    q[l, l] = 1.0
    for m in range(1, l + 1):
        q[l + m, l + abs(m)] = ((-1) ** m) / math.sqrt(2.0)
        q[l + m, l - abs(m)] = (1j * ((-1) ** m)) / math.sqrt(2.0)
    q = ((-1j) ** l) * q
    dtype, device = _default_dtype_device(dtype, device)
    cdtype = torch.complex128 if dtype == torch.float64 else torch.complex64
    return q.to(dtype=cdtype, device=device)


@functools.lru_cache(maxsize=64)
def _so3_generators_fp64(l: int) -> torch.Tensor:
    with torch.inference_mode(False):
        X = _su2_generators_fp64(l)
        Q = _complex_basis(l, dtype=torch.float64, device="cpu")
        X = torch.conj(Q.T) @ X @ Q
        assert torch.all(torch.abs(torch.imag(X)) < 1e-12)
        return torch.real(X).contiguous()


@functools.lru_cache(maxsize=64)
def _wigner_J_fp64(l: int) -> torch.Tensor:
    """Cached 90-degree Y<->X swap matrix ``J_l = exp((pi/2) * X_2)`` on CPU in FP64."""
    with torch.inference_mode(False):
        X = _so3_generators_fp64(l)
        return torch.matrix_exp((math.pi / 2.0) * X[2]).contiguous()


_compiler_disable = (
    torch.compiler.disable if hasattr(torch, "compiler") and hasattr(torch.compiler, "disable") else (lambda fn: fn)
)

_WIGNER_J_CACHE: dict[tuple[int, str, torch.dtype], torch.Tensor] = {}
_WIGNER_RX_NEG90_CACHE: dict[tuple[int, str, torch.dtype], torch.Tensor] = {}


@_compiler_disable
def _build_wigner_J(l: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (l, str(device), dtype)
    mat = _WIGNER_J_CACHE.get(key)
    if mat is None:
        with torch.inference_mode(False):
            mat = _wigner_J_fp64(l).to(device=device, dtype=dtype).contiguous()
        _WIGNER_J_CACHE[key] = mat
    return mat


def _wigner_J(l: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (l, str(device), dtype)
    mat = _WIGNER_J_CACHE.get(key)
    if mat is not None:
        return mat
    return _build_wigner_J(l, device, dtype)


_wigner_J.cache_clear = _WIGNER_J_CACHE.clear  # type: ignore[attr-defined]


@functools.lru_cache(maxsize=64)
def _wigner_Rx_neg90_fp64(l: int) -> torch.Tensor:
    """Cached ``D^l(R_x(-pi/2)) = exp((-pi/2) * X_0)`` on CPU in FP64 for pole-safe Wigner charts."""
    with torch.inference_mode(False):
        X = _so3_generators_fp64(l)
        return torch.matrix_exp((-math.pi / 2.0) * X[0]).contiguous()


@_compiler_disable
def _build_wigner_Rx_neg90(l: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (l, str(device), dtype)
    mat = _WIGNER_RX_NEG90_CACHE.get(key)
    if mat is None:
        with torch.inference_mode(False):
            mat = _wigner_Rx_neg90_fp64(l).to(device=device, dtype=dtype).contiguous()
        _WIGNER_RX_NEG90_CACHE[key] = mat
    return mat


def _wigner_Rx_neg90(l: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (l, str(device), dtype)
    mat = _WIGNER_RX_NEG90_CACHE.get(key)
    if mat is not None:
        return mat
    return _build_wigner_Rx_neg90(l, device, dtype)


_wigner_Rx_neg90.cache_clear = _WIGNER_RX_NEG90_CACHE.clear  # type: ignore[attr-defined]


def _z_rot_mat(angle: torch.Tensor, l: int) -> torch.Tensor:
    shape, device, dtype = angle.shape, angle.device, angle.dtype
    M = angle.new_zeros((*shape, 2 * l + 1, 2 * l + 1))
    inds = torch.arange(0, 2 * l + 1, 1, device=device)
    reversed_inds = torch.arange(2 * l, -1, -1, device=device)
    frequencies = torch.arange(l, -l - 1, -1, dtype=dtype, device=device)
    M[..., inds, reversed_inds] = torch.sin(frequencies * angle[..., None])
    M[..., inds, inds] = torch.cos(frequencies * angle[..., None])
    return M


def so3_generators(
    l: int, *, dtype: torch.dtype | None = None, device: torch.device | str | None = None
) -> torch.Tensor:
    """Infinitesimal SO(3) generators ``(3, 2l+1, 2l+1)`` in the real spherical harmonic basis."""
    if not isinstance(l, int) or isinstance(l, bool) or l < 0:
        raise ValueError(f"Expected nonnegative integer degree l, got {l!r}")
    dtype, device = _default_dtype_device(dtype, device)
    return _so3_generators_fp64(l).to(dtype=dtype, device=device, copy=True, memory_format=torch.contiguous_format)


def wigner_D_yxy(l: int, alpha: torch.Tensor, beta: torch.Tensor, gamma: torch.Tensor) -> torch.Tensor:
    """Wigner D matrix ``D^l(alpha, beta, gamma)`` for Y-X-Y Euler angles.

    Evaluated via the cached 90-degree swap matrix ``J_l`` as
    ``Z_l(alpha) @ J_l^T @ Z_l(beta) @ J_l @ Z_l(gamma)`` with zero binary assets.
    """
    if not isinstance(l, int) or isinstance(l, bool) or l < 0:
        raise ValueError(f"Expected nonnegative integer degree l, got {l!r}")
    common_dtype = torch.promote_types(alpha.dtype, torch.promote_types(beta.dtype, gamma.dtype))
    if not common_dtype.is_floating_point:
        common_dtype = torch.get_default_dtype()
    alpha = alpha.to(dtype=common_dtype)
    beta = beta.to(dtype=common_dtype)
    gamma = gamma.to(dtype=common_dtype)
    alpha, beta, gamma = torch.broadcast_tensors(alpha, beta, gamma)
    J = _wigner_J(l, alpha.device, common_dtype)
    Xa = _z_rot_mat(alpha, l)
    Xb = _z_rot_mat(beta, l)
    Xc = _z_rot_mat(gamma, l)
    return Xa @ J.transpose(-1, -2) @ Xb @ J @ Xc


def _dual_chart_euler(R: torch.Tensor):
    """Compute pole-safe dual Y-X-Y Euler charts once for reuse across degrees ``l >= 2``."""
    near_pole = R[..., 1, 1].abs() > 0.5
    rx_pos90 = R.new_tensor([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
    safe_equator = rx_pos90.expand_as(R)

    R_eq = torch.where(near_pole[..., None, None], safe_equator, R)
    a_eq, b_eq, g_eq = matrix_to_yxy(R_eq)

    R_pol = torch.where(near_pole[..., None, None], R @ rx_pos90, safe_equator)
    a_pol, b_pol, g_pol = matrix_to_yxy(R_pol)
    return near_pole, a_eq, b_eq, g_eq, a_pol, b_pol, g_pol


def _wigner_D_from_charts(l: int, R: torch.Tensor, charts) -> torch.Tensor:
    if l == 0:
        if R.requires_grad and torch.is_grad_enabled():
            z = R[..., :1, :1]
            return (z * z) * 0.0 + 1.0
        return R.new_ones((*R.shape[:-2], 1, 1))
    if l == 1:
        if R.requires_grad and torch.is_grad_enabled():
            return R + (R * R) * 0.0
        return R
    near_pole, a_eq, b_eq, g_eq, a_pol, b_pol, g_pol = charts
    D_eq = wigner_D_yxy(l, a_eq, b_eq, g_eq)
    D_pol = wigner_D_yxy(l, a_pol, b_pol, g_pol) @ _wigner_Rx_neg90(l, R.device, R.dtype)
    return torch.where(near_pole[..., None, None], D_pol, D_eq)


def _wigner_D_blocks(degrees, R: torch.Tensor) -> dict[int, torch.Tensor]:
    """Evaluate Wigner D blocks for multiple degrees sharing one dual-chart Euler decomposition."""
    # qq:
    # Sharing one dual-chart Euler decomposition across all active degrees l >= 2 plus analytic
    # l in {0, 1} shortcuts outperforms per-degree dual-chart evaluation across CPU and CUDA
    # (~1.6x-2.7x Eager / ~1.8x-2.6x torch.compile on H800 FP32; ~1.7x-2.7x on CPU).
    # See `perf/speed/qo3/ab_edge_wigner_d.py` for benchmark details.
    unique_degrees = sorted(set(degrees))
    if not unique_degrees:
        return {}
    if R.shape[-2:] != (3, 3):
        raise ValueError(f"Expected 3x3 rotation matrix with trailing shape (3, 3), got {tuple(R.shape)}")
    charts = _dual_chart_euler(R) if any(l >= 2 for l in unique_degrees) else None
    return {l: _wigner_D_from_charts(l, R, charts) for l in unique_degrees}


def wigner_D(l: int, R: torch.Tensor) -> torch.Tensor:
    """Pole-safe differentiable Wigner D matrix ``D^l(R)`` from a 3x3 SO(3) rotation matrix ``R``.

    Uses analytic shortcuts for ``l in {0, 1}`` and a dual Y-X-Y Euler chart for ``l >= 2``
    so first- and second-order gradients remain finite everywhere on SO(3), including the
    ``beta in {0, pi}`` Euler poles.
    """
    if not isinstance(l, int) or isinstance(l, bool) or l < 0:
        raise ValueError(f"Expected nonnegative integer degree l, got {l!r}")
    if R.shape[-2:] != (3, 3):
        raise ValueError(f"Expected 3x3 rotation matrix with trailing shape (3, 3), got {tuple(R.shape)}")
    if l == 0:
        if R.requires_grad and torch.is_grad_enabled():
            z = R[..., :1, :1]
            return (z * z) * 0.0 + 1.0
        return R.new_ones((*R.shape[:-2], 1, 1))
    if l == 1:
        if R.requires_grad and torch.is_grad_enabled():
            return R + (R * R) * 0.0
        return R.clone()
    return _wigner_D_from_charts(l, R, _dual_chart_euler(R))


@functools.lru_cache(maxsize=1024)
def _su2_cg_tensor(l1: int, l2: int, l3: int) -> torch.Tensor:
    tj1, tj2, tj3 = 2 * l1, 2 * l2, 2 * l3
    with torch.inference_mode(False):
        mat = torch.zeros((tj1 + 1, tj2 + 1, tj3 + 1), dtype=torch.float64, device="cpu")
        for tm1 in range(-tj1, tj1 + 1, 2):
            for tm2 in range(-tj2, tj2 + 1, 2):
                tm3 = tm1 + tm2
                if abs(tm3) <= tj3:
                    mat[(tj1 + tm1) // 2, (tj2 + tm2) // 2, (tj3 + tm3) // 2] = racah_cg_coeff(
                        tj1, tm1, tj2, tm2, tj3, tm3
                    )
        return mat


@functools.lru_cache(maxsize=1024)
def _so3_cg_tensor(l1: int, l2: int, l3: int) -> torch.Tensor:
    with torch.inference_mode(False):
        Q1 = _complex_basis(l1, dtype=torch.float64, device="cpu")
        Q2 = _complex_basis(l2, dtype=torch.float64, device="cpu")
        Q3 = _complex_basis(l3, dtype=torch.float64, device="cpu")
        C = _su2_cg_tensor(l1, l2, l3).to(dtype=torch.complex128)
        C = torch.einsum("ij,kl,mn,ikn->jlm", Q1, Q2, torch.conj(Q3.T), C)
        assert torch.all(torch.abs(torch.imag(C)) < 1e-10)
        C = torch.real(C)
        return (C / torch.norm(C)).contiguous()


def wigner_3j(
    l1: int,
    l2: int,
    l3: int,
    *,
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Real SO(3) Wigner 3j tensor of shape ``(2l1+1, 2l2+1, 2l3+1)`` with unit Frobenius norm."""
    if any(not isinstance(x, int) or isinstance(x, bool) for x in (l1, l2, l3)):
        raise TypeError("Wigner 3j degrees must be integers")
    if min(l1, l2, l3) < 0 or not (abs(l2 - l3) <= l1 <= l2 + l3):
        raise ValueError(f"Degrees ({l1}, {l2}, {l3}) violate the triangle inequality")
    dtype, device = _default_dtype_device(dtype, device)
    return _so3_cg_tensor(l1, l2, l3).to(dtype=dtype, device=device, copy=True, memory_format=torch.contiguous_format)


__all__ = [
    "wigner_D",
    "wigner_D_yxy",
    "wigner_3j",
    "wigner_6j",
    "so3_generators",
]
