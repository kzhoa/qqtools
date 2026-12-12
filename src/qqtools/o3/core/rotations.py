"""SO(3) rotation parameterizations and matrix-centered conversions in pure PyTorch.

Conventions:
- Active right-handed 3x3 rotation matrices ``R`` acting on column vectors as ``R @ v``.
- Y-X-Y Euler angles ``(alpha, beta, gamma)`` satisfying
  ``R = _matrix_y(alpha) @ _matrix_x(beta) @ _matrix_y(gamma)``.
- Unit quaternions ``q = (w, x, y, z)`` with identity ``(1, 0, 0, 0)``.
- Spherical coordinates ``(alpha, beta)`` for a unit vector
  ``(sin(beta)*sin(alpha), cos(beta), sin(beta)*cos(alpha))`` with polar axis ``y``.
"""

from __future__ import annotations

import torch


def _default_dtype_device(dtype, device):
    return (torch.get_default_dtype() if dtype is None else dtype), (
        torch.device("cpu") if device is None else torch.device(device)
    )


def _normalize_shape(shape: tuple) -> tuple[int, ...]:
    if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
        return tuple(shape[0])
    return tuple(shape)


def _matrix_x(angle: torch.Tensor) -> torch.Tensor:
    c, s = torch.cos(angle), torch.sin(angle)
    one, zero = torch.ones_like(angle), torch.zeros_like(angle)
    return torch.stack(
        [
            torch.stack([one, zero, zero], dim=-1),
            torch.stack([zero, c, -s], dim=-1),
            torch.stack([zero, s, c], dim=-1),
        ],
        dim=-2,
    )


def _matrix_y(angle: torch.Tensor) -> torch.Tensor:
    c, s = torch.cos(angle), torch.sin(angle)
    one, zero = torch.ones_like(angle), torch.zeros_like(angle)
    return torch.stack(
        [
            torch.stack([c, zero, s], dim=-1),
            torch.stack([zero, one, zero], dim=-1),
            torch.stack([-s, zero, c], dim=-1),
        ],
        dim=-2,
    )


def _random_quaternion(*shape, dtype=None, device=None) -> torch.Tensor:
    shape = _normalize_shape(shape)
    dtype, device = _default_dtype_device(dtype, device)
    return torch.nn.functional.normalize(torch.randn((*shape, 4), dtype=dtype, device=device), dim=-1)


def _quaternion_to_axis_angle(q: torch.Tensor):
    q = torch.nn.functional.normalize(q, dim=-1)
    w, v = q[..., 0], q[..., 1:]
    sign = torch.where(w < 0, -1.0, 1.0).to(q.dtype)
    w = w * sign
    v = v * sign.unsqueeze(-1)
    angle = 2.0 * torch.atan2(torch.linalg.norm(v, dim=-1), w)
    axis = torch.nn.functional.normalize(v, dim=-1)
    return axis, angle


def random_rotation(*shape, requires_grad: bool = False, dtype=None, device=None) -> torch.Tensor:
    """Sample Haar-uniform 3x3 rotation matrices in SO(3)."""
    R = quaternion_to_matrix(_random_quaternion(*shape, dtype=dtype, device=device))
    if requires_grad:
        R = R.detach().requires_grad_(True)
    return R


def align_to_y(v: torch.Tensor, *, eps: float = 1e-8) -> torch.Tensor:
    """Construct right-handed 3x3 rotation matrix ``R`` aligning vector ``v`` to ``+y`` (``R @ v_hat = e_y``).

    Switches the transverse reference axis from ``+y`` to ``+x`` when ``|v_hat_y| > 0.9``
    to keep the frame well-conditioned near both ``±y`` poles. Smooth almost everywhere on
    ``S^2`` (the roll gauge jumps across ``|v_hat_y| = 0.9``). Vectors with norm ``< eps``
    fall back to ``I_3``.
    """
    if v.shape[-1] != 3:
        raise ValueError(f"Expected vectors with last dim 3, got shape {tuple(v.shape)}")
    if eps <= 0:
        raise ValueError(f"eps must be positive, got {eps}")

    norm = torch.linalg.norm(v, dim=-1, keepdim=True)
    is_zero = norm < eps
    safe_norm = torch.where(is_zero, torch.ones_like(norm), norm)
    ey = v / safe_norm

    ref_y = torch.zeros_like(ey)
    ref_y[..., 1] = 1.0
    ref_x = torch.zeros_like(ey)
    ref_x[..., 0] = 1.0
    near_y = ey[..., 1:2].abs() > 0.9
    ref = torch.where(near_y, ref_x, ref_y)

    # Right-handed basis: ex = normalize(ey x ref), ez = ex x ey  =>  det([ex; ey; ez]) = +1
    ex = torch.cross(ey, ref, dim=-1)
    ex_norm = torch.linalg.norm(ex, dim=-1, keepdim=True)
    ex = ex / torch.where(is_zero, torch.ones_like(ex_norm), ex_norm.clamp_min(eps))
    ez = torch.cross(ex, ey, dim=-1)

    R = torch.stack([ex, ey, ez], dim=-2)
    eye = torch.eye(3, dtype=v.dtype, device=v.device).expand_as(R)
    return torch.where(is_zero.unsqueeze(-1), eye, R)


def yx_to_vector(alpha: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
    """Map Y-then-X polar angles ``(alpha, beta)`` (polar axis ``+y``) to unit 3D vectors."""
    alpha, beta = torch.broadcast_tensors(alpha, beta)
    sb = torch.sin(beta)
    return torch.stack([sb * torch.sin(alpha), torch.cos(beta), sb * torch.cos(alpha)], dim=-1)


def vector_to_yx(xyz: torch.Tensor):
    """Map 3D vectors to Y-then-X polar angles ``(alpha, beta)`` with polar axis ``+y``."""
    u = torch.nn.functional.normalize(xyz, dim=-1)
    beta = torch.acos(u[..., 1].clamp(-1.0, 1.0))
    alpha = torch.atan2(u[..., 0], u[..., 2])
    return alpha, beta


def yxy_to_matrix(alpha: torch.Tensor, beta: torch.Tensor, gamma: torch.Tensor) -> torch.Tensor:
    """Convert Y-X-Y Euler angles ``(alpha, beta, gamma)`` to a 3x3 rotation matrix."""
    alpha, beta, gamma = torch.broadcast_tensors(alpha, beta, gamma)
    return _matrix_y(alpha) @ _matrix_x(beta) @ _matrix_y(gamma)


def matrix_to_yxy(R: torch.Tensor):
    """Convert a 3x3 rotation matrix to Y-X-Y Euler angles ``(alpha, beta, gamma)``."""
    a, b = vector_to_yx(R[..., :, 1])
    R_rem = yxy_to_matrix(a, b, torch.zeros_like(a)).transpose(-1, -2) @ R
    c = torch.atan2(R_rem[..., 0, 2], R_rem[..., 0, 0])
    return a, b, c


def quaternion_to_matrix(q: torch.Tensor) -> torch.Tensor:
    """Convert quaternion ``(w, x, y, z)`` to 3x3 rotation matrix via direct algebraic formula."""
    q = torch.nn.functional.normalize(q, dim=-1)
    w, x, y, z = q.unbind(dim=-1)
    return torch.stack(
        [
            torch.stack([1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)], dim=-1),
            torch.stack([2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)], dim=-1),
            torch.stack([2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)], dim=-1),
        ],
        dim=-2,
    )


def matrix_to_quaternion(R: torch.Tensor) -> torch.Tensor:
    """Convert 3x3 rotation matrix to unit quaternion ``(w, x, y, z)`` via Shepperd's 4-branch method."""
    m00, m01, m02 = R[..., 0, 0], R[..., 0, 1], R[..., 0, 2]
    m10, m11, m12 = R[..., 1, 0], R[..., 1, 1], R[..., 1, 2]
    m20, m21, m22 = R[..., 2, 0], R[..., 2, 1], R[..., 2, 2]

    q_abs_sq = torch.stack(
        [
            1.0 + m00 + m11 + m22,
            1.0 + m00 - m11 - m22,
            1.0 - m00 + m11 - m22,
            1.0 - m00 - m11 + m22,
        ],
        dim=-1,
    )
    best = q_abs_sq.argmax(dim=-1)
    is_best = torch.nn.functional.one_hot(best, num_classes=4).to(dtype=torch.bool)
    # Mask unselected branches to 1.0 BEFORE sqrt so zero/negative entries never produce NaN gradients
    safe_sq = torch.where(is_best, q_abs_sq, torch.ones_like(q_abs_sq))
    q_abs = torch.sqrt(safe_sq)
    denom = 2.0 * q_abs

    branches = torch.stack(
        [
            torch.stack(
                [
                    0.5 * q_abs[..., 0],
                    (m21 - m12) / denom[..., 0],
                    (m02 - m20) / denom[..., 0],
                    (m10 - m01) / denom[..., 0],
                ],
                dim=-1,
            ),
            torch.stack(
                [
                    (m21 - m12) / denom[..., 1],
                    0.5 * q_abs[..., 1],
                    (m01 + m10) / denom[..., 1],
                    (m02 + m20) / denom[..., 1],
                ],
                dim=-1,
            ),
            torch.stack(
                [
                    (m02 - m20) / denom[..., 2],
                    (m01 + m10) / denom[..., 2],
                    0.5 * q_abs[..., 2],
                    (m12 + m21) / denom[..., 2],
                ],
                dim=-1,
            ),
            torch.stack(
                [
                    (m10 - m01) / denom[..., 3],
                    (m02 + m20) / denom[..., 3],
                    (m12 + m21) / denom[..., 3],
                    0.5 * q_abs[..., 3],
                ],
                dim=-1,
            ),
        ],
        dim=-2,
    )
    idx = best.unsqueeze(-1).unsqueeze(-1).expand(*R.shape[:-2], 1, 4)
    q = torch.gather(branches, dim=-2, index=idx).squeeze(-2)
    return torch.nn.functional.normalize(q, dim=-1)


def axis_angle_to_matrix(axis: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """Convert axis-angle to 3x3 rotation matrix via Rodrigues' formula."""
    axis, angle_col = torch.broadcast_tensors(axis, angle[..., None])
    u = torch.nn.functional.normalize(axis, dim=-1)
    ux, uy, uz = u.unbind(dim=-1)
    theta = angle_col[..., 0]
    c, s = torch.cos(theta), torch.sin(theta)
    omc = 1.0 - c
    return torch.stack(
        [
            torch.stack([c + ux * ux * omc, ux * uy * omc - uz * s, ux * uz * omc + uy * s], dim=-1),
            torch.stack([uy * ux * omc + uz * s, c + uy * uy * omc, uy * uz * omc - ux * s], dim=-1),
            torch.stack([uz * ux * omc - uy * s, uz * uy * omc + ux * s, c + uz * uz * omc], dim=-1),
        ],
        dim=-2,
    )


def matrix_to_axis_angle(R: torch.Tensor):
    """Convert 3x3 rotation matrix to ``(axis, angle)``."""
    return _quaternion_to_axis_angle(matrix_to_quaternion(R))


__all__ = [
    "vector_to_yx",
    "yx_to_vector",
    "yxy_to_matrix",
    "matrix_to_yxy",
    "quaternion_to_matrix",
    "matrix_to_quaternion",
    "axis_angle_to_matrix",
    "matrix_to_axis_angle",
    "align_to_y",
    "random_rotation",
]
