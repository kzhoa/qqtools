"""Pure PyTorch Clebsch-Gordan tensor product (``CGTP``) for channel-last tensors ``(..., M, C)``.

Uses prepacked CG matrices, explicit static two-step ``torch.matmul`` contractions
(zero 3-operand ``einsum``, zero ``opt_einsum``, zero FX ``CodeGenMixin``),
fused output accumulation, and a single structured ``(num_paths, ...)`` internal weight parameter.
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Sequence as AbcSequence
from dataclasses import dataclass
from typing import Literal, Sequence

import torch
import torch.nn as nn

from ..core.irreps import Irreps, coupling_paths
from ..core.wigner import wigner_3j

TPMode = Literal["uvu", "uuu", "uvw"]
Weighting = Literal["learned", "external", "none"]

# Static fusion guards for unweighted mode="uvu", c_in2=1:
# cap dense buffer / intermediate workspace and avoid dense matmul on sparse layouts.
_FUSED_MAX_CG_ELEMS = 65536
_FUSED_MAX_INTERMEDIATE_ELEMS = 1600
_FUSED_MIN_DENSITY = 0.20

# Static fusion guards for learned mode="uvw", c_in2=1 (CUDA zero-copy per-output-bucket GEMM):
# cap total dense CG buffer and per-bucket intermediate workspace (d_out * g_count * d1_span).
_UVW_FUSED_MAX_CG_ELEMS = 262144
_UVW_FUSED_MAX_BUCKET_INTER_ELEMS = 4096
_UVW_FP64_SCALAR_MIN_DENSITY = 0.15


@dataclass(frozen=True)
class _CompiledPath:
    i1: int
    i2: int
    i_out: int
    d1: int
    d2: int
    d3: int
    w3j_name: str


@dataclass(frozen=True)
class _UvwBucket:
    g_count: int
    d_out: int
    sl1: slice
    sl2: slice
    d1_span: int
    d2_span: int
    cg_name: str
    widx_name: str
    w_slice: slice | None


def _uniform_channels(irreps: Irreps, name: str) -> int:
    if not irreps:
        raise ValueError(f"{name} must contain at least one irrep block")
    for b in irreps:
        if b.mul == 0:
            raise ValueError(f"{name} contains a zero-multiplicity block ({b}); remove empty blocks first")
    muls = {b.mul for b in irreps}
    if len(muls) > 1:
        raise ValueError(
            f"Channel-last CGTP requires uniform channel width across blocks in {name}, "
            f"got multiplicities {sorted(muls)} from {irreps}"
        )
    return next(iter(muls))


def _magnetic_slices(irreps: Irreps) -> tuple[slice, ...]:
    out: list[slice] = []
    offset = 0
    for _, ir in irreps:
        out.append(slice(offset, offset + ir.dim))
        offset += ir.dim
    return tuple(out)


def _pack_cg(cg: torch.Tensor, mode: TPMode, c_in2: int, d1: int, d2: int, d3: int) -> torch.Tensor:
    """Prepack CG tensor ``(d1, d2, d3)`` into the exact contiguous 2D matrix used by forward."""
    if mode in ("uvu", "uvw") and c_in2 == 1:
        return cg.permute(1, 2, 0).contiguous().view(d2, d3 * d1)
    if mode == "uvw":
        return cg.permute(2, 0, 1).contiguous().view(d3 * d1, d2)
    # uuu, or uvu with c_in2 > 1
    if d1 <= d2:
        return cg.permute(0, 2, 1).contiguous().view(d1 * d3, d2)
    return cg.permute(1, 2, 0).contiguous().view(d2 * d3, d1)


def _contract_uuu(
    a: torch.Tensor,
    b: torch.Tensor,
    cg_pack: torch.Tensor,
    d1: int,
    d2: int,
    d3: int,
) -> torch.Tensor:
    """Two-step matmul contraction ``sum_{i,j} a[..., i, u] * b[..., j, u] * cg[i, j, k] -> (..., k, u)``."""
    if d1 <= d2:
        b_cg = torch.matmul(cg_pack, b).unflatten(-2, (d1, d3))
        return (a.unsqueeze(-2) * b_cg).sum(dim=-3)
    a_cg = torch.matmul(cg_pack, a).unflatten(-2, (d2, d3))
    return (b.unsqueeze(-2) * a_cg).sum(dim=-3)


def _contract_c2_one(
    a: torch.Tensor,
    b: torch.Tensor,
    cg_pack: torch.Tensor,
    d1: int,
    d3: int,
) -> torch.Tensor:
    """Two-step matmul contraction for ``c_in2 == 1``: ``(..., d2) @ (d2, d3*d1) -> (..., d3, d1) @ (..., d1, c_in1)``."""
    M = torch.matmul(b[..., 0], cg_pack).unflatten(-1, (d3, d1))
    return torch.matmul(M, a)


def _contract_uvw(
    a: torch.Tensor,
    b: torch.Tensor,
    cg_pack: torch.Tensor,
    wp: torch.Tensor,
    d1: int,
    d3: int,
) -> torch.Tensor:
    """Two-step matmul contraction for general ``uvw`` (``c_in2 > 1``), directly in ``(k, u, v)`` order."""
    # (d3*d1, d2) @ (..., d2, c_in2) -> (..., d3, d1, c_in2)
    b_cg = torch.matmul(cg_pack, b).unflatten(-2, (d3, d1))
    # (..., 1, c_in1, d1) @ (..., d3, d1, c_in2) -> (..., d3, c_in1, c_in2)
    geom = torch.matmul(a.transpose(-1, -2).unsqueeze(-3), b_cg)
    return torch.matmul(geom.flatten(-2), wp.flatten(-3, -2))


class CGTP(nn.Module):
    """SO(3)/O(3)-equivariant Clebsch-Gordan tensor product on channel-last tensors ``(..., M, C)``.

    Input tensors have shape:
    - ``x1``: ``(..., mdim_in1, c_in1)``
    - ``x2``: ``(..., mdim_in2, c_in2)``
    - output: ``(..., mdim_out, c_out)``

    Note: for strict FP64 precision, construct directly with ``dtype=torch.float64`` rather than
    constructing in FP32 and calling ``.double()`` afterward.

    Parameters
    ----------
    irreps_in1, irreps_in2, irreps_out : Irreps or str
        O(3) representations with uniform positive channel width per tensor.
    mode : {"uvu", "uuu", "uvw"}, default="uvu"
        Channel contraction pattern:
        - ``"uvu"``: preserve ``c_in1`` (requires ``c_out == c_in1``), contract ``c_in2``.
        - ``"uuu"``: elementwise channel pairing (requires ``c_in1 == c_in2 == c_out``).
        - ``"uvw"``: fully connected mixing ``(c_in1, c_in2) -> c_out`` (requires weights).
    weighting : {"learned", "external", "none"}, default="learned"
        Weight ownership:
        - ``"learned"``: module owns a single structured ``self.weight`` of shape ``(num_paths, *path_shape)``.
        - ``"external"``: caller passes flat ``weight`` of shape ``(..., weight_numel)`` to ``forward``.
        - ``"none"``: geometry-only unweighted contraction (``weight_numel == 0``).
    paths : Sequence[tuple[int, int, int]] or None, default=None
        Optional explicit subset of allowed ``(i1, i2, i_out)`` block index triples.
        Defaults to all parity- and triangle-allowed paths from ``qo3.coupling_paths``.
    path_normalization : bool, default=True
        If ``True``, divides each path by ``sqrt(num_paths_to_i_out * fan_in)`` in addition to
        the geometric ``sqrt(2 * l_out + 1)`` factor so unit-variance inputs yield unit-variance
        outputs when ``path_scales`` is ``None`` (or unit-magnitude).
    path_scales : Sequence[float] or None, default=None
        Optional per-path real multiplier (supports signed and zero scalars, e.g., Wigner-6j
        recoupling factors) applied in FP64 to each path's Clebsch-Gordan contraction tensor,
        orthogonal to ``path_normalization`` (zero-scaled paths still count toward
        ``num_paths_to_i_out`` and weight initialization is not rescaled). Must be an ordered
        sequence of finite real numbers matching ``len(self.paths)``. Treated as a construction-time
        configuration (derived CG buffers are non-persistent and not stored in ``state_dict``).
    """

    def __init__(
        self,
        irreps_in1: Irreps | str,
        irreps_in2: Irreps | str,
        irreps_out: Irreps | str,
        *,
        mode: TPMode = "uvu",
        weighting: Weighting = "learned",
        paths: Sequence[tuple[int, int, int]] | None = None,
        path_normalization: bool = True,
        path_scales: Sequence[float] | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        if mode not in ("uvu", "uuu", "uvw"):
            raise ValueError(f"Unknown mode {mode!r}; expected 'uvu', 'uuu', or 'uvw'")
        if weighting not in ("learned", "external", "none"):
            raise ValueError(f"Unknown weighting mode {weighting!r}; expected 'learned', 'external', or 'none'")
        if not isinstance(path_normalization, bool):
            raise TypeError(f"path_normalization must be a bool, got {path_normalization!r}")

        self.irreps_in1 = Irreps(irreps_in1)
        self.irreps_in2 = Irreps(irreps_in2)
        self.irreps_out = Irreps(irreps_out)
        self.mode: TPMode = mode
        self.weighting: Weighting = weighting
        self.path_normalization = path_normalization

        self.c_in1 = _uniform_channels(self.irreps_in1, "irreps_in1")
        self.c_in2 = _uniform_channels(self.irreps_in2, "irreps_in2")
        self.c_out = _uniform_channels(self.irreps_out, "irreps_out")

        if self.mode == "uvu" and self.c_out != self.c_in1:
            raise ValueError(f"mode='uvu' requires c_out == c_in1, got c_in1={self.c_in1}, c_out={self.c_out}")
        if self.mode == "uuu" and not (self.c_in1 == self.c_in2 == self.c_out):
            raise ValueError(
                f"mode='uuu' requires c_in1 == c_in2 == c_out, got ({self.c_in1}, {self.c_in2}, {self.c_out})"
            )
        if self.mode == "uvw" and weighting == "none":
            raise ValueError("mode='uvw' requires weighting ('learned' or 'external')")
        if self.mode == "uvu" and weighting == "none" and self.c_in2 != 1:
            raise ValueError(f"Unweighted mode='uvu' requires c_in2 == 1, got c_in2={self.c_in2}")

        self._slices_in1 = _magnetic_slices(self.irreps_in1)
        self._slices_in2 = _magnetic_slices(self.irreps_in2)
        self._slices_out = _magnetic_slices(self.irreps_out)
        self.mdim_in1 = sum(ir.dim for _, ir in self.irreps_in1)
        self.mdim_in2 = sum(ir.dim for _, ir in self.irreps_in2)
        self.mdim_out = sum(ir.dim for _, ir in self.irreps_out)

        allowed = tuple(coupling_paths(self.irreps_in1, self.irreps_in2, self.irreps_out))
        if paths is None:
            raw_paths = allowed
        else:
            allowed_set = set(allowed)
            raw_paths = tuple(tuple(p) for p in paths)
            for p in raw_paths:
                if p not in allowed_set:
                    raise ValueError(f"Path {p} is not allowed by O(3) selection rules")
        if not raw_paths:
            raise ValueError(
                f"No O(3)-allowed coupling paths exist for {self.irreps_in1} x {self.irreps_in2} -> {self.irreps_out}"
            )

        self.paths: tuple[tuple[int, int, int], ...] = raw_paths
        self.num_paths = len(raw_paths)

        if path_scales is None:
            self.path_scales: tuple[float, ...] | None = None
        else:
            if not isinstance(path_scales, AbcSequence) or isinstance(path_scales, (str, bytes, bytearray)):
                raise TypeError(
                    f"path_scales must be an ordered sequence of finite real numbers, got {type(path_scales).__name__}"
                )
            raw_scales = tuple(path_scales)
            if len(raw_scales) != self.num_paths:
                raise ValueError(f"Expected {self.num_paths} path_scales matching paths, got {len(raw_scales)}")
            parsed_scales: list[float] = []
            for idx, s in enumerate(raw_scales):
                if isinstance(s, bool) or not isinstance(s, numbers.Real):
                    raise TypeError(f"path_scales[{idx}] must be a real number, got {type(s).__name__} {s!r}")
                val = float(s)
                if not math.isfinite(val):
                    raise ValueError(f"path_scales[{idx}] must be finite, got {s!r}")
                parsed_scales.append(val)
            self.path_scales = tuple(parsed_scales)

        has_weight = weighting != "none"
        path_fan_in = {"uvw": self.c_in1 * self.c_in2, "uvu": self.c_in2, "uuu": 1}[self.mode]
        count_per_out: dict[int, int] = {}
        for _, _, k in raw_paths:
            count_per_out[k] = count_per_out.get(k, 0) + 1

        target_dtype = dtype or torch.get_default_dtype()
        target_device = torch.empty((), device=device).device
        dense_elems = self.mdim_in2 * self.mdim_out * self.mdim_in1
        inter_elems = self.mdim_out * self.mdim_in1
        active_elems = sum(
            self.irreps_in1[i1].ir.dim * self.irreps_in2[i2].ir.dim * self.irreps_out[i_out].ir.dim
            for i1, i2, i_out in set(raw_paths)
        )
        self._use_fused_c2_one = (
            self.mode == "uvu"
            and self.c_in2 == 1
            and not has_weight
            and self.num_paths > 1
            and dense_elems <= _FUSED_MAX_CG_ELEMS
            and inter_elems <= _FUSED_MAX_INTERMEDIATE_ELEMS
            and active_elems >= _FUSED_MIN_DENSITY * dense_elems
        )
        compiled: list[_CompiledPath] = []
        path_alphas: list[float] = []
        registered: dict[tuple[int, int, int, float], str] = {}
        fused_cg: torch.Tensor | None = None
        if self._use_fused_c2_one:
            with torch.inference_mode(False):
                fused_cg = torch.zeros((self.mdim_in2, self.mdim_out, self.mdim_in1), dtype=torch.float64, device="cpu")

        for path_idx, (i1, i2, i_out) in enumerate(raw_paths):
            l1 = self.irreps_in1[i1].ir.l
            l2 = self.irreps_in2[i2].ir.l
            l3 = self.irreps_out[i_out].ir.l
            d1, d2, d3 = 2 * l1 + 1, 2 * l2 + 1, 2 * l3 + 1

            alpha = math.sqrt(d3)
            if path_normalization:
                denom = count_per_out[i_out] * (path_fan_in if has_weight else 1)
                alpha /= math.sqrt(denom)
            if self.path_scales is not None:
                alpha *= self.path_scales[path_idx]
            if not math.isfinite(alpha):
                raise ValueError(
                    f"Scaled CG normalization factor for path {path_idx} overflowed FP64 (alpha={alpha!r})"
                )
            path_alphas.append(alpha)

            if self._use_fused_c2_one:
                assert fused_cg is not None
                with torch.inference_mode(False):
                    cg = wigner_3j(l1, l2, l3, dtype=torch.float64, device="cpu")
                    sl1 = self._slices_in1[i1]
                    sl2 = self._slices_in2[i2]
                    sl3 = self._slices_out[i_out]
                    fused_cg[sl2, sl3, sl1] += alpha * cg.permute(1, 2, 0)
                w3j_name = "_cg_fused"
            else:
                buf_key = (l1, l2, l3, alpha)
                w3j_name = registered.get(buf_key, "")
                if not w3j_name:
                    w3j_name = f"_w3j_{l1}_{l2}_{l3}_p{path_idx}"
                    with torch.inference_mode(False):
                        cg = wigner_3j(l1, l2, l3, dtype=torch.float64, device="cpu") * alpha
                        cg_packed_cpu = _pack_cg(cg, self.mode, self.c_in2, d1, d2, d3).to(dtype=target_dtype)
                        if not torch.isfinite(cg_packed_cpu).all():
                            raise ValueError(
                                f"Scaled CG buffer for path {path_idx} is not finite in target dtype {target_dtype}"
                            )
                        cg_packed = cg_packed_cpu.to(device=target_device)
                    self.register_buffer(w3j_name, cg_packed, persistent=False)
                    registered[buf_key] = w3j_name

            compiled.append(
                _CompiledPath(
                    i1=i1,
                    i2=i2,
                    i_out=i_out,
                    d1=d1,
                    d2=d2,
                    d3=d3,
                    w3j_name=w3j_name,
                )
            )

        if self._use_fused_c2_one:
            assert fused_cg is not None
            with torch.inference_mode(False):
                fused_2d_cpu = (
                    fused_cg.reshape(self.mdim_in2, self.mdim_out * self.mdim_in1).contiguous().to(dtype=target_dtype)
                )
                if not torch.isfinite(fused_2d_cpu).all():
                    raise ValueError(f"Fused CG buffer is not finite in target dtype {target_dtype}")
                fused_2d = fused_2d_cpu.to(device=target_device)
            self.register_buffer("_cg_fused", fused_2d, persistent=False)

        self._paths: tuple[_CompiledPath, ...] = tuple(compiled)

        # Static per-output-bucket zero-copy GEMM plan for shared-weight mode="uvw", c_in2=1 on CUDA.
        self._use_fused_uvw_c2_one = False
        self._uvw_allow_fp64 = True
        self._uvw_buckets: tuple[_UvwBucket, ...] = ()
        if self.mode == "uvw" and self.c_in2 == 1 and self.weighting in ("learned", "external") and self.num_paths > 1:
            by_out: list[list[int]] = [[] for _ in range(len(self.irreps_out))]
            for p_idx, (_, _, i_out) in enumerate(raw_paths):
                by_out[i_out].append(p_idx)
            max_g = max((len(ps) for ps in by_out), default=0)
            if max_g > 1:
                bucket_specs = []
                uvw_cg_elems = 0
                uvw_max_bucket_inter = 0
                uvw_active_elems = 0
                for i_out, p_indices in enumerate(by_out):
                    d_out = self.irreps_out[i_out].ir.dim
                    g_count = len(p_indices)
                    if g_count == 0:
                        bucket_specs.append((i_out, p_indices, d_out, 0, 0, 0, 0))
                        continue
                    s1 = min(self._slices_in1[raw_paths[p][0]].start for p in p_indices)
                    e1 = max(self._slices_in1[raw_paths[p][0]].stop for p in p_indices)
                    s2 = min(self._slices_in2[raw_paths[p][1]].start for p in p_indices)
                    e2 = max(self._slices_in2[raw_paths[p][1]].stop for p in p_indices)
                    d1_span, d2_span = e1 - s1, e2 - s2
                    inter_b = d_out * g_count * d1_span
                    uvw_cg_elems += d2_span * inter_b
                    uvw_max_bucket_inter = max(uvw_max_bucket_inter, inter_b)
                    for p in p_indices:
                        i1, i2, _ = raw_paths[p]
                        uvw_active_elems += self.irreps_in1[i1].ir.dim * self.irreps_in2[i2].ir.dim * d_out
                    bucket_specs.append((i_out, p_indices, d_out, s1, e1, s2, e2))

                uvw_density = uvw_active_elems / max(1, uvw_cg_elems)
                if (
                    uvw_cg_elems <= _UVW_FUSED_MAX_CG_ELEMS
                    and uvw_max_bucket_inter <= _UVW_FUSED_MAX_BUCKET_INTER_ELEMS
                ):
                    self._use_fused_uvw_c2_one = True
                    self._uvw_allow_fp64 = not (self.mdim_out == 1 and uvw_density < _UVW_FP64_SCALAR_MIN_DENSITY)
                    built_buckets: list[_UvwBucket] = []
                    for i_out, p_indices, d_out, s1, e1, s2, e2 in bucket_specs:
                        g_count = len(p_indices)
                        if g_count == 0:
                            built_buckets.append(_UvwBucket(0, d_out, slice(0, 0), slice(0, 0), 0, 0, "", "", None))
                            continue
                        d1_span, d2_span = e1 - s1, e2 - s2
                        with torch.inference_mode(False):
                            c_tensor = torch.zeros(
                                (d2_span, d_out, g_count, d1_span), dtype=torch.float64, device="cpu"
                            )
                            for g_idx, p_idx in enumerate(p_indices):
                                i1, i2, _ = raw_paths[p_idx]
                                l1 = self.irreps_in1[i1].ir.l
                                l2 = self.irreps_in2[i2].ir.l
                                l3 = self.irreps_out[i_out].ir.l
                                cg = wigner_3j(l1, l2, l3, dtype=torch.float64, device="cpu") * path_alphas[p_idx]
                                sl1 = self._slices_in1[i1]
                                sl2 = self._slices_in2[i2]
                                c_tensor[
                                    sl2.start - s2 : sl2.stop - s2,
                                    :,
                                    g_idx,
                                    sl1.start - s1 : sl1.stop - s1,
                                ] += cg.permute(1, 2, 0)
                            c_mat_cpu = (
                                c_tensor.reshape(d2_span, d_out * g_count * d1_span).contiguous().to(dtype=target_dtype)
                            )
                            if not torch.isfinite(c_mat_cpu).all():
                                raise ValueError(
                                    f"Fused UVW CG buffer for output block {i_out} is not finite in target dtype {target_dtype}"
                                )
                            c_mat = c_mat_cpu.to(device=target_device)
                            widx_tensor = (
                                None
                                if p_indices == list(range(p_indices[0], p_indices[0] + g_count))
                                else torch.tensor(p_indices, dtype=torch.long, device=target_device)
                            )
                        cg_name = f"_uvw_c_mat_{i_out}"
                        self.register_buffer(cg_name, c_mat, persistent=False)
                        widx_name = f"_uvw_widx_{i_out}"
                        w_slice = slice(p_indices[0], p_indices[0] + g_count) if widx_tensor is None else None
                        if widx_tensor is not None:
                            self.register_buffer(widx_name, widx_tensor, persistent=False)
                        built_buckets.append(
                            _UvwBucket(
                                g_count=g_count,
                                d_out=d_out,
                                sl1=slice(s1, e1),
                                sl2=slice(s2, e2),
                                d1_span=d1_span,
                                d2_span=d2_span,
                                cg_name=cg_name,
                                widx_name=widx_name,
                                w_slice=w_slice,
                            )
                        )
                    self._uvw_buckets = tuple(built_buckets)

        if has_weight:
            self.path_shape: tuple[int, ...] = {
                "uuu": (self.c_in1,),
                "uvu": (self.c_in1, self.c_in2),
                "uvw": (self.c_in1, self.c_in2, self.c_out),
            }[self.mode]
            self.weight_shape: tuple[int, ...] = (self.num_paths, *self.path_shape)
            self.weight_numel = math.prod(self.weight_shape)
        else:
            self.path_shape = ()
            self.weight_shape = ()
            self.weight_numel = 0

        if weighting == "learned":
            self.weight = nn.Parameter(torch.empty(self.weight_shape, device=target_device, dtype=target_dtype))
            self.reset_parameters()
        else:
            self.register_parameter("weight", None)

    def reset_parameters(self) -> None:
        if self.weight is not None:
            nn.init.normal_(self.weight)

    def _resolve_weight(self, weight: torch.Tensor | None) -> torch.Tensor | None:
        if self.weighting == "external":
            if weight is None:
                raise ValueError("weight tensor must be provided when weighting='external'")
            if weight.ndim == 0 or weight.shape[-1] != self.weight_numel:
                raise ValueError(f"Expected weight shape (..., {self.weight_numel}), got {tuple(weight.shape)}")
            return weight.unflatten(-1, self.weight_shape)
        if weight is not None:
            raise ValueError(f"Cannot pass external weight when weighting={self.weighting!r}")
        return self.weight

    def _forward_fused_uvw_c2_one(
        self,
        x1_b: torch.Tensor,
        x2_b: torch.Tensor,
        w_struct: torch.Tensor,
        lead: tuple[int, ...],
    ) -> torch.Tensor:
        x1_f = x1_b.reshape(-1, self.mdim_in1, self.c_in1)
        x2_f = x2_b.reshape(-1, self.mdim_in2)
        z = x1_f.shape[0]
        w_all = w_struct.squeeze(-2)

        out_parts: list[torch.Tensor | None] = []
        out_dtype = x1_f.dtype
        for b in self._uvw_buckets:
            if b.g_count == 0:
                out_parts.append(None)
                continue
            x1_sub = x1_f if b.d1_span == self.mdim_in1 else x1_f[:, b.sl1, :]
            x2_sub = x2_f if b.d2_span == self.mdim_in2 else x2_f[:, b.sl2]
            buf = getattr(self, b.cg_name)
            c_mat = buf if buf.dtype == x2_sub.dtype else buf.to(dtype=x2_sub.dtype)
            m_b = torch.matmul(x2_sub, c_mat).reshape(z, b.d_out * b.g_count, b.d1_span)
            xx_b = torch.bmm(m_b, x1_sub)
            w_b = w_all[b.w_slice] if b.w_slice is not None else w_all.index_select(0, getattr(self, b.widx_name))
            y_b = torch.matmul(
                xx_b.reshape(z * b.d_out, b.g_count * self.c_in1),
                w_b.reshape(b.g_count * self.c_in1, self.c_out),
            ).reshape(z, b.d_out, self.c_out)
            out_dtype = y_b.dtype
            out_parts.append(y_b)

        filled = [
            x1_f.new_zeros((z, b.d_out, self.c_out), dtype=out_dtype) if part is None else part
            for part, b in zip(out_parts, self._uvw_buckets)
        ]
        out = torch.cat(filled, dim=1) if len(filled) > 1 else filled[0]
        return out.reshape(*lead, self.mdim_out, self.c_out)

    def forward(
        self,
        x1: torch.Tensor,
        x2: torch.Tensor,
        weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if x1.ndim < 2 or x1.shape[-2] != self.mdim_in1 or x1.shape[-1] != self.c_in1:
            raise ValueError(f"Expected x1 shape (..., {self.mdim_in1}, {self.c_in1}), got {tuple(x1.shape)}")
        if x2.ndim < 2 or x2.shape[-2] != self.mdim_in2 or x2.shape[-1] != self.c_in2:
            raise ValueError(f"Expected x2 shape (..., {self.mdim_in2}, {self.c_in2}), got {tuple(x2.shape)}")

        w_struct = self._resolve_weight(weight)
        lead = torch.broadcast_shapes(x1.shape[:-2], x2.shape[:-2])
        if w_struct is not None:
            w_rank = len(self.weight_shape)
            lead = torch.broadcast_shapes(lead, w_struct.shape[:-w_rank])
        x1_b = x1.expand(*lead, self.mdim_in1, self.c_in1)
        x2_b = x2.expand(*lead, self.mdim_in2, self.c_in2)

        if self._use_fused_c2_one:
            cg_fused = self._cg_fused if self._cg_fused.dtype == x1_b.dtype else self._cg_fused.to(dtype=x1_b.dtype)
            m = torch.matmul(x2_b[..., 0], cg_fused).unflatten(-1, (self.mdim_out, self.mdim_in1))
            return torch.matmul(m, x1_b)

        # qq:
        # Zero-copy per-output-bucket 2D GEMM fast path for shared-weight mode="uvw", c_in2=1 on CUDA:
        # lays out each output block's CG rows as (m_out, g) with tight [s1:e1]/[s2:e2] spans so bmm
        # output reshapes zero-copy into a single (Z*d_out, g*C_in) @ (g*C_in, C_out) GEMM (~1.1x-12.0x
        # faster on H800 FP32, ~1.0x-3.7x on FP64, Peak VRAM ~0.52x-1.53x vs pathwise loop; CPU stays
        # on the pathwise loop to avoid L2-cache BmmBackward regressions).
        # See `perf/speed/qo3/ab_cgtp_uvw.py` for benchmark details.
        if (
            self._use_fused_uvw_c2_one
            and x1_b.is_cuda
            and w_struct is not None
            and w_struct.ndim == len(self.weight_shape)
            and (self._uvw_allow_fp64 or x1_b.dtype != torch.float64)
        ):
            return self._forward_fused_uvw_c2_one(x1_b, x2_b, w_struct, lead)

        path_weights = w_struct.unbind(dim=-len(self.weight_shape)) if w_struct is not None else None

        in1_blocks = [x1_b[..., sl, :] for sl in self._slices_in1]
        in2_blocks = [x2_b[..., sl, :] for sl in self._slices_in2]
        accum: list[torch.Tensor | None] = [None] * len(self.irreps_out)

        for idx, p in enumerate(self._paths):
            a = in1_blocks[p.i1]
            b = in2_blocks[p.i2]
            buf = getattr(self, p.w3j_name)
            cg_pack = buf if buf.dtype == a.dtype else buf.to(dtype=a.dtype)
            wp = path_weights[idx] if path_weights is not None else None

            if self.mode == "uvu":
                if self.c_in2 == 1:
                    val = _contract_c2_one(a, b, cg_pack, p.d1, p.d3)
                    if wp is not None:
                        val = val * wp[..., :, 0].unsqueeze(-2)
                else:
                    assert wp is not None
                    b_proj = torch.matmul(b, wp.transpose(-1, -2))
                    val = _contract_uuu(a, b_proj, cg_pack, p.d1, p.d2, p.d3)
            elif self.mode == "uvw":
                assert wp is not None
                if self.c_in2 == 1:
                    geom = _contract_c2_one(a, b, cg_pack, p.d1, p.d3)
                    val = torch.matmul(geom, wp[..., :, 0, :])
                else:
                    val = _contract_uvw(a, b, cg_pack, wp, p.d1, p.d3)
            else:  # uuu
                val = _contract_uuu(a, b, cg_pack, p.d1, p.d2, p.d3)
                if wp is not None:
                    val = val * wp.unsqueeze(-2)

            prev = accum[p.i_out]
            accum[p.i_out] = val if prev is None else prev + val

        out_dtype = x1.dtype
        for val in accum:
            if val is not None:
                out_dtype = val.dtype
                break
        out_blocks = [
            x1.new_zeros((*lead, ir_out.dim, self.c_out), dtype=out_dtype) if val is None else val
            for val, (_, ir_out) in zip(accum, self.irreps_out)
        ]
        return torch.cat(out_blocks, dim=-2)

    def extra_repr(self) -> str:
        scales_part = f", path_scales={self.path_scales!r}" if self.path_scales is not None else ""
        return (
            f"{self.irreps_in1} x {self.irreps_in2} -> {self.irreps_out}, "
            f"mode={self.mode!r}, weighting={self.weighting!r}, "
            f"paths={self.num_paths}, weight_shape={self.weight_shape}{scales_part}"
        )


__all__ = ["CGTP"]
