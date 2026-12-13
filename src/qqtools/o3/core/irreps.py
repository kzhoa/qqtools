"""Irreducible representations of O(3): ``Irrep``, ``IrrepBlock``, ``Irreps``, and ``coupling_paths``."""

from __future__ import annotations

import collections
import functools
from typing import Iterable, Iterator, Literal

import torch

from .wigner import _wigner_D_blocks, wigner_D, wigner_D_yxy


def _direct_sum(*matrices: torch.Tensor) -> torch.Tensor:
    front = matrices[0].shape[:-2]
    m = sum(x.size(-2) for x in matrices)
    n = sum(x.size(-1) for x in matrices)
    out_dtype = functools.reduce(torch.promote_types, (x.dtype for x in matrices))
    out = matrices[0].new_zeros((*front, m, n), dtype=out_dtype)
    i = j = 0
    for mat in matrices:
        mi, ni = mat.shape[-2:]
        out[..., i : i + mi, j : j + ni] = mat
        i += mi
        j += ni
    return out


def _parse_parity(p: int | str) -> int:
    if isinstance(p, str):
        if p == "e":
            return 1
        if p == "o":
            return -1
        raise ValueError(f"Parity string must be 'e' or 'o', got {p!r}")
    if p in (1, -1) and not isinstance(p, bool):
        return int(p)
    raise ValueError(f"Parity must be 1, -1, 'e', or 'o', got {p!r}")


class Irrep(tuple):
    """Single irreducible representation ``(l, p)`` of O(3) with degree ``l >= 0`` and parity ``p in {+1, -1}``."""

    def __new__(cls, l: int | str | tuple | Irrep, p: int | str | None = None):
        if p is None:
            if isinstance(l, Irrep):
                return l
            if isinstance(l, str):
                s = l.strip()
                if len(s) < 2 or s[-1] not in ("e", "o", "y"):
                    raise ValueError(f"Cannot parse Irrep from string {l!r}")
                deg = int(s[:-1])
                par = (-1) ** deg if s[-1] == "y" else _parse_parity(s[-1])
            elif isinstance(l, tuple) and len(l) == 2:
                deg, par = l[0], _parse_parity(l[1])
            else:
                raise ValueError(f"Cannot construct Irrep from {l!r}")
        else:
            deg, par = l, _parse_parity(p)

        if not isinstance(deg, int) or isinstance(deg, bool) or deg < 0:
            raise ValueError(f"Irrep degree l must be a nonnegative integer, got {deg!r}")
        return super().__new__(cls, (deg, par))

    @property
    def l(self) -> int:
        return self[0]

    @property
    def p(self) -> int:
        return self[1]

    @property
    def dim(self) -> int:
        return 2 * self[0] + 1

    def is_scalar(self) -> bool:
        return self[0] == 0 and self[1] == 1

    def __str__(self) -> str:
        return f"{self[0]}{'e' if self[1] == 1 else 'o'}"

    def __repr__(self) -> str:
        return str(self)

    def __lt__(self, other) -> bool:
        other = Irrep(other)
        return (self[0], -self[1]) < (other[0], -other[1])

    def __gt__(self, other) -> bool:
        other = Irrep(other)
        return (self[0], -self[1]) > (other[0], -other[1])

    def __mul__(self, other) -> tuple[Irrep, ...]:
        other = Irrep(other)
        p_out = self.p * other.p
        return tuple(Irrep(l_out, p_out) for l_out in range(abs(self.l - other.l), self.l + other.l + 1))

    def __rmul__(self, other: int) -> Irreps:
        if isinstance(other, int) and not isinstance(other, bool):
            return Irreps([(other, self)])
        return NotImplemented

    def __add__(self, other) -> Irreps:
        return Irreps(self) + Irreps(other)

    def __radd__(self, other) -> Irreps:
        return Irreps(other) + Irreps(self)

    def D_yxy(
        self,
        alpha: torch.Tensor,
        beta: torch.Tensor,
        gamma: torch.Tensor,
        inversion: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if inversion is not None:
            alpha, beta, gamma, inversion = torch.broadcast_tensors(alpha, beta, gamma, inversion)
        D = wigner_D_yxy(self.l, alpha, beta, gamma)
        if inversion is not None and self.p == -1:
            sign = ((-1) ** inversion).to(dtype=D.dtype, device=D.device)
            D = D * sign[..., None, None]
        return D

    def D(self, R: torch.Tensor) -> torch.Tensor:
        det = torch.det(R)
        inv = (det < 0).to(dtype=torch.long)
        R_proper = R * torch.where(det < 0, -1.0, 1.0).to(R.dtype)[..., None, None]
        D = wigner_D(self.l, R_proper)
        if self.p == -1:
            sign = ((-1) ** inv).to(dtype=D.dtype, device=D.device)
            D = D * sign[..., None, None]
        return D


class IrrepBlock(tuple):
    """Multiplicity-irrep block ``(mul, ir)`` supporting tuple unpacking and ``.mul`` / ``.ir`` / ``.dim``."""

    def __new__(cls, mul: int, ir: Irrep | str | tuple | None = None):
        if ir is None:
            mul, ir = mul
        if not isinstance(mul, int) or isinstance(mul, bool) or mul < 0:
            raise ValueError(f"Multiplicity must be a nonnegative integer, got {mul!r}")
        return super().__new__(cls, (mul, Irrep(ir)))

    @property
    def mul(self) -> int:
        return self[0]

    @property
    def ir(self) -> Irrep:
        return self[1]

    @property
    def dim(self) -> int:
        return self[0] * self[1].dim

    def __str__(self) -> str:
        return f"{self[0]}x{self[1]}"

    def __repr__(self) -> str:
        return str(self)


_SortResult = collections.namedtuple("_SortResult", ["irreps", "inverse", "indices"])


class Irreps(tuple):
    """Direct sum of O(3) irreducible representation blocks, e.g. ``Irreps('128x0e + 64x1o')``."""

    def __new__(cls, irreps=None):
        if isinstance(irreps, Irreps):
            return irreps
        items: list[IrrepBlock] = []
        if irreps is None:
            pass
        elif isinstance(irreps, Irrep):
            items.append(IrrepBlock(1, irreps))
        elif isinstance(irreps, str):
            text = irreps.strip()
            if text:
                for token in text.split("+"):
                    tok = token.strip()
                    if not tok:
                        raise ValueError(f"Empty term in Irreps string {irreps!r}")
                    if "x" in tok:
                        mul_s, ir_s = tok.split("x", 1)
                        items.append(IrrepBlock(int(mul_s.strip()), Irrep(ir_s.strip())))
                    else:
                        items.append(IrrepBlock(1, Irrep(tok)))
        elif isinstance(irreps, Iterable):
            for elem in irreps:
                if isinstance(elem, IrrepBlock):
                    items.append(elem)
                elif isinstance(elem, Irrep):
                    items.append(IrrepBlock(1, elem))
                elif isinstance(elem, str):
                    items.extend(Irreps(elem))
                elif isinstance(elem, tuple) and len(elem) == 2:
                    items.append(IrrepBlock(elem[0], elem[1]))
                else:
                    raise ValueError(f"Invalid element {elem!r} in Irreps({irreps!r})")
        else:
            raise ValueError(f"Cannot construct Irreps from {irreps!r}")
        return super().__new__(cls, items)

    @classmethod
    def from_degrees(
        cls,
        degrees: Iterable[int],
        *,
        channels: int = 1,
        parity: Literal["polar", "even", "axial"] = "polar",
    ) -> Irreps:
        """Construct uniform-channel irreps for an explicit sequence of degrees.

        Parameters
        ----------
        degrees : Iterable[int]
            Nonnegative integer spherical-harmonic degrees in order.
        channels : int, default=1
            Channel multiplicity shared across every degree block.
        parity : {"polar", "even", "axial"}, default="polar"
            Parity pattern:
            - ``"polar"``: ``p_l = (-1)**l`` (``0e, 1o, 2e, ...``; standard polar / spherical-harmonic parity).
            - ``"even"``: ``p_l = +1`` (``0e, 1e, 2e, ...``; all even / SO(3) without inversion sign).
            - ``"axial"``: ``p_l = (-1)**(l + 1)`` (``0o, 1e, 2o, ...``; pseudotensor / axial parity).
        """
        if not isinstance(channels, int) or isinstance(channels, bool) or channels <= 0:
            raise ValueError(f"Expected positive integer channels, got {channels!r}")
        deg_tuple = tuple(degrees)
        if any(not isinstance(l, int) or isinstance(l, bool) or l < 0 for l in deg_tuple):
            raise ValueError(f"Expected nonnegative integer degrees, got {deg_tuple!r}")
        if parity == "polar":
            return cls([(channels, Irrep(l, (-1) ** l)) for l in deg_tuple])
        if parity == "even":
            return cls([(channels, Irrep(l, 1)) for l in deg_tuple])
        if parity == "axial":
            return cls([(channels, Irrep(l, (-1) ** (l + 1))) for l in deg_tuple])
        raise ValueError(f"Unknown parity {parity!r}; expected 'polar', 'even', or 'axial'")

    @classmethod
    def from_lmax(
        cls,
        lmax: int,
        *,
        channels: int = 1,
        parity: Literal["polar", "even", "axial"] = "polar",
    ) -> Irreps:
        """Construct uniform-channel irreps for degrees ``0..lmax``.

        Parameters
        ----------
        lmax : int
            Maximum spherical-harmonic degree (inclusive).
        channels : int, default=1
            Channel multiplicity shared across every degree ``0..lmax``.
        parity : {"polar", "even", "axial"}, default="polar"
            Parity pattern:
            - ``"polar"``: ``p_l = (-1)**l`` (``0e, 1o, 2e, ...``; standard polar / spherical-harmonic parity).
            - ``"even"``: ``p_l = +1`` (``0e, 1e, 2e, ...``; all even / SO(3) without inversion sign).
            - ``"axial"``: ``p_l = (-1)**(l + 1)`` (``0o, 1e, 2o, ...``; pseudotensor / axial parity).
        """
        if not isinstance(lmax, int) or isinstance(lmax, bool) or lmax < 0:
            raise ValueError(f"Expected nonnegative integer lmax, got {lmax!r}")
        return cls.from_degrees(range(lmax + 1), channels=channels, parity=parity)

    def __str__(self) -> str:
        return "+".join(str(b) for b in self)

    def __repr__(self) -> str:
        return str(self)

    def __getitem__(self, i):
        res = super().__getitem__(i)
        return Irreps(res) if isinstance(i, slice) else res

    def __contains__(self, ir) -> bool:
        try:
            target = Irrep(ir)
        except ValueError:
            return False
        return any(block.ir == target for block in self)

    def __add__(self, other) -> Irreps:
        return Irreps(tuple(self) + tuple(Irreps(other)))

    def __radd__(self, other) -> Irreps:
        return Irreps(other) + self

    def __mul__(self, other: int) -> Irreps:
        if isinstance(other, int) and not isinstance(other, bool):
            return Irreps(tuple(self) * other)
        return NotImplemented

    def __rmul__(self, other: int) -> Irreps:
        if isinstance(other, int) and not isinstance(other, bool):
            return Irreps(tuple(self) * other)
        return NotImplemented

    @property
    def dim(self) -> int:
        return sum(b.dim for b in self)

    @property
    def num_irreps(self) -> int:
        return sum(b.mul for b in self)

    @property
    def degrees(self) -> list[int]:
        return [ir.l for mul, ir in self for _ in range(mul)]

    @property
    def lmax(self) -> int:
        if not self:
            raise ValueError("Cannot get lmax of empty Irreps")
        return max(ir.l for _, ir in self)

    @property
    def magnetic_dims(self) -> tuple[int, ...]:
        """Block widths on the magnetic axis when channels occupy a separate axis."""
        return tuple(ir.dim for _, ir in self)

    def count(self, ir) -> int:
        target = Irrep(ir)
        return sum(mul for mul, cur in self if cur == target)

    def flat_slices(self) -> list[slice]:
        """Flat representation slices (each block has width ``mul * (2l + 1)``)."""
        out: list[slice] = []
        offset = 0
        for block in self:
            out.append(slice(offset, offset + block.dim))
            offset += block.dim
        return out

    def with_channels(self, channels: int) -> Irreps:
        """Return a new ``Irreps`` with every block's multiplicity set to ``channels``."""
        if not isinstance(channels, int) or isinstance(channels, bool) or channels < 0:
            raise ValueError(f"Expected nonnegative integer channels, got {channels!r}")
        return Irreps([(channels, ir) for _, ir in self])

    def simplify(self) -> Irreps:
        out: list[IrrepBlock] = []
        for mul, ir in self:
            if mul == 0:
                continue
            if out and out[-1].ir == ir:
                out[-1] = IrrepBlock(out[-1].mul + mul, ir)
            else:
                out.append(IrrepBlock(mul, ir))
        return Irreps(out)

    def sort(self) -> _SortResult:
        indexed = sorted(((ir, i, mul) for i, (mul, ir) in enumerate(self)), key=lambda x: (x[0], x[1]))
        inv = tuple(i for _, i, _ in indexed)
        p = tuple(inv.index(i) for i in range(len(inv)))
        return _SortResult(Irreps([(mul, ir) for ir, _, mul in indexed]), p, inv)

    def regroup(self) -> Irreps:
        return self.sort().irreps.simplify()

    def D_yxy(
        self,
        alpha: torch.Tensor,
        beta: torch.Tensor,
        gamma: torch.Tensor,
        inversion: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if inversion is not None:
            alpha, beta, gamma, inversion = torch.broadcast_tensors(alpha, beta, gamma, inversion)
        else:
            alpha, beta, gamma = torch.broadcast_tensors(alpha, beta, gamma)
        d_by_ir: dict[Irrep, torch.Tensor] = {}
        blocks: list[torch.Tensor] = []
        for mul, ir in self:
            if mul == 0:
                continue
            d_ir = d_by_ir.get(ir)
            if d_ir is None:
                d_ir = ir.D_yxy(alpha, beta, gamma, inversion)
                d_by_ir[ir] = d_ir
            blocks.extend([d_ir] * mul)
        if not blocks:
            common_dtype = torch.promote_types(alpha.dtype, torch.promote_types(beta.dtype, gamma.dtype))
            if not common_dtype.is_floating_point:
                common_dtype = torch.get_default_dtype()
            tensors = (alpha, beta, gamma) if inversion is None else (alpha, beta, gamma, inversion)
            shape = torch.broadcast_shapes(*(t.shape for t in tensors))
            return torch.empty((*shape, 0, 0), dtype=common_dtype, device=alpha.device)
        return _direct_sum(*blocks)

    def D(self, R: torch.Tensor) -> torch.Tensor:
        det = torch.det(R)
        inv = (det < 0).to(dtype=torch.long)
        R_proper = R * torch.where(det < 0, -1.0, 1.0).to(R.dtype)[..., None, None]
        active_degrees = {ir.l for mul, ir in self if mul > 0}
        if not active_degrees:
            return torch.empty((*R.shape[:-2], 0, 0), dtype=R.dtype, device=R.device)
        d_by_l = _wigner_D_blocks(active_degrees, R_proper)
        d_by_ir: dict[Irrep, torch.Tensor] = {}
        blocks: list[torch.Tensor] = []
        for mul, ir in self:
            if mul == 0:
                continue
            d_ir = d_by_ir.get(ir)
            if d_ir is None:
                d_ir = d_by_l[ir.l].to(dtype=R.dtype)
                if ir.p == -1:
                    sign = ((-1) ** inv).to(dtype=d_ir.dtype, device=d_ir.device)
                    d_ir = d_ir * sign[..., None, None]
                d_by_ir[ir] = d_ir
            blocks.extend([d_ir] * mul)
        return _direct_sum(*blocks)


def coupling_paths(left: Irreps, right: Irreps, output: Irreps) -> Iterator[tuple[int, int, int]]:
    """Yield allowed block index triples ``(i, j, k)`` in input-major, then output order."""
    for i, (_, first) in enumerate(left):
        for j, (_, second) in enumerate(right):
            allowed = set(first * second)
            for k, (_, target) in enumerate(output):
                if target in allowed:
                    yield (i, j, k)


__all__ = ["Irrep", "IrrepBlock", "Irreps", "coupling_paths"]
