from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import torch
from torch import Tensor
from torch.utils import _pytree

_ACCEPTED_INDEX_DTYPES = (torch.int32, torch.int64)


def _validate_non_negative_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be a non-negative int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be >= 0, got {value}")
    return value


def _prepare_index_1d(name: str, tensor: Tensor) -> Tensor:
    if not isinstance(tensor, Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
    if tensor.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got shape {tuple(tensor.shape)}")
    if tensor.dtype not in _ACCEPTED_INDEX_DTYPES:
        raise TypeError(f"{name} must have dtype torch.int32 or torch.int64, got {tensor.dtype}")
    if tensor.dtype is not torch.int64:
        return tensor.to(dtype=torch.int64).contiguous()
    if tensor.is_inference():
        return tensor.clone().contiguous()
    return tensor.contiguous()


def _validate_index_bounds(name: str, idx: Tensor, num_nodes: int) -> None:
    if idx.numel() == 0:
        return
    if num_nodes == 0:
        raise ValueError(f"{name} has {idx.numel()} edges but num_nodes is 0")
    min_val = int(idx.min().item())
    max_val = int(idx.max().item())
    if min_val < 0 or max_val >= num_nodes:
        raise ValueError(f"{name} values must be in [0, {num_nodes}), got range [{min_val}, {max_val}]")


def _build_csr_ptr(sorted_idx: Tensor, num_nodes: int) -> Tensor:
    if num_nodes == 0 or sorted_idx.numel() == 0:
        return torch.zeros((num_nodes + 1,), dtype=torch.int64, device=sorted_idx.device)
    boundaries = torch.arange(num_nodes + 1, dtype=torch.int64, device=sorted_idx.device)
    return torch.searchsorted(sorted_idx, boundaries, right=False).contiguous()


def _invert_permutation(perm: Tensor) -> Tensor:
    inv = torch.empty_like(perm)
    if perm.numel() > 0:
        inv.scatter_(0, perm, torch.arange(perm.numel(), dtype=perm.dtype, device=perm.device))
    return inv


def _build_source_index(
    edge_src: Tensor,
    edge_dst: Tensor,
    *,
    num_src: int,
    build_transpose: bool,
) -> _SourceIndex:
    if not build_transpose:
        return _SourceIndex(
            edge_src=edge_src,
            col_ptr=None,
            col_dst=None,
            col_edge=None,
            _num_src=num_src,
        )
    sorted_src, col_edge = torch.sort(edge_src, stable=True)
    col_ptr = _build_csr_ptr(sorted_src, num_src)
    col_dst = edge_dst.index_select(0, col_edge).contiguous()
    return _SourceIndex(
        edge_src=edge_src,
        col_ptr=col_ptr,
        col_dst=col_dst,
        col_edge=col_edge.contiguous(),
        _num_src=None,
    )


@dataclass(frozen=True, eq=False)
class _RowLayout:
    edge_dst: Tensor
    row_ptr: Tensor
    edge_order: Tensor | None
    inv_order: Tensor | None


@dataclass(frozen=True, eq=False)
class _SourceIndex:
    edge_src: Tensor
    col_ptr: Tensor | None
    col_dst: Tensor | None
    col_edge: Tensor | None
    _num_src: int | None


@dataclass(frozen=True, eq=False)
class Topology:
    """Detached canonical sparse graph topology (ordered COO + forward/transpose CSR)."""

    _rows: _RowLayout
    _source: _SourceIndex

    @property
    def num_dst(self) -> int:
        return self._rows.row_ptr.shape[0] - 1

    @property
    def num_src(self) -> int:
        if self._source.col_ptr is not None:
            return self._source.col_ptr.shape[0] - 1
        assert self._source._num_src is not None
        return self._source._num_src

    @property
    def edge_dst(self) -> Tensor:
        return self._rows.edge_dst

    @property
    def edge_src(self) -> Tensor:
        return self._source.edge_src

    @property
    def row_ptr(self) -> Tensor:
        return self._rows.row_ptr

    @property
    def col_ptr(self) -> Tensor | None:
        return self._source.col_ptr

    @property
    def col_dst(self) -> Tensor | None:
        return self._source.col_dst

    @property
    def col_edge(self) -> Tensor | None:
        return self._source.col_edge

    @property
    def edge_order(self) -> Tensor | None:
        return self._rows.edge_order

    @property
    def inv_order(self) -> Tensor | None:
        return self._rows.inv_order

    @property
    def num_edges(self) -> int:
        return self._rows.edge_dst.shape[0]

    @property
    def device(self) -> torch.device:
        return self._rows.edge_dst.device

    @classmethod
    def from_edges(
        cls,
        src: Tensor,
        dst: Tensor,
        *,
        num_src: int,
        num_dst: int,
        assume_sorted_by_dst: bool = False,
        build_transpose: bool = True,
        build_inverse: bool = False,
        validate: bool = True,
    ) -> Topology:
        """Build a canonical Topology from raw COO edge arrays ``(src, dst)``.

        Args:
            src: 1-D source node indices (``torch.int32`` or ``torch.int64``).
            dst: 1-D destination node indices (``torch.int32`` or ``torch.int64``).
            num_src: Explicit number of source nodes (must be >= 0).
            num_dst: Explicit number of destination nodes (must be >= 0).
            assume_sorted_by_dst: If True, skips sorting ``dst`` and leaves
                ``edge_order`` as ``None``.
            build_transpose: If True, builds deterministic transpose CSR
                (``col_ptr``, ``col_dst``, ``col_edge``) required for source-side
                gradients.
            build_inverse: If True and edges are reordered, precomputes
                ``inv_order`` for O(1) ``restore_edges``.
            validate: If True (default), checks index bounds and non-decreasing
                ``dst`` (when ``assume_sorted_by_dst=True``). Pass ``validate=False``
                on trusted GPU hot paths (e.g. direct ``qneighbor`` output) to
                avoid CUDA D2H synchronization.
        """
        num_src = _validate_non_negative_int("num_src", num_src)
        num_dst = _validate_non_negative_int("num_dst", num_dst)
        if not isinstance(src, Tensor) or not isinstance(dst, Tensor):
            raise TypeError("src and dst must be torch.Tensor instances")
        if src.device != dst.device:
            raise ValueError(f"src and dst must be on the same device, got {src.device} and {dst.device}")
        with torch.inference_mode(False), torch.no_grad():
            src_i64 = _prepare_index_1d("src", src)
            dst_i64 = _prepare_index_1d("dst", dst)
            if src_i64.shape[0] != dst_i64.shape[0]:
                raise ValueError(
                    f"src and dst must have identical length, got {src_i64.shape[0]} and {dst_i64.shape[0]}"
                )
            if validate:
                _validate_index_bounds("src", src_i64, num_src)
                _validate_index_bounds("dst", dst_i64, num_dst)
                if assume_sorted_by_dst and dst_i64.numel() > 1:
                    if not bool((dst_i64[1:] >= dst_i64[:-1]).all().item()):
                        raise ValueError("assume_sorted_by_dst=True requires non-decreasing dst")

            if assume_sorted_by_dst:
                edge_dst = dst_i64
                edge_src = src_i64
                edge_order: Tensor | None = None
                inv_order: Tensor | None = None
            else:
                edge_dst, edge_order = torch.sort(dst_i64, stable=True)
                edge_dst = edge_dst.contiguous()
                edge_order = edge_order.contiguous()
                edge_src = src_i64.index_select(0, edge_order).contiguous()
                inv_order = _invert_permutation(edge_order) if build_inverse else None

            row_ptr = _build_csr_ptr(edge_dst, num_dst)
            rows = _RowLayout(
                edge_dst=edge_dst,
                row_ptr=row_ptr,
                edge_order=edge_order,
                inv_order=inv_order,
            )
            source = _build_source_index(
                edge_src,
                edge_dst,
                num_src=num_src,
                build_transpose=build_transpose,
            )
            return cls(_rows=rows, _source=source)

    def with_source(
        self,
        src: Tensor,
        *,
        num_src: int,
        input_order: Literal["raw", "canonical"],
        build_transpose: bool = True,
        validate: bool = True,
    ) -> Topology:
        """Create a new Topology sharing destination row layout with a new source view."""
        num_src = _validate_non_negative_int("num_src", num_src)
        if input_order not in ("raw", "canonical"):
            raise ValueError(f"input_order must be 'raw' or 'canonical', got {input_order!r}")
        if not isinstance(src, Tensor):
            raise TypeError(f"src must be a torch.Tensor, got {type(src).__name__}")
        if src.device != self.device:
            raise ValueError(f"src must be on topology device {self.device}, got {src.device}")
        with torch.inference_mode(False), torch.no_grad():
            src_i64 = _prepare_index_1d("src", src)
            if src_i64.shape[0] != self._rows.edge_dst.shape[0]:
                raise ValueError(
                    f"src length {src_i64.shape[0]} does not match topology edge count {self._rows.edge_dst.shape[0]}"
                )
            if validate:
                _validate_index_bounds("src", src_i64, num_src)
            if input_order == "raw" and self._rows.edge_order is not None:
                edge_src = src_i64.index_select(0, self._rows.edge_order).contiguous()
            else:
                edge_src = src_i64
            source = _build_source_index(
                edge_src,
                self._rows.edge_dst,
                num_src=num_src,
                build_transpose=build_transpose,
            )
            return Topology(_rows=self._rows, _source=source)

    def reorder_edges(self, edge_attr: Tensor) -> Tensor:
        """Reorder a raw-order edge tensor ``[E, ...]`` into canonical edge order."""
        if edge_attr.ndim < 1 or edge_attr.shape[0] != self._rows.edge_dst.shape[0]:
            raise ValueError(
                f"edge_attr leading dimension must match edge count "
                f"{self._rows.edge_dst.shape[0]}, got shape {tuple(edge_attr.shape)}"
            )
        if self._rows.edge_order is None:
            return edge_attr
        return edge_attr.index_select(0, self._rows.edge_order)

    def restore_edges(self, edge_attr: Tensor) -> Tensor:
        """Restore a canonical-order edge tensor ``[E, ...]`` back to raw edge order."""
        if edge_attr.ndim < 1 or edge_attr.shape[0] != self._rows.edge_dst.shape[0]:
            raise ValueError(
                f"edge_attr leading dimension must match edge count "
                f"{self._rows.edge_dst.shape[0]}, got shape {tuple(edge_attr.shape)}"
            )
        if self._rows.edge_order is None:
            return edge_attr
        inv = self._rows.inv_order
        if inv is None:
            with torch.no_grad():
                inv = _invert_permutation(self._rows.edge_order)
        return edge_attr.index_select(0, inv)


def _flatten_row_layout(rows: _RowLayout) -> tuple[list[Any], tuple[bool, bool]]:
    children: list[Any] = [rows.edge_dst, rows.row_ptr]
    has_order = rows.edge_order is not None
    has_inv = rows.inv_order is not None
    if has_order:
        children.append(rows.edge_order)
    if has_inv:
        children.append(rows.inv_order)
    return children, (has_order, has_inv)


def _unflatten_row_layout(children: list[Any], context: tuple[bool, bool]) -> _RowLayout:
    has_order, has_inv = context
    idx = 2
    edge_order = children[idx] if has_order else None
    if has_order:
        idx += 1
    inv_order = children[idx] if has_inv else None
    return _RowLayout(
        edge_dst=children[0],
        row_ptr=children[1],
        edge_order=edge_order,
        inv_order=inv_order,
    )


def _flatten_source_index(src: _SourceIndex) -> tuple[list[Any], bool]:
    has_transpose = src.col_ptr is not None
    if has_transpose:
        return [src.edge_src, src.col_ptr, src.col_dst, src.col_edge], True
    return [src.edge_src, src._num_src], False


def _unflatten_source_index(children: list[Any], has_transpose: bool) -> _SourceIndex:
    if has_transpose:
        return _SourceIndex(
            edge_src=children[0],
            col_ptr=children[1],
            col_dst=children[2],
            col_edge=children[3],
            _num_src=None,
        )
    return _SourceIndex(
        edge_src=children[0],
        col_ptr=None,
        col_dst=None,
        col_edge=None,
        _num_src=children[1],
    )


def _flatten_topology(topo: Topology) -> tuple[list[Any], None]:
    return [topo._rows, topo._source], None


def _unflatten_topology(children: list[Any], _context: None) -> Topology:
    return Topology(_rows=children[0], _source=children[1])


_pytree.register_pytree_node(
    _RowLayout,
    _flatten_row_layout,
    _unflatten_row_layout,
    serialized_type_name="qqtools.plugins.qgraph._RowLayout",
)
_pytree.register_pytree_node(
    _SourceIndex,
    _flatten_source_index,
    _unflatten_source_index,
    serialized_type_name="qqtools.plugins.qgraph._SourceIndex",
)
_pytree.register_pytree_node(
    Topology,
    _flatten_topology,
    _unflatten_topology,
    serialized_type_name="qqtools.plugins.qgraph.Topology",
)

__all__ = ["Topology"]
