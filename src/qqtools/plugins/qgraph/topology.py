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
    if not torch.compiler.is_compiling() and tensor.is_inference():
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


def _expand_csr_row_ids(row_ptr: Tensor, num_edges: int | None = None) -> Tensor:
    if row_ptr.shape[0] < 1:
        raise ValueError(f"row_ptr must have length >= 1, got shape {tuple(row_ptr.shape)}")
    num_rows = row_ptr.shape[0] - 1
    if num_edges is None:
        num_edges = int(row_ptr[-1].item()) if num_rows > 0 else 0
    if num_rows == 0:
        if num_edges > 0:
            raise ValueError(f"row_ptr has 0 rows (shape {tuple(row_ptr.shape)}) but got {num_edges} edges")
        return torch.empty((0,), dtype=torch.int64, device=row_ptr.device)
    if num_edges == 0:
        return torch.empty((0,), dtype=torch.int64, device=row_ptr.device)
    counts = row_ptr[1:] - row_ptr[:-1]
    row_ids = torch.arange(num_rows, dtype=torch.int64, device=row_ptr.device)
    return torch.repeat_interleave(row_ids, counts, output_size=num_edges).contiguous()


def _validate_csr_ptr(row_ptr: Tensor, num_edges: int) -> None:
    if row_ptr.shape[0] < 1:
        raise ValueError(f"row_ptr must have length >= 1, got shape {tuple(row_ptr.shape)}")
    first = int(row_ptr[0].item())
    last = int(row_ptr[-1].item())
    if first != 0:
        raise ValueError(f"row_ptr[0] must be 0, got {first}")
    if last != num_edges:
        raise ValueError(f"row_ptr[-1] must equal edge count {num_edges}, got {last}")
    if row_ptr.shape[0] > 1 and not bool((row_ptr[1:] >= row_ptr[:-1]).all().item()):
        raise ValueError("row_ptr must be non-decreasing")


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
class RowLayout:
    """Reusable single-axis CSR row grouping layout for one-sided ops.

    Unlike :class:`qqtools.SoftmaxLayout` (which accepts and returns raw
    caller-supplied edge order internally), ``RowLayout`` operates in
    **CSR row order** (edges stably grouped by destination row to match
    ``row_ptr``, preserving parallel edges without sorting within rows):
    after building from an unsorted index, call :meth:`reorder_edges` once on
    edge tensors before passing them to :func:`segment_softmax` or :func:`segment_sum`,
    and :meth:`restore_edges` only if you need raw edge order back.
    """

    edge_dst: Tensor
    row_ptr: Tensor
    edge_order: Tensor | None
    inv_order: Tensor | None

    @property
    def num_rows(self) -> int:
        return self.row_ptr.shape[0] - 1

    @property
    def num_dst(self) -> int:
        return self.row_ptr.shape[0] - 1

    @property
    def num_edges(self) -> int:
        return self.edge_dst.shape[0]

    @property
    def device(self) -> torch.device:
        return self.edge_dst.device

    @classmethod
    def from_index(
        cls,
        index: Tensor,
        *,
        num_rows: int | None = None,
        assume_sorted: bool = False,
        build_inverse: bool = False,
    ) -> RowLayout:
        """Build a reusable :class:`RowLayout` from 1-D group indices ``index``.

        Edges are stably sorted by ``index`` into CSR row order unless
        ``assume_sorted=True``. Callers passing an unsorted ``index`` must call
        :meth:`reorder_edges` on edge tensors before invoking :func:`segment_softmax` or
        :func:`segment_sum` with this layout.

        Pass ``num_rows`` explicitly when running under ``torch.compile`` or
        when trailing isolated rows exist. Indices must satisfy
        ``0 <= index < num_rows`` (no D2H bounds check is performed). For
        layouts reused in autograd training, construct under ``torch.no_grad()``
        rather than ``torch.inference_mode()``.
        """
        if num_rows is not None:
            num_rows = _validate_non_negative_int("num_rows", num_rows)
        with torch.no_grad():
            idx_i64 = _prepare_index_1d("index", index)
            if num_rows == 0 and idx_i64.numel() > 0:
                raise ValueError(f"index has {idx_i64.numel()} edges but num_rows is 0")
            if assume_sorted:
                edge_dst = idx_i64
                edge_order: Tensor | None = None
                inv_order: Tensor | None = None
            else:
                edge_dst, edge_order = torch.sort(idx_i64, stable=True)
                edge_dst = edge_dst.contiguous()
                edge_order = edge_order.contiguous()
                inv_order = _invert_permutation(edge_order) if build_inverse else None
            n_rows = num_rows if num_rows is not None else (int(edge_dst[-1].item()) + 1 if edge_dst.numel() > 0 else 0)
            row_ptr = _build_csr_ptr(edge_dst, n_rows)
            return cls(edge_dst=edge_dst, row_ptr=row_ptr, edge_order=edge_order, inv_order=inv_order)

    @classmethod
    def from_csr(cls, row_ptr: Tensor, *, num_edges: int | None = None) -> RowLayout:
        """Build a reusable :class:`RowLayout` directly from CSR ``row_ptr``.

        ``row_ptr`` must be 1-D non-decreasing of shape ``(num_rows + 1,)``
        with ``row_ptr[0] == 0`` and ``row_ptr[-1] == E`` (no D2H validation is
        performed). Pass ``num_edges`` explicitly under ``torch.compile`` to
        avoid a data-dependent scalar read. For layouts reused in autograd
        training, construct under ``torch.no_grad()`` rather than
        ``torch.inference_mode()``.
        """
        if num_edges is not None:
            num_edges = _validate_non_negative_int("num_edges", num_edges)
        with torch.no_grad():
            row_ptr_i64 = _prepare_index_1d("row_ptr", row_ptr)
            if row_ptr_i64.shape[0] < 1:
                raise ValueError(f"row_ptr must have length >= 1, got shape {tuple(row_ptr_i64.shape)}")
            edge_dst = _expand_csr_row_ids(row_ptr_i64, num_edges=num_edges)
            return cls(edge_dst=edge_dst, row_ptr=row_ptr_i64, edge_order=None, inv_order=None)

    def reorder_edges(self, edge_attr: Tensor) -> Tensor:
        """Reorder a raw-order (caller-supplied) edge tensor ``[E, ...]`` into CSR row order."""
        if edge_attr.ndim < 1 or edge_attr.shape[0] != self.edge_dst.shape[0]:
            raise ValueError(
                f"edge_attr leading dimension must match edge count "
                f"{self.edge_dst.shape[0]}, got shape {tuple(edge_attr.shape)}"
            )
        if self.edge_order is None:
            return edge_attr
        return edge_attr.index_select(0, self.edge_order)

    def restore_edges(self, edge_attr: Tensor) -> Tensor:
        """Restore a CSR-row-order edge tensor ``[E, ...]`` back to raw (caller-supplied) edge order."""
        if edge_attr.ndim < 1 or edge_attr.shape[0] != self.edge_dst.shape[0]:
            raise ValueError(
                f"edge_attr leading dimension must match edge count "
                f"{self.edge_dst.shape[0]}, got shape {tuple(edge_attr.shape)}"
            )
        if self.edge_order is None:
            return edge_attr
        inv = self.inv_order
        if inv is None:
            with torch.no_grad():
                inv = _invert_permutation(self.edge_order)
        return edge_attr.index_select(0, inv)


@dataclass(frozen=True, eq=False)
class _SourceIndex:
    edge_src: Tensor
    col_ptr: Tensor | None
    col_dst: Tensor | None
    col_edge: Tensor | None
    _num_src: int | None


@dataclass(frozen=True, eq=False)
class Topology:
    """Detached sparse graph topology (destination-grouped COO + forward/transpose CSR).

    Operates in **CSR row order** (edges stably sorted by ``dst`` to match
    ``row_ptr``; source indices within each row are not required to be sorted
    and parallel edges are preserved). Use :meth:`reorder_edges` once to align
    raw (caller-supplied) edge features with the topology and
    :meth:`restore_edges` if raw edge order is needed on outputs.
    """

    _rows: RowLayout
    _source: _SourceIndex

    @property
    def rows(self) -> RowLayout:
        return self._rows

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
        """Build a :class:`Topology` from raw (caller-supplied) COO edge arrays ``(src, dst)``.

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
            if num_src == 0 and src_i64.shape[0] > 0:
                raise ValueError(f"src has {src_i64.shape[0]} edges but num_nodes is 0")
            if num_dst == 0 and dst_i64.shape[0] > 0:
                raise ValueError(f"dst has {dst_i64.shape[0]} edges but num_nodes is 0")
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
            rows = RowLayout(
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

    @classmethod
    def from_coo(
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
        """Build a :class:`Topology` from COO edge arrays ``(src, dst)``.

        Permanent equivalent entry point to :meth:`from_edges`. Note that
        graph-convention ``(src, dst)`` corresponds to sparse matrix
        ``A[dst, src]`` (for SciPy COO matrices, pass ``(adj.col, adj.row)``).
        """
        return cls.from_edges(
            src,
            dst,
            num_src=num_src,
            num_dst=num_dst,
            assume_sorted_by_dst=assume_sorted_by_dst,
            build_transpose=build_transpose,
            build_inverse=build_inverse,
            validate=validate,
        )

    @classmethod
    def from_csr(
        cls,
        row_ptr: Tensor,
        edge_src: Tensor,
        *,
        num_src: int,
        build_transpose: bool = True,
        validate: bool = False,
    ) -> Topology:
        """Build a :class:`Topology` directly from forward CSR ``(row_ptr, edge_src)``.

        Args:
            row_ptr: 1-D non-decreasing CSR row pointer tensor of shape
                ``(num_dst + 1,)`` with ``row_ptr[0] == 0`` and
                ``row_ptr[-1] == edge_src.shape[0]``.
            edge_src: 1-D source/column indices aligned with ``row_ptr`` of
                shape ``(E,)`` with values in ``[0, num_src)``.
            num_src: Explicit number of source nodes (must be >= 0).
            build_transpose: If True, builds deterministic transpose CSR
                (``col_ptr``, ``col_dst``, ``col_edge``) for source-side gradients.
            validate: If True, checks ``row_ptr`` monotonicity/endpoints and
                ``edge_src`` bounds (triggers CUDA D2H sync). Defaults to False.
        """
        num_src = _validate_non_negative_int("num_src", num_src)
        if not isinstance(row_ptr, Tensor) or not isinstance(edge_src, Tensor):
            raise TypeError("row_ptr and edge_src must be torch.Tensor instances")
        if row_ptr.device != edge_src.device:
            raise ValueError(
                f"row_ptr and edge_src must be on the same device, got {row_ptr.device} and {edge_src.device}"
            )
        with torch.inference_mode(False), torch.no_grad():
            row_ptr_i64 = _prepare_index_1d("row_ptr", row_ptr)
            edge_src_i64 = _prepare_index_1d("edge_src", edge_src)
            if row_ptr_i64.shape[0] < 1:
                raise ValueError(f"row_ptr must have length >= 1, got shape {tuple(row_ptr_i64.shape)}")
            if num_src == 0 and edge_src_i64.shape[0] > 0:
                raise ValueError(f"edge_src has {edge_src_i64.shape[0]} edges but num_src is 0")
            if validate:
                _validate_csr_ptr(row_ptr_i64, edge_src_i64.shape[0])
                _validate_index_bounds("edge_src", edge_src_i64, num_src)
            edge_dst = _expand_csr_row_ids(row_ptr_i64, num_edges=edge_src_i64.shape[0])
            rows = RowLayout(
                edge_dst=edge_dst,
                row_ptr=row_ptr_i64,
                edge_order=None,
                inv_order=None,
            )
            source = _build_source_index(
                edge_src_i64,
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
        input_order: Literal["raw", "csr"],
        build_transpose: bool = True,
        validate: bool = True,
    ) -> Topology:
        """Create a new Topology sharing destination row layout with a new source view.

        Args:
            src: 1-D source node indices of length ``num_edges`` (``int32``/``int64``).
            num_src: Explicit number of source nodes for the new view (must be >= 0).
            input_order: Edge ordering of ``src``:
                - ``"raw"``: caller-supplied edge order from before ``Topology``'s
                  destination-row permutation (reordered internally via ``edge_order``
                  when present).
                - ``"csr"``: already aligned with this topology's destination-grouped
                  CSR ``row_ptr`` order (no reordering; within-row ``src`` need not
                  be sorted and parallel edges are preserved).
                When this topology has no permutation (e.g. built via :meth:`from_csr`
                or with ``assume_sorted_by_dst=True``), ``"raw"`` and ``"csr"`` behave
                identically.
            build_transpose: If True, builds transpose CSR for source gradients.
            validate: If True (default), checks index bounds on ``src``.
        """
        num_src = _validate_non_negative_int("num_src", num_src)
        if input_order not in ("raw", "csr"):
            raise ValueError(f"input_order must be 'raw' or 'csr', got {input_order!r}")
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
            if num_src == 0 and src_i64.shape[0] > 0:
                raise ValueError(f"src has {src_i64.shape[0]} edges but num_nodes is 0")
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
        """Reorder a raw-order (caller-supplied) edge tensor ``[E, ...]`` into CSR row order."""
        return self._rows.reorder_edges(edge_attr)

    def restore_edges(self, edge_attr: Tensor) -> Tensor:
        """Restore a CSR-row-order edge tensor ``[E, ...]`` back to raw (caller-supplied) edge order."""
        return self._rows.restore_edges(edge_attr)


def _flatten_row_layout(rows: RowLayout) -> tuple[list[Any], tuple[bool, bool]]:
    children: list[Any] = [rows.edge_dst, rows.row_ptr]
    has_order = rows.edge_order is not None
    has_inv = rows.inv_order is not None
    if has_order:
        children.append(rows.edge_order)
    if has_inv:
        children.append(rows.inv_order)
    return children, (has_order, has_inv)


def _unflatten_row_layout(children: list[Any], context: tuple[bool, bool]) -> RowLayout:
    has_order, has_inv = context
    idx = 2
    edge_order = children[idx] if has_order else None
    if has_order:
        idx += 1
    inv_order = children[idx] if has_inv else None
    return RowLayout(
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
    RowLayout,
    _flatten_row_layout,
    _unflatten_row_layout,
    serialized_type_name="qqtools.plugins.qgraph.RowLayout",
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

__all__ = ["RowLayout", "Topology"]
