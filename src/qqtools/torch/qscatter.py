"""
Atomic scatter operators and thin `scatter` dispatcher.

# qq: Starting from v1.1.34, we removed `torch.jit.script` and moved to
# a `torch.compile`-friendly style as PyTorch 2.x is phasing out TorchScript.
"""

import warnings
from dataclasses import dataclass
from typing import Literal, Optional

import torch
from torch import Tensor

__all__ = [
    "SoftmaxLayout",
    "broadcast",
    "padded_softmax",
    "scatter",
    "scatter_add",
    "scatter_max",
    "scatter_mean",
    "scatter_min",
    "scatter_prod",
    "scatter_softmax",
    "scatter_sum",
    "softmax",  # QQTOOLS-COMPAT-0040
]


def broadcast(src: Tensor, ref: Tensor, dim: int) -> Tensor:
    size = [1] * ref.dim()
    size[dim] = -1
    return src.view(size).expand_as(ref)


def _as_long_index(index: Tensor) -> Tensor:
    # PyTorch scatter_add_ with expanded int32 index silently produces wrong CPU gradients.
    if index.dtype is torch.long:
        return index
    if index.dtype is torch.int32:
        return index.long()
    raise TypeError(f"Expected int32 or int64 index tensor, got {index.dtype}")


def _infer_dim_size(index: Tensor) -> int:
    if index.numel() == 0:
        raise ValueError("dim_size must be provided when index is empty")
    return int(index.max().item()) + 1


def scatter_sum(
    ref: Tensor,
    index: Tensor,
    dim: int = 0,
    dim_size: Optional[int] = None,
) -> Tensor:
    index = _as_long_index(index)
    out_size = list(ref.shape)
    out_size[dim] = _infer_dim_size(index) if dim_size is None else dim_size
    return ref.new_zeros(out_size).scatter_add_(dim, broadcast(index, ref, dim), ref)


scatter_add = scatter_sum


def scatter_mean(
    ref: Tensor,
    index: Tensor,
    dim: int = 0,
    dim_size: Optional[int] = None,
) -> Tensor:
    # qq:
    # This custom implementation (1D count + scatter_add_ + division) outperforms native
    # `torch.scatter_reduce_(..., reduce="mean")` across training workloads (fwd+bwd ~1.6x-3.8x
    # faster on CPU/CUDA because backward reuses the 1D count) and on CUDA forward for N >= 10k
    # (~1.6x-2.3x faster). See `perf/speed/qscatter/test_qscatter_mean.py` for benchmark details.
    index = _as_long_index(index)
    if dim_size is None:
        dim_size = _infer_dim_size(index)
    out_size = list(ref.shape)
    out_size[dim] = dim_size

    # Promote low-precision floats to FP32 during accumulation to avoid count/sum overflow.
    orig_dtype = ref.dtype
    work_ref = ref.float() if orig_dtype in (torch.float16, torch.bfloat16) else ref

    count = work_ref.new_zeros(dim_size)
    count.scatter_add_(0, index, work_ref.new_ones(work_ref.size(dim)))
    count = count.clamp(min=1)

    out = work_ref.new_zeros(out_size)
    out.scatter_add_(dim, broadcast(index, work_ref, dim), work_ref)
    res = out / broadcast(count, out, dim)
    return res.to(orig_dtype) if work_ref is not ref else res


def scatter_min(
    ref: Tensor,
    index: Tensor,
    dim: int = 0,
    dim_size: Optional[int] = None,
) -> Tensor:
    index = _as_long_index(index)
    out_size = list(ref.shape)
    out_size[dim] = _infer_dim_size(index) if dim_size is None else dim_size
    out = ref.new_full(out_size, float("inf"))
    out.scatter_reduce_(dim, broadcast(index, ref, dim), ref, reduce="amin", include_self=False)
    return out


def scatter_max(
    ref: Tensor,
    index: Tensor,
    dim: int = 0,
    dim_size: Optional[int] = None,
) -> Tensor:
    index = _as_long_index(index)
    out_size = list(ref.shape)
    out_size[dim] = _infer_dim_size(index) if dim_size is None else dim_size
    out = ref.new_full(out_size, -float("inf"))
    out.scatter_reduce_(dim, broadcast(index, ref, dim), ref, reduce="amax", include_self=False)
    return out


def scatter_prod(
    ref: Tensor,
    index: Tensor,
    dim: int = 0,
    dim_size: Optional[int] = None,
) -> Tensor:
    index = _as_long_index(index)
    out_size = list(ref.shape)
    out_size[dim] = _infer_dim_size(index) if dim_size is None else dim_size
    out = ref.new_ones(out_size)
    out.scatter_reduce_(dim, broadcast(index, ref, dim), ref, reduce="prod", include_self=False)
    return out


_REDUCE_OPS = {
    "sum": scatter_sum,
    "add": scatter_sum,
    "mean": scatter_mean,
    "min": scatter_min,
    "max": scatter_max,
    "prod": scatter_prod,
}


def scatter(
    ref: Tensor,
    index: Tensor,
    dim: int = 0,
    dim_size: Optional[int] = None,
    reduce: str = "sum",
) -> Tensor:
    op = _REDUCE_OPS.get(reduce)
    if op is None:
        raise ValueError(f"Encountered invalid `reduce` argument '{reduce}'")
    return op(ref, index, dim=dim, dim_size=dim_size)


def scatter_softmax(
    src: Tensor,
    index: Tensor,
    dim: int = 0,
    dim_size: Optional[int] = None,
) -> Tensor:
    """Compute numerically stable grouped softmax over irregular index segments.

    Normalizes ``src`` along ``dim`` independently within each group specified
    by ``index``, using atomic :func:`scatter_max` and :func:`scatter_sum`.
    Suitable for one-off calls or arbitrary irregular graphs without
    precomputation.

    Parameters
    ----------
    src : Tensor
        Input logits tensor of arbitrary rank ``>= 1``.
    index : Tensor
        1-D integer group indices of length ``src.size(dim)`` with values in
        ``[0, dim_size)`` (for example, target node indices ``edge_index[1]``).
        Does not need to be sorted.
    dim : int, default=0
        Axis of ``src`` along which grouped softmax is computed. Supports
        negative indexing.
    dim_size : int, optional
        Total number of groups ``N``. If ``None``, inferred as
        ``int(index.max().item()) + 1`` when ``index`` is non-empty.

    Returns
    -------
    Tensor
        Normalized probabilities with the same shape, dtype, and element order
        as ``src``. For empty inputs (``index.numel() == 0``), returns
        ``src.clone()`` while preserving autograd connectivity.

    Notes
    -----
    - Subtracts the per-group detached maximum before exponentiation and adds
      ``1e-9`` to the denominator for numerical stability.
    - When the same ``dim=0`` ``index`` is reused across multiple layers (e.g.,
      multi-layer graph attention), prefer :class:`SoftmaxLayout` to amortize
      grouping and avoid repeated atomic scatter reductions.

    See Also
    --------
    SoftmaxLayout : Precomputed multi-layer layout with automatic uniform/padded/scatter dispatch.
    padded_softmax : Low-level ``-inf``-padded dense softmax for precomputed ``(index, slot)``.

    Examples
    --------
    >>> import torch
    >>> import qqtools as qt
    >>> src = torch.tensor([[1.0, 2.0], [3.0, 0.0], [5.0, -1.0]])
    >>> index = torch.tensor([0, 0, 2])
    >>> probs = qt.scatter_softmax(src, index, dim=0, dim_size=3)
    >>> probs.shape
    torch.Size([3, 2])
    """
    if src.size(dim) != index.numel():
        raise ValueError(f"Expected src.size({dim}) == index.numel(), got {src.size(dim)} vs {index.numel()}")
    if index.numel() == 0:
        return src.clone()
    index = _as_long_index(index)
    if dim_size is None:
        dim_size = _infer_dim_size(index)
    orig_dtype = src.dtype
    work_src = src.float() if orig_dtype in (torch.float16, torch.bfloat16) else src
    src_max = scatter_max(work_src.detach(), index, dim=dim, dim_size=dim_size)
    out = work_src - src_max.index_select(dim, index)
    out = torch.exp(out)
    out_sum = scatter_sum(out, index, dim=dim, dim_size=dim_size) + 1e-9
    out_sum = out_sum.index_select(dim, index)
    res = out / out_sum
    return res.to(orig_dtype) if work_src is not src else res


def softmax(  # QQTOOLS-COMPAT-0040
    src: Tensor,
    index: Tensor,
    dim: int = 0,
    dim_size: Optional[int] = None,
) -> Tensor:
    """Deprecated alias for :func:`scatter_softmax` (removed in 1.6.0)."""
    if not torch.compiler.is_compiling():
        warnings.warn(
            "`qqtools.softmax` / `qqtools.torch.qscatter.softmax` is deprecated and will be removed in 1.6.0; "
            "use `qqtools.scatter_softmax` instead.",
            FutureWarning,
            stacklevel=2,
        )
    return scatter_softmax(src, index, dim=dim, dim_size=dim_size)


def padded_softmax(
    src: Tensor,
    index: Tensor,
    slot: Tensor,
    dim_size: int,
    max_degree: int,
) -> Tensor:
    """Compute grouped softmax along ``dim=0`` via a ``-inf``-padded dense buffer.

    This is a low-level, qqtools-specific functional primitive designed for graph
    attention layers where grouping metadata is precomputed once per graph and
    reused across multiple message-passing blocks. Instead of performing atomic
    ``scatter_max`` + ``scatter_sum`` reductions on irregular edges, it scatters
    elements into a dense ``(dim_size, max_degree, *src.shape[1:])`` tensor filled
    with ``-inf``, runs PyTorch's native fused ``softmax(dim=1)``, and gathers
    results back at ``(index, slot)``.

    Most callers should prefer :class:`SoftmaxLayout`, which computes ``slot``
    automatically and falls back to :func:`scatter_softmax` when padding would be wasteful.
    Call ``padded_softmax`` directly only when your graph builder already maintains
    ``(index, slot, dim_size, max_degree)``.

    Parameters
    ----------
    src : Tensor
        Input logits of shape ``(E, *trailing)`` to normalize along ``dim=0``
        within each group identified by ``index``.
    index : Tensor
        1-D integer group indices of shape ``(E,)`` with values in
        ``[0, dim_size)`` (for example, target node indices ``edge_index[1]``).
    slot : Tensor
        1-D integer local slot indices of shape ``(E,)`` with values in
        ``[0, max_degree)``. ``slot[i]`` specifies the within-group position of
        element ``i`` inside group ``index[i]``.

        **Required invariant**: for every pair ``i != j`` with
        ``index[i] == index[j]``, ``slot[i]`` must be distinct from ``slot[j]``.
        Duplicate ``(index, slot)`` pairs silently overwrite each other and
        produce incorrect results.
    dim_size : int
        Total number of groups ``N`` (first dimension of the padded buffer).
    max_degree : int
        Maximum number of elements in any single group ``K_max`` (second
        dimension of the padded buffer). Must satisfy ``max_degree > slot.max()``
        whenever ``E > 0``.

    Returns
    -------
    Tensor
        Normalized probabilities with the exact same shape, dtype, and order as
        ``src``.

    Notes
    -----
    - **Empty groups (isolated nodes)**: Rows in the dense buffer with no
      assigned elements remain all ``-inf``. Because both forward gathering and
      backward gradient extraction index only valid ``(index, slot)`` positions,
      empty groups do not leak ``NaN`` into either outputs or gradients of ``src``.
    - **Memory footprint**: Allocates a temporary buffer of size
      ``O(dim_size * max_degree * prod(src.shape[1:]))``. Avoid calling this
      directly on heavily skewed degree distributions where
      ``dim_size * max_degree >> E``; use :class:`SoftmaxLayout` for automatic
      padding-ratio guarding.
    - **Empty input**: If ``src.shape[0] == 0``, returns ``src.clone()`` while
      preserving autograd connectivity.

    Examples
    --------
    >>> import torch
    >>> from qqtools.torch.qscatter import padded_softmax
    >>> # Group 0 has 2 items (slots 0, 1); group 1 is empty; group 2 has 1 item (slot 0).
    >>> src = torch.tensor([[1.0, 2.0], [3.0, 0.0], [5.0, -1.0]])
    >>> index = torch.tensor([0, 0, 2])
    >>> slot = torch.tensor([0, 1, 0])
    >>> probs = padded_softmax(src, index, slot, dim_size=3, max_degree=2)
    >>> probs.shape
    torch.Size([3, 2])
    """
    if src.shape[0] == 0:
        return src.clone()
    buf = src.new_full((dim_size, max_degree, *src.shape[1:]), float("-inf"))
    buf[index, slot] = src
    return buf.softmax(dim=1)[index, slot]


@dataclass(frozen=True)
class SoftmaxLayout:
    """Precomputed grouping layout for repeated ``dim=0`` softmax over a fixed graph.

    This is a qqtools-specific helper that encapsulates graph-level preprocessing
    so multi-layer models (e.g., 6-12 layer graph attention networks) can pay the
    grouping cost once per forward pass and execute fast native ``softmax`` in
    every layer without manually constructing or understanding ``slot`` tensors.

    For one-off calls where ``index`` is not reused across layers, call
    :func:`scatter_softmax` directly instead of building a ``SoftmaxLayout``.

    Edge-order contract
    -------------------
    ``SoftmaxLayout`` accepts and returns edge tensors in the **original (raw)
    edge order** of ``index``—any internal grouping permutation is handled and
    inverted automatically inside :meth:`softmax`. By contrast,
    :class:`qqtools.q3g.RowLayout` and :class:`qqtools.q3g.Topology` operate in
    **CSR row order** (destination-grouped) and require explicit ``reorder_edges`` /
    ``restore_edges`` calls so multi-layer pipelines avoid per-layer copies.

    Strategy selection
    ------------------
    :meth:`from_index` inspects the degree distribution of ``index`` once and
    chooses one of three internal execution strategies (recorded in
    :attr:`strategy`), all of which produce numerically consistent results in
    the original edge order of ``src`` (the ``"scatter"`` fallback adds a
    ``1e-9`` denominator epsilon for stability):

    - ``"uniform"``: Every group ``0..dim_size - 1`` has the exact same size
      ``max_degree`` (``E == dim_size * max_degree``). Reshapes directly to
      ``(dim_size, max_degree, *trailing)`` and runs native ``softmax(dim=1)``
      with zero padding. If ``index`` is already grouped in ascending order,
      per-layer ``index_select`` reordering is skipped completely.
    - ``"padded"``: Non-uniform degrees whose padding overhead is bounded by
      ``dim_size * max_degree <= max_pad_ratio * E``. Delegates to
      :func:`padded_softmax` using precomputed within-group ``slot`` indices
      aligned to the original edge order.
    - ``"scatter"``: Empty inputs or heavily skewed degree distributions that
      exceed ``max_pad_ratio``. Falls back safely to atomic-scatter
      :func:`scatter_softmax` to avoid dense buffer memory blowup.

    Attributes
    ----------
    index : Tensor
        Original 1-D group index tensor of shape ``(E,)``.
    dim_size : int
        Total number of groups ``N``.
    max_degree : int
        Maximum group size ``K_max`` observed in ``index`` (``0`` when empty).
    strategy : {"uniform", "padded", "scatter"}
        Execution strategy selected by :meth:`from_index`.
    order : Tensor or None
        Sorting permutation for unsorted ``"uniform"`` layouts; ``None``
        otherwise.
    inverse_order : Tensor or None
        Inverse permutation restoring original edge order for unsorted
        ``"uniform"`` layouts; ``None`` otherwise.
    slot : Tensor or None
        1-D within-group slot indices aligned to ``index`` for ``"padded"``
        layouts; ``None`` otherwise.

    Examples
    --------
    >>> import torch
    >>> import qqtools as qt
    >>> dst = torch.tensor([0, 2, 0, 2, 2])
    >>> layout = qt.SoftmaxLayout.from_index(dst, dim_size=3)
    >>> logits = torch.randn(5, 8, requires_grad=True)
    >>> probs = layout.softmax(logits)  # reuse `layout` across all attention layers
    >>> probs.shape
    torch.Size([5, 8])
    """

    index: Tensor
    dim_size: int
    max_degree: int
    strategy: Literal["uniform", "padded", "scatter"]
    order: Optional[Tensor] = None
    inverse_order: Optional[Tensor] = None
    slot: Optional[Tensor] = None

    @classmethod
    def from_index(
        cls,
        index: Tensor,
        dim_size: Optional[int] = None,
        *,
        max_pad_ratio: float = 4.0,
    ) -> "SoftmaxLayout":
        """Build a reusable :class:`SoftmaxLayout` from a 1-D group index tensor.

        Parameters
        ----------
        index : Tensor
            1-D integer tensor of shape ``(E,)`` mapping each element to a group
            ID in ``[0, dim_size)``. Does not need to be sorted.
        dim_size : int, optional
            Total number of groups ``N``. If ``None``, inferred as
            ``int(index.max().item()) + 1``. Must be provided when ``index`` is
            empty.
        max_pad_ratio : float, default=4.0
            Maximum allowed ratio ``(dim_size * max_degree) / E`` for selecting
            the ``"padded"`` dense strategy. Non-uniform graphs exceeding this
            ratio fall back to ``"scatter"`` to cap temporary memory usage. Set
            ``max_pad_ratio <= 0`` to disable ``"padded"`` and allow only
            ``"uniform"`` or ``"scatter"``.

        Returns
        -------
        SoftmaxLayout
            Immutable layout object ready to be reused across layers via
            :meth:`softmax`.

        Raises
        ------
        TypeError
            If ``index.dtype`` is not ``torch.int32`` or ``torch.int64``.
        ValueError
            If ``index.ndim != 1``, if ``index`` is empty while ``dim_size`` is
            ``None``, or if any element of ``index`` is outside
            ``[0, dim_size)``.
        """
        if index.ndim != 1:
            raise ValueError(f"Expected 1-D index tensor, got shape {tuple(index.shape)}")
        index = _as_long_index(index)

        num_edges = index.numel()
        if num_edges == 0:
            if dim_size is None:
                raise ValueError("dim_size must be provided when index is empty")
            return cls(index=index, dim_size=dim_size, max_degree=0, strategy="scatter")

        if dim_size is None:
            dim_size = _infer_dim_size(index)

        counts = torch.bincount(index, minlength=dim_size)
        if counts.numel() != dim_size:
            raise ValueError(f"index values must be in [0, {dim_size}), got max {counts.numel() - 1}")
        max_degree = int(counts.max().item())

        # Fast path 1: every group has identical degree (E == dim_size * max_degree).
        if max_degree > 0 and num_edges == dim_size * max_degree:
            is_sorted = bool((index[1:] >= index[:-1]).all().item()) if num_edges > 1 else True
            if is_sorted:
                return cls(index=index, dim_size=dim_size, max_degree=max_degree, strategy="uniform")
            edge_rank = torch.arange(num_edges, device=index.device, dtype=torch.long)
            order = torch.argsort(index, stable=True)
            inverse_order = torch.empty_like(order)
            inverse_order.scatter_(0, order, edge_rank)
            return cls(
                index=index,
                dim_size=dim_size,
                max_degree=max_degree,
                strategy="uniform",
                order=order,
                inverse_order=inverse_order,
            )

        # Fast path 2: non-uniform degrees within the dense padding budget.
        if max_degree > 0 and max_pad_ratio > 0 and dim_size * max_degree <= max_pad_ratio * num_edges:
            edge_rank = torch.arange(num_edges, device=index.device, dtype=torch.long)
            order = torch.argsort(index, stable=True)
            sorted_idx = index[order]
            offsets = counts.cumsum(0) - counts
            sorted_slot = edge_rank - offsets[sorted_idx]
            slot = torch.empty_like(sorted_slot)
            slot.scatter_(0, order, sorted_slot)
            return cls(
                index=index,
                dim_size=dim_size,
                max_degree=max_degree,
                strategy="padded",
                slot=slot,
            )

        # Fallback: heavily skewed graph where dense padding would be wasteful.
        return cls(index=index, dim_size=dim_size, max_degree=max_degree, strategy="scatter")

    def softmax(self, src: Tensor) -> Tensor:
        """Compute grouped softmax along ``dim=0`` using the precomputed layout.

        Parameters
        ----------
        src : Tensor
            Input logits of shape ``(E, *trailing)`` aligned with :attr:`index`.

        Returns
        -------
        Tensor
            Normalized probabilities with the same shape, dtype, and element
            order as ``src``.
        """
        if src.shape[0] != self.index.numel():
            raise ValueError(f"Expected src.shape[0] == index.numel(), got {src.shape[0]} vs {self.index.numel()}")
        if src.shape[0] == 0:
            return src.clone()
        if self.strategy == "uniform":
            if self.order is None:
                return src.reshape(self.dim_size, self.max_degree, *src.shape[1:]).softmax(dim=1).reshape_as(src)
            assert self.inverse_order is not None
            grouped = src.index_select(0, self.order).reshape(self.dim_size, self.max_degree, *src.shape[1:])
            return grouped.softmax(dim=1).reshape_as(src).index_select(0, self.inverse_order)
        if self.strategy == "padded":
            assert self.slot is not None
            return padded_softmax(src, self.index, self.slot, self.dim_size, self.max_degree)
        return scatter_softmax(src, self.index, dim=0, dim_size=self.dim_size)
