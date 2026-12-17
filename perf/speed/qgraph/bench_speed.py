"""Standalone benchmarks for ``qqtools.plugins.qgraph`` (Phases 1a-1c).

Measures:
1. Topology construction overhead (``validate=True`` vs ``validate=False``)
2. Single-op latency and incremental/total peak memory (``cuda.triton`` vs
   ``fallback``) across ``segment_sum``, ``spmm``, ``sddmm`` (``M=16`` &
   ``M=48``), standard ``softmax``, and weighted/sink ``softmax``
3. ``edge_node_dot`` dual-endpoint composition (2x single-sided + stack vs
   2x single-sided + split linear) at ``M=16, G=(1,3,5,7), C=64, deg=40``
"""

from __future__ import annotations

import time

import torch

from qqtools.plugins import qgraph
from qqtools.plugins.qgraph import fallback as qgraph_fallback
from qqtools.plugins.qgraph.cuda import triton as qgraph_triton


def _bench_cuda(fn, *, warmup: int = 10, iters: int = 50, cleanup=None) -> tuple[float, float, float]:
    for _ in range(warmup):
        fn()
    if cleanup is not None:
        cleanup()
    torch.cuda.synchronize()
    base_mb = torch.cuda.memory_allocated() / (1024**2)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000.0 / iters
    peak_mb = torch.cuda.max_memory_allocated() / (1024**2)
    return ms, max(peak_mb - base_mb, 0.0), peak_mb


def main() -> None:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA device required for qgraph GPU benchmarks.")

    device = torch.device("cuda")
    num_dst = 1024
    num_src = 1536
    deg = 40
    num_edges = num_dst * deg

    src = torch.randint(0, num_src, (num_edges,), device=device, dtype=torch.int64)
    dst = torch.randint(0, num_dst, (num_edges,), device=device, dtype=torch.int64)

    print(f"=== qgraph standalone benchmark (N_dst={num_dst}, N_src={num_src}, E={num_edges}) ===")
    for validate in (True, False):
        ms, dmb, mb = _bench_cuda(
            lambda v=validate: qgraph.Topology.from_edges(src, dst, num_src=num_src, num_dst=num_dst, validate=v)
        )
        print(f"Topology.from_edges(validate={validate!s:<5}) : {ms:7.3f} ms | delta {dmb:6.1f} MB (peak {mb:6.1f} MB)")

    g = qgraph.Topology.from_edges(src, dst, num_src=num_src, num_dst=num_dst, validate=False)

    # 1. SegmentSum / SpMM / SDDMM
    seg_in = torch.randn(num_edges, 64, device=device)
    for label, mod in (("triton", qgraph_triton), ("fallback", qgraph_fallback)):
        ms_sg, dmb_sg, mb_sg = _bench_cuda(lambda m=mod: m.segment_sum(seg_in, g))
        print(f"segsum      D=64 [{label:8s}] : {ms_sg:7.3f} ms | delta {dmb_sg:6.1f} MB (peak {mb_sg:6.1f} MB)")

    for m_dim, num_heads in ((16, 64), (48, 64)):
        w = torch.randn(num_edges, num_heads, device=device, requires_grad=True)
        x = torch.randn(num_src, m_dim, num_heads, device=device, requires_grad=True)
        a = torch.randn(num_dst, m_dim, num_heads, device=device, requires_grad=True)

        for label, mod in (("triton", qgraph_triton), ("fallback", qgraph_fallback)):
            ms_sp, dmb_sp, mb_sp = _bench_cuda(lambda m=mod: m.spmm(w, x, g))
            ms_sd, dmb_sd, mb_sd = _bench_cuda(lambda m=mod: m.sddmm(a, x, g, num_heads=num_heads))
            print(
                f"spmm   M={m_dim:2d} H={num_heads:2d} [{label:8s}] : "
                f"{ms_sp:7.3f} ms | delta {dmb_sp:6.1f} MB (peak {mb_sp:6.1f} MB)"
            )
            print(
                f"sddmm  M={m_dim:2d} H={num_heads:2d} [{label:8s}] : "
                f"{ms_sd:7.3f} ms | delta {dmb_sd:6.1f} MB (peak {mb_sd:6.1f} MB)"
            )

    # 2. Softmax (standard + weighted/sink fwd+bwd)
    z = torch.randn(num_edges, 64, device=device, requires_grad=True)
    env = (torch.rand(num_edges, 1, device=device) + 0.1).requires_grad_(True)
    sink = torch.zeros(64, device=device, requires_grad=True)

    for name, fn in (
        ("softmax_std      [triton] fwd+bwd", lambda: qgraph_triton.segment_softmax(z, g).sum().backward()),
        (
            "softmax_weighted [triton] fwd+bwd",
            lambda: qgraph_triton.segment_softmax(z, g, edge_weight=env, sink_logit=sink).sum().backward(),
        ),
        (
            "softmax_weighted [fallbk] fwd+bwd",
            lambda: qgraph_fallback.segment_softmax(z, g, edge_weight=env, sink_logit=sink).sum().backward(),
        ),
    ):

        def _clear_grads():
            z.grad = None
            env.grad = None
            sink.grad = None

        def _step(f=fn):
            _clear_grads()
            f()

        ms, dmb, mb = _bench_cuda(_step, cleanup=_clear_grads)
        print(f"{name:34s} : {ms:7.3f} ms | delta {dmb:6.1f} MB (peak {mb:6.1f} MB)")

    # 3. edge_node_dot dual-endpoint composition (M=16, G=(1,3,5,7), C=64)
    groups = (1, 3, 5, 7)
    c_dim = 64
    basis = torch.randn(num_edges, 16, device=device, requires_grad=True)
    x_src = torch.randn(num_src, 16, c_dim, device=device, requires_grad=True)
    x_dst = torch.randn(num_dst, 16, c_dim, device=device, requires_grad=True)
    w_pair = torch.randn(2 * len(groups) * c_dim, c_dim, device=device)
    w_d = torch.randn(len(groups) * c_dim, c_dim, device=device)
    w_s = torch.randn(len(groups) * c_dim, c_dim, device=device)

    def _dual_stack():
        yd = qgraph_triton.edge_node_dot(basis, x_dst, g, groups=groups, side="dst")
        ys = qgraph_triton.edge_node_dot(basis, x_src, g, groups=groups, side="src")
        pair = torch.stack([yd, ys], dim=2).flatten(1)
        return pair @ w_pair

    def _dual_split_linear():
        yd = qgraph_triton.edge_node_dot(basis, x_dst, g, groups=groups, side="dst").flatten(1)
        ys = qgraph_triton.edge_node_dot(basis, x_src, g, groups=groups, side="src").flatten(1)
        return yd @ w_d + ys @ w_s

    for name, fn in (
        ("edge_node_dot 2x + stack + lin", _dual_stack),
        ("edge_node_dot 2x + split lin  ", _dual_split_linear),
    ):
        ms, dmb, mb = _bench_cuda(fn)
        print(f"{name:34s} : {ms:7.3f} ms | delta {dmb:6.1f} MB (peak {mb:6.1f} MB)")


if __name__ == "__main__":
    main()
