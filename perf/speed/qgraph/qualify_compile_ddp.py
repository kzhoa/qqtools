"""Heavy GPU qualification suite for ``qqtools.plugins.qgraph``:

1. Inductor ``torch.compile(dynamic=True, fullgraph=True)`` whole-Topology
   qualification across ``spmm``, ``sddmm``, ``segment_sum``, ``softmax``, and
   ``edge_node_dot`` (plus 1st-order conservative force inference).
2. 2-GPU ``DDP(find_unused_parameters=False)`` empty-edge rank qualification
   across energy-only and conservative-force training steps.

Kept under ``perf/speed/qgraph/`` rather than ``tests/unit/`` so routine unit
test runs do not pay Inductor compilation and multi-GPU spawn latency.
"""

from __future__ import annotations

import os
import socket

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP

from qqtools.plugins import qgraph


def _make_random_topo(
    num_src: int,
    num_dst: int,
    num_edges: int,
    *,
    device: str | torch.device,
    seed: int,
) -> qgraph.Topology:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    if num_edges == 0:
        src = torch.empty((0,), dtype=torch.int64, device=device)
        dst = torch.empty((0,), dtype=torch.int64, device=device)
    else:
        src = torch.randint(0, num_src, (num_edges,), generator=gen, dtype=torch.int64).to(device)
        dst = torch.randint(0, num_dst, (num_edges,), generator=gen, dtype=torch.int64).to(device)
    return qgraph.Topology.from_edges(src, dst, num_src=num_src, num_dst=num_dst)


def run_inductor_compile_qualification() -> None:
    torch._dynamo.reset()

    def model_fn(x, x_real, w, a, basis, sink, g, g_real):
        y = qgraph.spmm(w, x, g)
        y_r = qgraph.spmm(w, x_real, g_real)
        s = qgraph.sddmm(a, x, g, num_heads=w.shape[1])
        alpha = qgraph.segment_softmax(s, g, sink_logit=sink)
        seg = qgraph.segment_sum(alpha, g)
        ed = qgraph.edge_node_dot(basis, x, g, groups=(1, 3), side="src")
        return y + y_r + seg.unsqueeze(1) + ed.sum(dim=1).mean()

    compiled_fn = torch.compile(model_fn, dynamic=True, fullgraph=True)
    seq = [
        (100, 140, 1000),
        (120, 165, 1500),
        (180, 230, 2400),
        (200, 260, 160),
    ]
    before_graphs = torch._dynamo.utils.counters["stats"]["unique_graphs"]
    sink = torch.zeros(8, device="cuda", requires_grad=True)
    for idx, (n_dst, n_src, n_e) in enumerate(seq):
        g = _make_random_topo(n_src, n_dst, n_e, device="cuda", seed=200 + idx)
        all2real = torch.arange(n_src, device="cuda") % n_dst
        g_real = g.with_source(all2real[g.edge_src], num_src=n_dst, input_order="canonical")
        x = torch.randn(n_src, 4, 8, device="cuda", requires_grad=True)
        x_real = torch.randn(n_dst, 4, 8, device="cuda", requires_grad=True)
        w = torch.randn(n_e, 8, device="cuda", requires_grad=True)
        a = torch.randn(n_dst, 4, 8, device="cuda", requires_grad=True)
        basis = torch.randn(n_e, 4, device="cuda", requires_grad=True)
        out = compiled_fn(x, x_real, w, a, basis, sink, g, g_real)
        out.pow(2).sum().backward()
        assert x.grad is not None and x_real.grad is not None and w.grad is not None

    unique = torch._dynamo.utils.counters["stats"]["unique_graphs"] - before_graphs
    assert unique == 1, f"expected 1 Dynamo graph, got {unique}"

    # 1st-order conservative force inference under Inductor compile
    torch._dynamo.reset()
    n = 16
    g_f = _make_random_topo(n, n, 64, device="cuda", seed=81)
    pos0 = torch.randn(n, 3, device="cuda")
    w_proj0 = torch.randn(3, 8, device="cuda")
    sink0 = torch.randn(4, device="cuda")

    def energy_block(pos, w_proj, s_bias):
        feat = (pos @ w_proj).unsqueeze(1).expand(-1, 3, -1).contiguous()
        edge_vec = pos[g_f.edge_dst] - pos[g_f.edge_src]
        dist = (edge_vec.pow(2).sum(dim=-1) + 1e-4).sqrt()
        envelope = torch.clamp(1.0 - dist / 5.0, min=0.0).pow(2)
        logits = qgraph.sddmm(feat, feat, g_f, num_heads=4)
        alpha = qgraph.segment_softmax(logits, g_f, edge_weight=envelope, sink_logit=s_bias)
        agg = qgraph.spmm(alpha, feat, g_f)
        return (agg.pow(2)).sum()

    pos_eag = pos0.clone().requires_grad_(True)
    e_eag = energy_block(pos_eag, w_proj0, sink0)
    (f_eag,) = torch.autograd.grad(e_eag, pos_eag, create_graph=False)

    compiled_energy = torch.compile(energy_block, dynamic=True, fullgraph=True)
    pos_cmp = pos0.clone().requires_grad_(True)
    e_cmp = compiled_energy(pos_cmp, w_proj0, sink0)
    (f_cmp,) = torch.autograd.grad(e_cmp, pos_cmp, create_graph=False)
    assert torch.allclose(e_cmp, e_eag, atol=1e-4, rtol=1e-4)
    assert torch.allclose(f_cmp, f_eag, atol=1e-4, rtol=1e-4)

    # Scalar Python float/int/-inf sink_logit under Inductor compile
    for scalar_sink in (0.0, 1, -0.5, float("-inf")):
        torch._dynamo.reset()
        compiled_scalar = torch.compile(
            lambda zz, topo, s=scalar_sink: qgraph.segment_softmax(zz, topo, sink_logit=s),
            dynamic=True,
            fullgraph=True,
        )
        z_s = torch.randn(64, 8, device="cuda", requires_grad=True)
        out_s = compiled_scalar(z_s, g_f)
        out_s.pow(2).sum().backward()
        assert z_s.grad is not None and torch.isfinite(z_s.grad).all()

    # Production feature shapes (M=16, C=256 and M=48, C=64) across varying graph sizes (including > 256)
    for m_dim, c_dim, groups in ((16, 256, (1, 3, 5, 7)), (48, 64, (1, 3, 5, 7))):
        torch._dynamo.reset()

        def prod_fn(x_in, w_in, a_in, basis_in, g_in, g_groups=groups):
            y_out = qgraph.spmm(w_in, x_in, g_in)
            s_out = qgraph.sddmm(a_in, x_in, g_in, num_heads=c_dim)
            ed_out = qgraph.edge_node_dot(basis_in, a_in[:, :16, :64].contiguous(), g_in, groups=g_groups, side="dst")
            return y_out.sum() + s_out.sum() + ed_out.sum()

        compiled_prod = torch.compile(prod_fn, dynamic=True, fullgraph=True)
        before_p = torch._dynamo.utils.counters["stats"]["unique_graphs"]
        for idx, (n_dst, n_src, n_e) in enumerate(((52, 70, 384), (300, 340, 1800), (76, 100, 640))):
            g_p = _make_random_topo(n_src, n_dst, n_e, device="cuda", seed=300 + idx)
            x_p = torch.randn(n_src, m_dim, c_dim, device="cuda", requires_grad=True)
            w_p = torch.randn(n_e, c_dim, device="cuda", requires_grad=True)
            a_p = torch.randn(n_dst, m_dim, c_dim, device="cuda", requires_grad=True)
            b_p = torch.randn(n_e, 16, device="cuda", requires_grad=True)
            loss_p = compiled_prod(x_p, w_p, a_p, b_p, g_p)
            loss_p.backward()
            assert x_p.grad is not None and w_p.grad is not None
        unique_p = torch._dynamo.utils.counters["stats"]["unique_graphs"] - before_p
        assert unique_p == 1, f"expected 1 Dynamo graph for M={m_dim}, C={c_dim}, got {unique_p}"
    print("[PASS] Inductor torch.compile(dynamic=True, fullgraph=True) qualification")


class _ToyPotential(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(3, 8, bias=False)
        self.sink = torch.nn.Parameter(torch.zeros(4))
        self.basis_w = torch.nn.Linear(3, 4, bias=False)

    def forward(self, pos: torch.Tensor, g: qgraph.Topology) -> torch.Tensor:
        feat = self.proj(pos).unsqueeze(1).expand(-1, 4, -1).contiguous()
        edge_vec = pos[g.edge_dst] - pos[g.edge_src]
        dist = (edge_vec.pow(2).sum(dim=-1) + 1e-4).sqrt()
        env = torch.exp(-dist)
        basis = self.basis_w(edge_vec)
        ed = qgraph.edge_node_dot(basis, feat, g, groups=(1, 3), side="src")
        logits = qgraph.sddmm(feat, feat, g, num_heads=4)
        alpha = qgraph.segment_softmax(logits, g, edge_weight=env, sink_logit=self.sink)
        agg = qgraph.spmm(alpha, feat, g)
        return (agg.pow(2)).sum() + (ed.pow(2)).sum()


def _ddp_worker(rank: int, world_size: int, port: int, result_queue):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)
    try:
        torch.manual_seed(1234)
        base = _ToyPotential().cuda(rank)
        ddp_model = DDP(base, device_ids=[rank], find_unused_parameters=False)
        ref_model = _ToyPotential().cuda(rank)
        ref_model.load_state_dict(base.state_dict())

        for step, mode in enumerate(("energy", "force")):
            ddp_model.zero_grad(set_to_none=True)
            ref_model.zero_grad(set_to_none=True)
            num_edges = 24 if rank == 0 else 0
            g = _make_random_topo(8, 8, num_edges, device=f"cuda:{rank}", seed=500 + step + rank * 100)
            pos = torch.randn(8, 3, device=f"cuda:{rank}", requires_grad=True)

            pos_ref = pos.detach().clone().requires_grad_(True)
            e_ref = ref_model(pos_ref, g)
            loss_ref = (
                e_ref
                if mode == "energy"
                else e_ref + (torch.autograd.grad(e_ref, pos_ref, create_graph=True)[0].pow(2)).sum()
            )
            loss_ref.backward()
            if rank == 1:
                for p in ref_model.parameters():
                    assert p.grad is not None and torch.equal(p.grad, torch.zeros_like(p))

            expected_grads = [
                p.grad.detach().clone() if rank == 0 else torch.zeros_like(p) for p in ref_model.parameters()
            ]
            for eg in expected_grads:
                dist.broadcast(eg, src=0)
                eg.div_(world_size)

            e = ddp_model(pos, g)
            loss = e if mode == "energy" else e + (torch.autograd.grad(e, pos, create_graph=True)[0].pow(2)).sum()
            loss.backward()
            for p, eg in zip(ddp_model.parameters(), expected_grads, strict=True):
                assert p.grad is not None and eg.abs().max().item() > 0.0
                assert torch.allclose(p.grad, eg, atol=1e-4, rtol=1e-4)

        result_queue.put((rank, "ok"))
    except Exception as exc:
        result_queue.put((rank, f"err: {type(exc).__name__}: {exc}"))
    finally:
        dist.destroy_process_group()


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def run_ddp_qualification() -> None:
    if torch.cuda.device_count() < 2:
        print("[SKIP] 2-GPU DDP qualification (fewer than 2 CUDA devices)")
        return
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    port = _find_free_port()
    mp.spawn(_ddp_worker, args=(2, port, q), nprocs=2, join=True)
    for _ in range(2):
        rank, status = q.get(timeout=30)
        assert status == "ok", f"DDP rank {rank} failed: {status}"
    print("[PASS] 2-GPU DDP empty-edge rank qualification (energy + conservative force)")


def main() -> None:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA device required for qgraph GPU qualification.")
    run_inductor_compile_qualification()
    run_ddp_qualification()


if __name__ == "__main__":
    main()
