"""Production-limit 8 MiB Newton-Schulz chunk boundary verification for HybridMuon."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from qqtools.torch.optim import HybridMuon
from qqtools.torch.optim.hybrid_muon import _MAX_NS_BUCKET_BYTES


def _reference_muon_step(
    params: list[nn.Parameter], grads: list[torch.Tensor], *, lr: float = 1e-2
) -> list[torch.Tensor]:
    out: list[torch.Tensor] = []
    for p, g in zip(params, grads, strict=True):
        ref_p = nn.Parameter(p.detach().clone())
        ref_opt = HybridMuon([{"params": [ref_p], "use_muon": True}], lr=lr, weight_decay=0.01)
        ref_p.grad = g.detach().clone()
        ref_opt.step()
        out.append(ref_p.detach())
    return out


@pytest.mark.parametrize("num_matrices", [8, 9, 16])
def test_production_8mib_ns_chunk_boundary_parity(num_matrices: int):
    """Exercise exact 8 MiB boundary (8x 256x1024 FP32 = 8 MiB), +1 matrix, and 2 chunks without patching constants."""
    assert _MAX_NS_BUCKET_BYTES == 8 * 1024 * 1024
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(7)
    params = [nn.Parameter(torch.randn(256, 1024, device=device, dtype=torch.float32)) for _ in range(num_matrices)]
    grads = [torch.randn_like(p) for p in params]
    expected = _reference_muon_step(params, grads)

    opt = HybridMuon([{"params": params, "use_muon": True}], lr=1e-2, weight_decay=0.01)
    for p, g in zip(params, grads, strict=True):
        p.grad = g.clone()
    opt.step()

    for p, exp in zip(params, expected, strict=True):
        assert torch.allclose(p.detach(), exp, rtol=1e-4, atol=1e-4)


def test_production_oversized_singleton_matrix_exceeding_8mib():
    """A single matrix > 8 MiB (1024x2049 FP32 > 8 MiB) executes cleanly via the singleton NS path."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(11)
    p = nn.Parameter(torch.randn(1024, 2049, device=device, dtype=torch.float32))
    assert p.numel() * p.element_size() > _MAX_NS_BUCKET_BYTES
    g = torch.randn_like(p)
    p.grad = g
    opt = HybridMuon([{"params": [p], "use_muon": True}], lr=1e-2, weight_decay=0.01)
    opt.step()
    assert torch.isfinite(p).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for VRAM chunk ceiling verification")
def test_production_cuda_ns_peak_vram_stabilizes_across_chunks():
    """Peak temporary CUDA allocation plateaus between 16 (2 chunks) and 32 (4 chunks) 1 MiB matrices."""
    dev = torch.device("cuda")

    def _measure_extra_peak_mib(count: int) -> float:
        torch.manual_seed(19)
        params = [nn.Parameter(torch.randn(256, 1024, device=dev, dtype=torch.float32)) for _ in range(count)]
        for p in params:
            p.grad = torch.randn_like(p)
        opt = HybridMuon([{"params": params, "use_muon": True}], lr=1e-2, weight_decay=0.01)
        opt.step()  # Materialize momentum_buffer steady state.
        torch.cuda.synchronize(dev)
        baseline = torch.cuda.memory_allocated(dev)
        torch.cuda.reset_peak_memory_stats(dev)
        opt.step()
        torch.cuda.synchronize(dev)
        return (torch.cuda.max_memory_allocated(dev) - baseline) / (1024**2)

    peak_16 = _measure_extra_peak_mib(16)
    peak_32 = _measure_extra_peak_mib(32)
    assert peak_32 <= peak_16 + 8.0, (
        f"Peak VRAM grew unexpectedly from 16 ({peak_16:.1f} MiB) to 32 ({peak_32:.1f} MiB)"
    )
