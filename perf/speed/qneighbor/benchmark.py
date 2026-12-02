"""Standardized qneighbor performance & correctness evaluation suite.

Fixed default cutoffs: 6.0 and 12.0.
Evaluates:
  1. Real stratified OBC dataset (QM9 + QO2Mol, data/obc_stratified.npz)
  2. Real stratified PBC dataset (OC20 + OC22, data/pbc_stratified.npz) + mixed-PBC & unwrapped views
  3. Handcrafted '错题本' hard cases (hard_cases.py): large single OBC, large bulk PBC,
     all-3-axis tiny primitive cell, exact FCC distance ties, skewed batch, 500 A sparse gap, high-k, FP64
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hard_cases import build_hard_cases

DATA_DIR = Path(__file__).resolve().parent / "data"
DEFAULT_CUTOFFS = (6.0, 12.0)


@dataclass
class EvalCase:
    suite: str
    name: str
    kind: str  # "obc" or "pbc"
    pos: torch.Tensor
    batch: torch.Tensor
    cell: torch.Tensor | None = None
    pbc: torch.Tensor | bool = True
    k_override: int | None = None


def _load_npz(path: Path) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as z:
        out: dict[str, Any] = {}
        for k in z.files:
            arr = z[k]
            if arr.dtype.kind in ("U", "S"):
                out[k] = arr.tolist()
            else:
                out[k] = torch.from_numpy(arr.copy())
        return out


def _slice_dataset(
    data: dict[str, Any], mask: torch.Tensor, is_periodic: bool, device: str
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    ptr = data["ptr"]
    idxs = mask.nonzero(as_tuple=True)[0].tolist()
    pos_parts = [data["pos"][ptr[i] : ptr[i + 1]] for i in idxs]
    counts = torch.tensor([len(p) for p in pos_parts], dtype=torch.long)
    pos = torch.cat(pos_parts, dim=0).to(device=device, dtype=torch.float32).contiguous()
    batch = torch.repeat_interleave(torch.arange(len(idxs), dtype=torch.long), counts).to(device=device)
    if is_periodic:
        cell = data["cell"][idxs].to(device=device, dtype=torch.float32).contiguous()
        pbc = data["pbc"][idxs].to(device=device, dtype=torch.bool).contiguous()
        return pos, batch, cell, pbc
    return pos, batch, None, None


def load_eval_cases(data_dir: Path, device: str = "cuda", include_hard: bool = True) -> list[EvalCase]:
    cases: list[EvalCase] = []

    # 1. Stratified OBC (.npz)
    obc_data = _load_npz(data_dir / "obc_stratified.npz")
    for sid, sname in enumerate(obc_data["stratum_names"]):
        pos, batch, _, _ = _slice_dataset(obc_data, obc_data["stratum_id"] == sid, False, device)
        cases.append(EvalCase("obc_stratum", sname, "obc", pos, batch))
    pos, batch, _, _ = _slice_dataset(
        obc_data, torch.ones(len(obc_data["stratum_id"]), dtype=torch.bool), False, device
    )
    cases.append(EvalCase("obc_full", "obc_all_512", "obc", pos, batch))

    # 2. Stratified PBC (.npz)
    pbc_data = _load_npz(data_dir / "pbc_stratified.npz")
    for sid, sname in enumerate(pbc_data["stratum_names"]):
        pos, batch, cell, pbc = _slice_dataset(pbc_data, pbc_data["stratum_id"] == sid, True, device)
        cases.append(EvalCase("pbc_stratum", sname, "pbc", pos, batch, cell=cell, pbc=pbc))

    all_mask = torch.ones(len(pbc_data["stratum_id"]), dtype=torch.bool)
    pos, batch, cell, pbc = _slice_dataset(pbc_data, all_mask, True, device)
    cases.append(EvalCase("pbc_full", "pbc_all_512", "pbc", pos, batch, cell=cell, pbc=pbc))

    # Mixed-PBC slab view: disable periodicity along each cell's longest axis
    aniso_sid = pbc_data["stratum_names"].index("pbc_high_aniso_slab")
    pos_a, batch_a, cell_a, _ = _slice_dataset(pbc_data, pbc_data["stratum_id"] == aniso_sid, True, device)
    longest_axis = cell_a.norm(dim=-1).argmax(dim=-1)
    pbc_mixed = torch.ones((len(cell_a), 3), dtype=torch.bool, device=device)
    pbc_mixed[torch.arange(len(cell_a), device=device), longest_axis] = False
    cases.append(EvalCase("pbc_edge", "pbc_mixed_slab_64", "pbc", pos_a, batch_a, cell=cell_a, pbc=pbc_mixed))

    # Unwrapped coordinates stress view
    gen = torch.Generator(device=device).manual_seed(12345)
    ext_sid = pbc_data["stratum_names"].index("pbc_extreme")
    pos_e, batch_e, cell_e, pbc_e = _slice_dataset(pbc_data, pbc_data["stratum_id"] == ext_sid, True, device)
    int_shifts = torch.randint(-3, 4, (len(pos_e), 3), device=device, generator=gen).to(pos_e.dtype)
    pos_unwrapped = pos_e + (int_shifts[:, None, :] @ cell_e[batch_e]).squeeze(1)
    cases.append(
        EvalCase("pbc_edge", "pbc_unwrapped_extreme_64", "pbc", pos_unwrapped, batch_e, cell=cell_e, pbc=pbc_e)
    )

    # 3. Handcrafted hard cases ('错题本')
    if include_hard:
        for hc in build_hard_cases(device=device):
            cases.append(EvalCase(hc.suite, hc.name, hc.kind, hc.pos, hc.batch, hc.cell, hc.pbc, hc.k_override))

    return cases


def _canonicalize_pbc(result: Any) -> torch.Tensor:
    edges, offsets = result
    if edges.numel() == 0:
        return torch.empty((0, 5), dtype=torch.long, device=edges.device)
    rows = torch.cat((edges[1:2].T, edges[0:1].T, offsets), dim=1)
    for col in (4, 3, 2, 1, 0):
        rows = rows[rows[:, col].argsort(stable=True)]
    return rows


def verify_outputs(ref_out: Any, test_out: Any, kind: str) -> str:
    if kind == "obc":
        # Public OBC contract promises exact (target, squared_distance, source) order.
        if ref_out.shape != test_out.shape:
            return f"SHAPE({tuple(ref_out.shape)} vs {tuple(test_out.shape)})"
        if torch.equal(ref_out, test_out):
            return "OK"
        diff = int((ref_out != test_out).any(dim=0).sum().item())
        return f"ORDER_OR_VAL_DIFF({diff}/{ref_out.shape[1]})"
    r1 = _canonicalize_pbc(ref_out)
    r2 = _canonicalize_pbc(test_out)
    if r1.shape != r2.shape:
        return f"SHAPE({tuple(r1.shape)} vs {tuple(r2.shape)})"
    if torch.equal(r1, r2):
        return "OK"
    diff = int((r1 != r2).any(dim=-1).sum().item())
    return f"DIFF({diff}/{len(r1)})"


def time_case(
    fn: Callable, case: EvalCase, cutoff: float, cap: int, warmup: int = 3, iters: int = 10
) -> tuple[float, float, Any]:
    kwargs = {} if case.kind == "obc" else {"cell": case.cell, "pbc": case.pbc}
    out = None
    for _ in range(warmup):
        out = fn(case.pos, cutoff, case.batch, cap, **kwargs)
    torch.cuda.synchronize()
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    t0 = time.perf_counter()
    ev0.record()
    for _ in range(iters):
        out = fn(case.pos, cutoff, case.batch, cap, **kwargs)
    ev1.record()
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    return ev0.elapsed_time(ev1) / iters, (t1 - t0) * 1000 / iters, out


def load_backend(spec: str):
    if spec == "warp":
        return importlib.import_module("qqtools.plugins.qneighbor.cuda.warp")
    if spec == "triton":
        return importlib.import_module("qqtools.plugins.qneighbor.cuda.triton")
    return importlib.import_module(spec)


def main():
    parser = argparse.ArgumentParser(description="Standardized qneighbor evaluation suite.")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--cutoffs", type=float, nargs="+", default=list(DEFAULT_CUTOFFS))
    parser.add_argument("--k", type=int, default=32)
    parser.add_argument("--backends", type=str, nargs="+", default=["warp", "triton"])
    parser.add_argument("--only-hard", action="store_true")
    parser.add_argument("--no-hard", action="store_true")
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    backends = [(name, load_backend(name)) for name in args.backends]
    cases = load_eval_cases(args.data_dir, include_hard=not args.no_hard)
    if args.only_hard:
        cases = [c for c in cases if c.suite.startswith("hard_")]
    results: list[dict] = []

    for cutoff in args.cutoffs:
        print(f"\n==================== cutoff = {cutoff:.1f}, default k = {args.k} ====================")
        header = f"{'Case':<28} | {'N':<7} | " + " | ".join(f"{name:<13}" for name, _ in backends) + " | Match"
        print(header)
        print("-" * len(header))
        for c in cases:
            cap = c.k_override if c.k_override is not None else args.k
            row_cells = []
            outputs = []
            rec = {
                "cutoff": cutoff,
                "k": cap,
                "suite": c.suite,
                "case": c.name,
                "kind": c.kind,
                "n": len(c.pos),
                "timings_ms": {},
            }
            errors = []
            for name, mod in backends:
                fn = mod.neighbor_list_obc if c.kind == "obc" else mod.neighbor_list_pbc
                try:
                    gpu_ms, wall_ms, out = time_case(fn, c, cutoff, cap, iters=args.iters)
                    row_cells.append(f"{wall_ms:7.3f}ms    ")
                    rec["timings_ms"][name] = {"gpu_ms": round(gpu_ms, 4), "wall_ms": round(wall_ms, 4)}
                    outputs.append(out)
                except Exception as e:
                    err = type(e).__name__
                    row_cells.append(f"{'ERR:' + err[:9]:<13}")
                    rec["timings_ms"][name] = {"error": str(e)}
                    errors.append(f"{name}:{err}")
                    outputs.append(None)
            ref_out = next((o for o in outputs if o is not None), None)
            checks = []
            for (name, _), out in zip(backends, outputs):
                if out is not None and ref_out is not None and out is not ref_out:
                    checks.append(f"{name}:{verify_outputs(ref_out, out, c.kind)}")
            if errors:
                match_str = "ERROR(" + ",".join(errors) + ")"
            elif not checks:
                match_str = "UNCOMPARED"
            elif all(ch.endswith(":OK") for ch in checks):
                match_str = "OK"
            else:
                match_str = " ".join(checks)
            rec["match"] = match_str
            results.append(rec)
            print(f"{c.name:<28} | {len(c.pos):<7} | " + " | ".join(row_cells) + f" | {match_str}")

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(results, indent=2) + "\n")
        print(f"\nSaved JSON report to {args.json_out}")


if __name__ == "__main__":
    main()
