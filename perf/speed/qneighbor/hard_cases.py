"""Handcrafted hard / pathological '错题本' test cases for qneighbor (Scheme A).

Compact/medium hard cases are frozen in `data/hard_cases.npz` (~250 KB) for 100%
cross-version coordinate reproducibility. Giant point clouds (50k/100k) are generated
deterministically with NumPy PCG64 (`np.random.default_rng`) to keep git < 1 MB.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

DATA_DIR = Path(__file__).resolve().parent / "data"
NPZ_PATH = DATA_DIR / "hard_cases.npz"
SEED = 20261202


@dataclass
class HardCase:
    suite: str
    name: str
    kind: str  # "obc" or "pbc"
    pos: torch.Tensor
    batch: torch.Tensor
    cell: torch.Tensor | None = None
    pbc: torch.Tensor | bool = True
    k_override: int | None = None


def _generate_frozen_dict() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(SEED)
    arrays: dict[str, np.ndarray] = {}
    names: list[str] = []

    def add(
        name: str,
        suite: str,
        kind: str,
        pos: np.ndarray,
        batch: np.ndarray,
        cell: np.ndarray | None = None,
        k_override: int = 0,
    ):
        names.append(name)
        arrays[f"{name}__suite"] = np.array(suite)
        arrays[f"{name}__kind"] = np.array(kind)
        arrays[f"{name}__pos"] = pos
        arrays[f"{name}__batch"] = batch.astype(np.int64)
        arrays[f"{name}__k"] = np.array(k_override, dtype=np.int64)
        if cell is not None:
            arrays[f"{name}__cell"] = cell

    # 1. Large single-graph OBC (10k)
    L10 = (10000 / 0.1) ** (1 / 3)
    add(
        "hard_obc_single_10k",
        "hard_obc",
        "obc",
        rng.random((10000, 3), dtype=np.float32) * np.float32(L10),
        np.zeros(10000, dtype=np.int64),
    )

    # 2. All-3-axis tiny primitive cell (3.0x3.0x3.0 A, 4 atoms/cell, B=32 -> 729x image box at r=12)
    B, Nc = 32, 4
    base_frac = np.array(
        [[0.0, 0.0, 0.0], [0.5, 0.5, 0.0], [0.5, 0.0, 0.5], [0.0, 0.5, 0.5]],
        dtype=np.float32,
    )
    cell_tiny = np.broadcast_to(np.eye(3, dtype=np.float32) * 3.0, (B, 3, 3)).copy()
    jitter = rng.standard_normal((B, Nc, 3), dtype=np.float32) * np.float32(0.05)
    pos_tiny = (base_frac[None, :, :] * 3.0 + jitter).reshape(-1, 3)
    batch_tiny = np.repeat(np.arange(B, dtype=np.int64), Nc)
    add("hard_pbc_tiny_3d_cell_32x4", "hard_pbc", "pbc", pos_tiny, batch_tiny, cell=cell_tiny)

    # 3. Perfect FCC crystal (exact symmetric distance ties at shell boundaries, 8x8x8x4 = 2048 atoms)
    a = np.float32(4.0)
    grid = np.arange(8, dtype=np.float32)
    gx, gy, gz = np.meshgrid(grid, grid, grid, indexing="ij")
    origins = np.stack((gx, gy, gz), axis=-1).reshape(-1, 1, 3)
    pos_fcc = ((origins + base_frac[None, :, :]) * a).reshape(-1, 3)
    cell_fcc = np.eye(3, dtype=np.float32) * (8.0 * a)
    add("hard_pbc_exact_ties_fcc_2k", "hard_pbc", "pbc", pos_fcc, np.zeros(len(pos_fcc), dtype=np.int64), cell=cell_fcc)

    # 4. Extreme skewed batch OBC: 1x4096 + 63x16
    L_big = (4096 / 0.1) ** (1 / 3)
    pos_big = rng.random((4096, 3), dtype=np.float32) * np.float32(L_big)
    pos_small = rng.standard_normal((63 * 16, 3), dtype=np.float32) * np.float32(2.5)
    pos_skew = np.concatenate((pos_big, pos_small), axis=0)
    counts_skew = np.array([4096] + [16] * 63, dtype=np.int64)
    batch_skew = np.repeat(np.arange(64, dtype=np.int64), counts_skew)
    add("hard_obc_skewed_1x4k_63x16", "hard_obc", "obc", pos_skew, batch_skew)

    # 5. Extreme sparse/hollow gap OBC: two 512-atom clusters 500 A apart in one graph
    c1 = rng.standard_normal((512, 3), dtype=np.float32) * np.float32(8.0)
    c2 = rng.standard_normal((512, 3), dtype=np.float32) * np.float32(8.0) + np.array(
        [500.0, 0.0, 0.0], dtype=np.float32
    )
    pos_gap = np.concatenate((c1, c2), axis=0)
    add("hard_obc_sparse_500A_gap", "hard_obc", "obc", pos_gap, np.zeros(len(pos_gap), dtype=np.int64))

    # 6. High-k (k=128) and FP64 bulk PBC (N=4096)
    L4 = (4096 / 0.1) ** (1 / 3)
    pos4 = rng.random((4096, 3), dtype=np.float32) * np.float32(L4)
    cell4 = np.eye(3, dtype=np.float32) * np.float32(L4)
    batch4 = np.zeros(4096, dtype=np.int64)
    add("hard_pbc_bulk_4k_k128", "hard_pbc", "pbc", pos4, batch4, cell=cell4, k_override=128)
    add("hard_pbc_bulk_4k_fp64", "hard_pbc", "pbc", pos4.astype(np.float64), batch4, cell=cell4.astype(np.float64))

    arrays["case_names"] = np.asarray(names, dtype=str)
    return arrays


def save_frozen_hard_cases(out_path: Path = NPZ_PATH) -> dict:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    arrays = _generate_frozen_dict()
    np.savez_compressed(out_path, **arrays)
    h = hashlib.sha256(out_path.read_bytes()).hexdigest()
    meta = {
        "file": out_path.name,
        "sha256": h,
        "size_bytes": out_path.stat().st_size,
        "frozen_cases": arrays["case_names"].tolist(),
        "generated_giant_cases": ["hard_obc_single_50k", "hard_pbc_bulk_32k", "hard_pbc_bulk_100k"],
    }
    manifest_path = out_path.parent / "manifest.json"
    if manifest_path.exists():
        m = json.loads(manifest_path.read_text())
        m["hard_cases"] = meta
        manifest_path.write_text(json.dumps(m, indent=2) + "\n")
    return meta


def build_hard_cases(device: str = "cuda", npz_path: Path = NPZ_PATH) -> list[HardCase]:
    cases: list[HardCase] = []
    # Load frozen compact/medium hard cases from data/hard_cases.npz
    with np.load(npz_path, allow_pickle=False) as z:
        for name in z["case_names"].tolist():
            suite = str(z[f"{name}__suite"])
            kind = str(z[f"{name}__kind"])
            pos = torch.from_numpy(z[f"{name}__pos"].copy()).to(device=device).contiguous()
            batch = torch.from_numpy(z[f"{name}__batch"].copy()).to(device=device)
            k_ov = int(z[f"{name}__k"])
            cell = (
                torch.from_numpy(z[f"{name}__cell"].copy()).to(device=device).contiguous()
                if f"{name}__cell" in z.files
                else None
            )
            cases.append(HardCase(suite, name, kind, pos, batch, cell=cell, pbc=True, k_override=k_ov or None))

    # Deterministic NumPy PCG64 generation for giant 50k/100k clouds (bit-identical across versions)
    rng = np.random.default_rng(SEED + 999)
    L50 = (50000 / 0.1) ** (1 / 3)
    pos50 = torch.from_numpy(rng.random((50000, 3), dtype=np.float32) * np.float32(L50)).to(device=device)
    cases.append(
        HardCase("hard_obc", "hard_obc_single_50k", "obc", pos50, torch.zeros(50000, dtype=torch.long, device=device))
    )

    for n in (32768, 100000):
        L = (n / 0.1) ** (1 / 3)
        p = torch.from_numpy(rng.random((n, 3), dtype=np.float32) * np.float32(L)).to(device=device)
        b = torch.zeros(n, dtype=torch.long, device=device)
        c = torch.eye(3, device=device, dtype=torch.float32) * float(L)
        cases.append(HardCase("hard_pbc", f"hard_pbc_bulk_{n // 1000}k", "pbc", p, b, cell=c, pbc=True))

    return cases


if __name__ == "__main__":
    meta = save_frozen_hard_cases()
    print(f"Wrote {NPZ_PATH} ({meta['size_bytes'] / 1024:.1f} KB, sha256={meta['sha256'][:12]}...)")
