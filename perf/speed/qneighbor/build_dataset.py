"""Build compact, stratified OBC & PBC benchmark datasets for perf/qneighbor.

Sources:
- OBC: QM9 (valid_one_hot.pt) + QO2Mol (QO2Mol26_Main_chunk9.pkl, QO2Mol26_OOD_large.pkl)
- PBC: OC20 (s2ef_val_id.lmdb) + OC22 (val_id.lmdb)

Produces:
- perf/qneighbor/data/obc_stratified.pt  (512 samples, ~250 KB)
- perf/qneighbor/data/pbc_stratified.pt  (512 samples, ~600 KB)
- perf/qneighbor/data/manifest.json      (stratum definitions, stats, SHA256)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
from pathlib import Path

import lmdb
import numpy as np
import torch

SEED = 20261202
DEFAULT_OUT_DIR = Path(__file__).resolve().parent / "data"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def obc_metrics(pos: np.ndarray) -> tuple[float, float, float]:
    """Return (diameter, aspect_ratio, density_proxy) for an OBC molecule."""
    p = np.asarray(pos, dtype=np.float64)
    n = len(p)
    if n < 3:
        return 0.0, 1.0, 0.0
    centered = p - p.mean(axis=0, keepdims=True)
    s = np.linalg.svd(centered, compute_uv=False)
    aspect = float(s[0] / max(s[2], 1e-3))
    extent = p.max(axis=0) - p.min(axis=0)
    diam = float(np.linalg.norm(extent))
    vol = max(float(np.prod(extent + 1.0)), 1.0)
    density = float(n / vol)
    return diam, aspect, density


def pbc_metrics(cell: np.ndarray) -> tuple[float, float, float, float] | None:
    """Return (min_height, max_height, aniso, skew) for a 3x3 row-vector cell."""
    c = np.asarray(cell, dtype=np.float64).reshape(3, 3)
    norms = np.linalg.norm(c, axis=1)
    vol = abs(float(np.linalg.det(c)))
    if not np.isfinite(vol) or vol < 1e-9:
        return None
    inv = np.linalg.inv(c)
    heights = 1.0 / np.linalg.norm(inv, axis=0)
    if not np.all(np.isfinite(heights)) or heights.min() <= 0:
        return None
    min_h = float(heights.min())
    max_h = float(heights.max())
    aniso = max_h / min_h
    skew = float((norms[0] * norms[1] * norms[2]) / vol)
    return min_h, max_h, aniso, skew


def sample_indices(pool: list[int], count: int, rng: np.random.Generator, used: set[int]) -> list[int]:
    avail = [i for i in pool if i not in used]
    if len(avail) <= count:
        chosen = avail
    else:
        chosen = rng.choice(avail, size=count, replace=False).tolist()
    used.update(chosen)
    return chosen


def summarize(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "min": round(float(arr.min()), 3),
        "p50": round(float(np.median(arr)), 3),
        "p95": round(float(np.percentile(arr, 95)), 3),
        "max": round(float(arr.max()), 3),
    }


def build_obc(qm9_path: Path, qo2mol_ood_path: Path, out_dir: Path, per_stratum: int = 64) -> dict:
    rng = np.random.default_rng(SEED)
    records: list[dict] = []

    # 1. Load QM9 valid (10k molecules)
    d, slices = torch.load(qm9_path, weights_only=False)
    pos_all = d.pos.numpy().astype(np.float32)
    ptr = slices["pos"].numpy()
    for i in range(len(ptr) - 1):
        p = pos_all[ptr[i] : ptr[i + 1]]
        if not np.all(np.isfinite(p)):
            continue
        diam, aspect, dens = obc_metrics(p)
        records.append(
            {
                "source": "qm9",
                "src_idx": i,
                "pos": p,
                "n": len(p),
                "diam": diam,
                "aspect": aspect,
                "density": dens,
            }
        )

    # 2. Load QO2Mol OOD_large (280k molecules spanning N=6..111; scan stride to keep fast while preserving all extremes)
    with qo2mol_ood_path.open("rb") as f:
        qo_raw = pickle.load(f)
    # Include all N >= 60 (large tail) + 40k uniformly strided across the full file
    stride = max(1, len(qo_raw) // 40000)
    qo_indices = set(range(0, len(qo_raw), stride))
    for i, item in enumerate(qo_raw):
        if item["atom_count"] >= 55 or item["atom_count"] <= 8:
            qo_indices.add(i)
    for i in sorted(qo_indices):
        item = qo_raw[i]
        p = np.asarray(item["coordinates"], dtype=np.float32)
        if p.ndim != 2 or p.shape[1] != 3 or not np.all(np.isfinite(p)):
            continue
        diam, aspect, dens = obc_metrics(p)
        records.append(
            {
                "source": "qo2mol",
                "src_idx": i,
                "pos": p,
                "n": len(p),
                "diam": diam,
                "aspect": aspect,
                "density": dens,
            }
        )

    used: set[int] = set()
    strata_picks: list[tuple[str, list[int]]] = []

    # Dedicated extreme stratum first (so extremes are guaranteed)
    ext_n = per_stratum // 4
    ext_ids: list[int] = []
    # Top largest N
    for idx in sorted(range(len(records)), key=lambda i: records[i]["n"], reverse=True):
        if idx not in used:
            ext_ids.append(idx)
            used.add(idx)
            if len(ext_ids) >= ext_n:
                break
    # Top highest aspect ratio (elongated / flat chains, N >= 12)
    for idx in sorted(
        (i for i in range(len(records)) if records[i]["n"] >= 12),
        key=lambda i: records[i]["aspect"],
        reverse=True,
    ):
        if idx not in used:
            ext_ids.append(idx)
            used.add(idx)
            if len(ext_ids) >= 2 * ext_n:
                break
    # Top highest local density (N >= 16)
    for idx in sorted(
        (i for i in range(len(records)) if records[i]["n"] >= 16),
        key=lambda i: records[i]["density"],
        reverse=True,
    ):
        if idx not in used:
            ext_ids.append(idx)
            used.add(idx)
            if len(ext_ids) >= 3 * ext_n:
                break
    # Smallest N (tiny edge molecules)
    for idx in sorted(range(len(records)), key=lambda i: (records[i]["n"], records[i]["diam"])):
        if idx not in used:
            ext_ids.append(idx)
            used.add(idx)
            if len(ext_ids) >= per_stratum:
                break

    strata_defs = [
        ("qm9_tiny", [i for i, r in enumerate(records) if r["source"] == "qm9" and r["n"] <= 14]),
        ("qm9_typical", [i for i, r in enumerate(records) if r["source"] == "qm9" and r["n"] >= 15]),
        (
            "qo2mol_small_compact",
            [i for i, r in enumerate(records) if r["source"] == "qo2mol" and 16 <= r["n"] <= 32 and r["aspect"] < 2.5],
        ),
        (
            "qo2mol_small_elongated",
            [i for i, r in enumerate(records) if r["source"] == "qo2mol" and 16 <= r["n"] <= 32 and r["aspect"] >= 2.5],
        ),
        (
            "qo2mol_medium_compact",
            [i for i, r in enumerate(records) if r["source"] == "qo2mol" and 33 <= r["n"] <= 64 and r["aspect"] < 2.5],
        ),
        (
            "qo2mol_medium_elongated",
            [i for i, r in enumerate(records) if r["source"] == "qo2mol" and 33 <= r["n"] <= 64 and r["aspect"] >= 2.5],
        ),
        ("qo2mol_large", [i for i, r in enumerate(records) if r["source"] == "qo2mol" and r["n"] >= 65]),
    ]
    for name, pool in strata_defs:
        picks = sample_indices(pool, per_stratum, rng, used)
        strata_picks.append((name, picks))
    strata_picks.append(("obc_extreme", ext_ids))

    # Pack into flat tensor format
    pos_list: list[torch.Tensor] = []
    ptr_list = [0]
    stratum_ids: list[int] = []
    stratum_names: list[str] = []
    sources: list[str] = []
    strata_meta: dict[str, dict] = {}

    for sid, (name, picks) in enumerate(strata_picks):
        stratum_names.append(name)
        ns, diams, aspects = [], [], []
        for idx in picks:
            r = records[idx]
            pos_list.append(torch.from_numpy(r["pos"].copy()))
            ptr_list.append(ptr_list[-1] + r["n"])
            stratum_ids.append(sid)
            sources.append(r["source"])
            ns.append(r["n"])
            diams.append(r["diam"])
            aspects.append(r["aspect"])
        strata_meta[name] = {
            "stratum_id": sid,
            "count": len(picks),
            "atoms": int(sum(ns)),
            "natoms": summarize(ns),
            "diameter": summarize(diams),
            "aspect_ratio": summarize(aspects),
        }

    out_path = out_dir / "obc_stratified.npz"
    np.savez_compressed(
        out_path,
        pos=torch.cat(pos_list, dim=0).numpy(),
        ptr=np.asarray(ptr_list, dtype=np.int64),
        stratum_id=np.asarray(stratum_ids, dtype=np.int64),
        stratum_names=np.asarray(stratum_names, dtype=str),
        sources=np.asarray(sources, dtype=str),
    )
    return {
        "file": out_path.name,
        "sha256": sha256_file(out_path),
        "size_bytes": out_path.stat().st_size,
        "samples": len(stratum_ids),
        "total_atoms": int(ptr_list[-1]),
        "strata": strata_meta,
    }


def _scan_lmdb(path: Path, source_name: str, max_scan: int) -> list[dict]:
    records: list[dict] = []
    env = lmdb.open(str(path), subdir=False, readonly=True, lock=False)
    with env.begin() as txn:
        total = txn.stat()["entries"]
        stride = max(1, total // max_scan)
        for idx, (k, v) in enumerate(txn.cursor()):
            if k == b"length":
                continue
            if idx % stride != 0:
                continue
            obj = pickle.loads(v)
            pos = np.asarray(obj["pos"], dtype=np.float32)
            cell = np.asarray(obj["cell"], dtype=np.float32).reshape(3, 3)
            if pos.ndim != 2 or pos.shape[1] != 3 or not np.all(np.isfinite(pos)) or not np.all(np.isfinite(cell)):
                continue
            m = pbc_metrics(cell)
            if m is None:
                continue
            pbc_raw = obj.get("pbc", None)
            if pbc_raw is None:
                pbc = np.array([True, True, True], dtype=bool)
            else:
                pbc = np.asarray(pbc_raw, dtype=bool).reshape(3)
            min_h, max_h, aniso, skew = m
            records.append(
                {
                    "source": source_name,
                    "src_idx": idx,
                    "pos": pos,
                    "cell": cell,
                    "pbc": pbc,
                    "n": len(pos),
                    "min_h": min_h,
                    "max_h": max_h,
                    "aniso": aniso,
                    "skew": skew,
                }
            )
            if len(records) >= max_scan:
                break
    env.close()
    return records


def build_pbc(oc20_path: Path, oc22_path: Path, out_dir: Path, per_stratum: int = 64) -> dict:
    rng = np.random.default_rng(SEED + 1)
    records = _scan_lmdb(oc20_path, "oc20", 30000) + _scan_lmdb(oc22_path, "oc22", 30000)

    used: set[int] = set()
    strata_picks: list[tuple[str, list[int]]] = []

    # Dedicated extreme stratum: smallest min_h, largest skew, largest aniso, largest N
    ext_n = per_stratum // 4
    ext_ids: list[int] = []
    for key_fn, rev in (
        (lambda i: records[i]["min_h"], False),
        (lambda i: records[i]["skew"], True),
        (lambda i: records[i]["aniso"], True),
        (lambda i: records[i]["n"], True),
    ):
        target_len = len(ext_ids) + ext_n
        for idx in sorted(range(len(records)), key=key_fn, reverse=rev):
            if idx not in used:
                ext_ids.append(idx)
                used.add(idx)
                if len(ext_ids) >= target_len:
                    break

    strata_defs = [
        ("pbc_small_cell", [i for i, r in enumerate(records) if r["min_h"] < 5.0]),
        ("pbc_medium_cell_ortho", [i for i, r in enumerate(records) if 5.0 <= r["min_h"] < 9.0 and r["skew"] < 1.3]),
        ("pbc_large_cell_ortho", [i for i, r in enumerate(records) if r["min_h"] >= 9.0 and r["skew"] < 1.3]),
        ("pbc_skewed_moderate", [i for i, r in enumerate(records) if 1.3 <= r["skew"] < 2.0]),
        ("pbc_skewed_extreme", [i for i, r in enumerate(records) if r["skew"] >= 2.0]),
        ("pbc_high_aniso_slab", [i for i, r in enumerate(records) if r["aniso"] >= 7.0]),
        ("pbc_large_natoms", [i for i, r in enumerate(records) if r["n"] >= 130]),
    ]
    for name, pool in strata_defs:
        # Balance OC20 and OC22 when both exist in the pool
        oc20_pool = [i for i in pool if records[i]["source"] == "oc20"]
        oc22_pool = [i for i in pool if records[i]["source"] == "oc22"]
        half = per_stratum // 2
        picks = sample_indices(oc20_pool, half, rng, used) + sample_indices(oc22_pool, half, rng, used)
        if len(picks) < per_stratum:
            picks += sample_indices(pool, per_stratum - len(picks), rng, used)
        strata_picks.append((name, picks))
    strata_picks.append(("pbc_extreme", ext_ids))

    pos_list: list[torch.Tensor] = []
    cell_list: list[torch.Tensor] = []
    pbc_list: list[torch.Tensor] = []
    ptr_list = [0]
    stratum_ids: list[int] = []
    stratum_names: list[str] = []
    sources: list[str] = []
    strata_meta: dict[str, dict] = {}

    for sid, (name, picks) in enumerate(strata_picks):
        stratum_names.append(name)
        ns, min_hs, anisos, skews = [], [], [], []
        src_counts = {"oc20": 0, "oc22": 0}
        for idx in picks:
            r = records[idx]
            pos_list.append(torch.from_numpy(r["pos"].copy()))
            cell_list.append(torch.from_numpy(r["cell"].copy()))
            pbc_list.append(torch.from_numpy(r["pbc"].copy()))
            ptr_list.append(ptr_list[-1] + r["n"])
            stratum_ids.append(sid)
            sources.append(r["source"])
            src_counts[r["source"]] += 1
            ns.append(r["n"])
            min_hs.append(r["min_h"])
            anisos.append(r["aniso"])
            skews.append(r["skew"])
        strata_meta[name] = {
            "stratum_id": sid,
            "count": len(picks),
            "sources": src_counts,
            "atoms": int(sum(ns)),
            "natoms": summarize(ns),
            "min_height": summarize(min_hs),
            "aniso": summarize(anisos),
            "skew": summarize(skews),
        }

    out_path = out_dir / "pbc_stratified.npz"
    np.savez_compressed(
        out_path,
        pos=torch.cat(pos_list, dim=0).numpy(),
        ptr=np.asarray(ptr_list, dtype=np.int64),
        cell=torch.stack(cell_list, dim=0).numpy(),
        pbc=torch.stack(pbc_list, dim=0).numpy(),
        stratum_id=np.asarray(stratum_ids, dtype=np.int64),
        stratum_names=np.asarray(stratum_names, dtype=str),
        sources=np.asarray(sources, dtype=str),
    )
    return {
        "file": out_path.name,
        "sha256": sha256_file(out_path),
        "size_bytes": out_path.stat().st_size,
        "samples": len(stratum_ids),
        "total_atoms": int(ptr_list[-1]),
        "strata": strata_meta,
    }


def main():
    parser = argparse.ArgumentParser(description="Build stratified qneighbor perf datasets.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--per-stratum", type=int, default=64)
    parser.add_argument("--qm9", type=Path, default=Path("../lieformer/download/qm9/processed/valid_one_hot.pt"))
    parser.add_argument("--qo2mol", type=Path, default=Path("../QO2Mol/download/raw/QO2Mol26_OOD_large.pkl"))
    parser.add_argument("--oc20", type=Path, default=Path("../deepchem/download/oc20/processed/s2ef_val_id.lmdb"))
    parser.add_argument(
        "--oc22",
        type=Path,
        default=Path("../lieformer/download/oc22/processed/profiles/oc22_full_official_v1/val_id.lmdb"),
    )
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    obc_meta = build_obc(args.qm9, args.qo2mol, args.out_dir, args.per_stratum)
    pbc_meta = build_pbc(args.oc20, args.oc22, args.out_dir, args.per_stratum)
    manifest = {
        "seed": SEED,
        "per_stratum": args.per_stratum,
        "fixed_cutoffs": [6.0, 12.0],
        "obc": obc_meta,
        "pbc": pbc_meta,
    }
    manifest_path = args.out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote {manifest_path}")
    print(
        f"  OBC: {obc_meta['samples']} samples, {obc_meta['total_atoms']} atoms, {obc_meta['size_bytes'] / 1024:.1f} KB"
    )
    print(
        f"  PBC: {pbc_meta['samples']} samples, {pbc_meta['total_atoms']} atoms, {pbc_meta['size_bytes'] / 1024:.1f} KB"
    )


if __name__ == "__main__":
    main()
