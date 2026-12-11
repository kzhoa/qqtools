# QQTOOLS-COMPAT-0034
from __future__ import annotations

import json
import multiprocessing
import os
import pickle
import shutil
import stat
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pytest
import torch

import qqtools as qt
from qqtools.torch import qLmdbDatasetBase
from qqtools.torch import qSubView as TorchQSubView
from qqtools.torch.qdataset import qDictDataset, qLmdbDataset, qLmdbDatasetSimple, qSubView
from qqtools.torch.qdataset.qsubview import qSubView as ModuleQSubView

lmdb = pytest.importorskip("lmdb")


def _write_lmdb(path: Path, samples: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    env = lmdb.open(str(path), subdir=False, map_size=1 << 26)
    try:
        with env.begin(write=True) as txn:
            for idx, sample in enumerate(samples):
                txn.put(str(idx).encode("ascii"), pickle.dumps(sample))
            txn.put(b"length", pickle.dumps(len(samples)))
        env.sync()
    finally:
        env.close()


def _make_samples(n: int, *, shard_offset: int = 0) -> list[dict]:
    return [
        {
            "sid": 1000 + shard_offset + i,
            "fid": i % 7,
            "natoms": float(10 + ((i * 13) % 50)),
            "flag": bool(i % 2 == 0),
            "tag": f"s{shard_offset + i}",
        }
        for i in range(n)
    ]


class _SourceLmdbDataset(qLmdbDataset):
    def __init__(self, root: Path | None = None, *, files: list[str] | None = None, scale: float = 1.0, **kwargs):
        self._files = ["raw/shard0.lmdb", "raw/shard1.lmdb"] if files is None else files
        self.scale = scale
        super().__init__(root=root, **kwargs)

    @property
    def lmdb_files(self):
        return self._files

    def get_sample_cost(self, idx: int) -> float:
        return float(self.get(idx)["natoms"]) * self.scale


class _PostInitAttrLmdbDataset(qLmdbDataset):
    def __init__(self, root: Path | None = None, *, scale: float = 1.0, **kwargs):
        super().__init__(root=root, **kwargs)
        # Set after super().__init__ to verify post-init finalization sees subclass attributes.
        self.scale = scale

    @property
    def lmdb_files(self):
        return ["raw/shard0.lmdb", "raw/shard1.lmdb"]

    def get_sample_cost(self, idx: int) -> float:
        return float(self.get(idx)["natoms"]) * self.scale


class _ZeroBoilerplateLmdbDataset(qLmdbDataset):
    @property
    def lmdb_files(self):
        return ["raw/shard0.lmdb", "raw/shard1.lmdb"]

    def get_sample_cost(self, idx: int) -> float:
        return float(self.get(idx)["natoms"])


class _HelperSpawningLmdbDataset(qLmdbDataset):
    def __init__(self, root: Path, **kwargs):
        self.helper = _ZeroBoilerplateLmdbDataset(root=root)
        super().__init__(root=root, **kwargs)

    @property
    def lmdb_files(self):
        return ["raw/shard0.lmdb", "raw/shard1.lmdb"]


class _PlainLmdbBase(qLmdbDatasetBase):
    def __init__(self, root: Path, files: list[str]):
        self._files = files
        super().__init__(root=root)

    @property
    def processed_file_names(self):
        return []

    @property
    def lmdb_files(self):
        return self._files


class _CountingCostLmdbDataset(_ZeroBoilerplateLmdbDataset):
    cost_calls: list[int] = []

    def get_sample_cost(self, idx: int) -> float:
        type(self).cost_calls.append(idx)
        return float(self.get(idx)["natoms"])


class _LoadDataDictDataset(qDictDataset):
    load_calls = 0

    @property
    def processed_file_names(self):
        return ["items.pt"]

    def process(self):
        data = [{"sid": i, "val": float(i * 2)} for i in range(12)]
        torch.save(data, self.processed_paths[0])

    def load_data(self):
        type(self).load_calls += 1
        return torch.load(self.processed_paths[0], weights_only=False)


class _LegacyDictDatasetNoLoadData(qDictDataset):
    @property
    def processed_file_names(self):
        return ["items.pt"]

    def process(self):
        torch.save([{"sid": i} for i in range(6)], self.processed_paths[0])


class _CustomInitDictDataset(qDictDataset):
    def __init__(self, root=None, tag="x"):
        super().__init__(root=root)
        self.tag = tag


class _OverrideGetDictDataset(qDictDataset):
    def len(self):
        return 4

    def get(self, idx):
        return {"sid": idx}


class _SimpleLmdb(qLmdbDatasetSimple):
    def get_key(self, idx) -> bytes:
        return str(idx).encode("ascii")

    def parse_value(self, v):
        return pickle.loads(v)


def _mp_materialize_worker(root_str: str, subview_id: str, queue) -> None:
    try:
        ds = _ZeroBoilerplateLmdbDataset.from_subview(
            subview_id,
            root=Path(root_str),
            materialize=True,
            balance_mode="rewrite",
        )
        try:
            queue.put((len(ds), [ds[i]["sid"] for i in range(len(ds))]))
        finally:
            ds.close()
    except Exception as exc:  # pragma: no cover - surfaced via assertion
        queue.put(("ERR", repr(exc)))


@pytest.fixture
def lmdb_root(tmp_path: Path) -> Path:
    _write_lmdb(tmp_path / "raw" / "shard0.lmdb", _make_samples(10, shard_offset=0))
    _write_lmdb(tmp_path / "raw" / "shard1.lmdb", _make_samples(10, shard_offset=100))
    return tmp_path


def test_qsubview_exports_match():
    assert qt.qSubView is qSubView
    assert TorchQSubView is qSubView
    assert ModuleQSubView is qSubView


def test_save_load_roundtrip_deterministic_and_verification(lmdb_root: Path):
    src = _SourceLmdbDataset(root=lmdb_root)
    sv_dir = lmdb_root / "subviews" / "broad_200k" / "train"
    indices = np.array([15, 2, 19, 0, 7, 11], dtype=np.int64)
    try:
        sv = qSubView.save(
            sv_dir,
            src,
            indices,
            id="broad_200k/train",
            verify_fields=["sid", "fid", "natoms", "flag", "tag"],
            num_checks=4,
            meta={"dataset": "demo", "seed": 42, "created": "2026-12-11"},
        )
    finally:
        src.close()

    assert sv.id == "broad_200k/train"
    assert sv.source_size == 20
    assert len(sv) == 6
    assert sv.indices.dtype == np.int64
    assert sv.indices.flags.writeable is False
    assert np.array_equal(sv.indices, indices)
    assert len(sv.checks) == 4

    with pytest.raises(FileExistsError):
        qSubView.save(sv_dir, src, indices, id="broad_200k/train", overwrite=False)

    sv2 = qSubView.save(
        sv_dir,
        src,
        indices,
        id="broad_200k/train",
        verify_fields=["sid", "fid", "natoms", "flag", "tag"],
        num_checks=4,
        meta={"dataset": "demo", "seed": 42, "created": "2026-12-11"},
        overwrite=True,
    )
    assert sv2.sha256 == sv.sha256

    loaded_from_yaml = qSubView.load(sv_dir / "subview.yaml")
    assert loaded_from_yaml.sha256 == sv.sha256
    assert np.array_equal(loaded_from_yaml.indices, indices)

    src_check = _SourceLmdbDataset(root=lmdb_root)
    try:
        loaded_from_yaml.verify_against_dataset(src_check)
        assert src_check._environments is None
    finally:
        src_check.close()


def test_save_empty_subview_samples_checks_from_source(lmdb_root: Path):
    src = _SourceLmdbDataset(root=lmdb_root)
    sv_dir = lmdb_root / "subviews" / "empty_sv"
    try:
        sv = qSubView.save(
            sv_dir,
            src,
            [],
            id="empty_sv",
            verify_fields=["sid"],
            num_checks=3,
        )
    finally:
        src.close()
    assert len(sv) == 0
    assert sv.indices.shape == (0,)
    assert sv.indices.dtype == np.int64
    assert len(sv.checks) == 3

    sv_no_checks = qSubView.save(
        lmdb_root / "subviews" / "empty_no_checks",
        src,
        [],
        id="empty_no_checks",
        verify_fields=None,
        num_checks=0,
    )
    assert sv_no_checks.checks == []


def test_scalar_normalization_types_and_reordered_lmdb_checks(tmp_path: Path):
    ds = qDictDataset(
        data_list=[
            {
                "t": torch.tensor([7]),
                "arr": np.array([2.5]),
                "np_i": np.int32(9),
                "b": True,
                "f_nan": float("nan"),
                "f_inf": float("-inf"),
                "s": "ok",
            },
            {
                "t": torch.tensor([8]),
                "arr": np.array([3.5]),
                "np_i": np.int32(10),
                "b": False,
                "f_nan": 1.0,
                "f_inf": float("inf"),
                "s": "bad",
            },
        ]
    )
    sv_dir = tmp_path / "sv"
    sv = qSubView.save(
        sv_dir,
        ds,
        [0],
        id="scalars",
        verify_fields=["t", "arr", "np_i", "b", "f_nan", "f_inf", "s"],
        num_checks=1,
    )
    sv.verify_against_dataset(ds)

    # bool must never equal int 1
    bad_bool_ds = qDictDataset(
        data_list=[
            {
                "t": 7,
                "arr": 2.5,
                "np_i": 9,
                "b": 1,
                "f_nan": float("nan"),
                "f_inf": float("-inf"),
                "s": "ok",
            },
            ds[1],
        ]
    )
    with pytest.raises(ValueError, match="mismatch"):
        sv.verify_against_dataset(bad_bool_ds)

    # Missing field raises ValueError
    with pytest.raises(ValueError, match="missing"):
        sv.verify_against_dataset(qDictDataset(data_list=[{"t": 7}, ds[1]]))

    # Reordered LMDB shards fail checks
    _write_lmdb(tmp_path / "raw" / "shard0.lmdb", _make_samples(5, shard_offset=0))
    _write_lmdb(tmp_path / "raw" / "shard1.lmdb", _make_samples(5, shard_offset=100))
    lmdb_ds = _SourceLmdbDataset(root=tmp_path)
    lmdb_sv = qSubView.save(
        tmp_path / "subviews" / "lmdb_sv",
        lmdb_ds,
        [0, 6],
        id="lmdb_sv",
        verify_fields=["sid"],
        num_checks=2,
    )
    # Swap shards
    shutil.move(tmp_path / "raw" / "shard0.lmdb", tmp_path / "raw" / "tmp.lmdb")
    shutil.move(tmp_path / "raw" / "shard1.lmdb", tmp_path / "raw" / "shard0.lmdb")
    shutil.move(tmp_path / "raw" / "tmp.lmdb", tmp_path / "raw" / "shard1.lmdb")
    swapped_ds = _SourceLmdbDataset(root=tmp_path)
    with pytest.raises(ValueError, match="mismatch"):
        lmdb_sv.verify_against_dataset(swapped_ds)


def test_yaml_and_npz_schema_integrity_failures(tmp_path: Path):
    ds = qDictDataset(data_list=[{"sid": i} for i in range(5)])
    sv_dir = tmp_path / "sv"
    sv = qSubView.save(sv_dir, ds, [0, 2, 4], id="valid_sv", verify_fields=["sid"])
    yaml_path = sv_dir / "subview.yaml"
    npz_path = sv_dir / "indices.npz"

    # 1. Duplicate YAML key rejected
    dup_dir = tmp_path / "dup"
    shutil.copytree(sv_dir, dup_dir)
    (dup_dir / "subview.yaml").write_text(
        f'version: 1\nid: valid_sv\nid: other\nsha256: "{sv.sha256}"\nsource_size: 5\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Duplicate YAML"):
        qSubView.load(dup_dir)

    # 2. YAML date timestamp parsed as str in meta & hex scientific-notation sha256 preserved as str
    sci_sha = "1234" + "0" * 58 + "e1"
    sci_dir = tmp_path / "sci"
    sci_dir.mkdir()
    shutil.copy2(npz_path, sci_dir / "indices.npz")
    (sci_dir / "subview.yaml").write_text(
        f'version: 1\nid: sci_sv\nsha256: "{sci_sha}"\nsource_size: 5\nmeta:\n  created: 2026-12-11\n',
        encoding="utf-8",
    )
    loaded_sci = qSubView.load(sci_dir, verify=False)
    assert loaded_sci.sha256 == sci_sha
    assert isinstance(loaded_sci.meta["created"], str)
    assert loaded_sci.meta["created"] == "2026-12-11"

    # 3. SHA-256 mismatch
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        qSubView.load(sci_dir, verify=True)

    # 4. source_size mismatch
    bad_size_ds = qDictDataset(data_list=[{"sid": 0}])
    with pytest.raises(ValueError, match="source_size"):
        sv.verify_against_dataset(bad_size_ds)

    # 5. uint64 overflow
    u64_dir = tmp_path / "u64"
    u64_dir.mkdir()
    np.savez(u64_dir / "indices.npz", indices=np.array([2**63], dtype=np.uint64))
    (u64_dir / "subview.yaml").write_text(
        'version: 1\nid: u64_sv\nsha256: "' + "a" * 64 + '"\nsource_size: 5\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="uint64"):
        qSubView.load(u64_dir, verify=False)

    # 6. Corrupt npz & .npy disguised as .npz
    corrupt_dir = tmp_path / "corrupt"
    shutil.copytree(sv_dir, corrupt_dir)
    (corrupt_dir / "indices.npz").write_bytes(b"not a zip")
    with pytest.raises(ValueError, match="Invalid .npz"):
        qSubView.load(corrupt_dir, verify=False)

    np.save(corrupt_dir / "raw.npy", np.array([0, 1], dtype=np.int64))
    (corrupt_dir / "raw.npy").replace(corrupt_dir / "indices.npz")
    with pytest.raises(ValueError, match="Expected an .npz"):
        qSubView.load(corrupt_dir, verify=False)

    # 7. Invalid ids
    for bad_id in ["", "/a", "a/", "a/../b", ".hidden", "a/.hidden", "a\\b"]:
        with pytest.raises(ValueError, match="Invalid subview id"):
            qSubView(id=bad_id, source_size=5, sha256="a" * 64, indices=np.array([0], dtype=np.int64))

    # 8. Extra arrays in indices.npz are ignored
    extra_dir = tmp_path / "extra"
    extra_dir.mkdir()
    with zipfile.ZipFile(extra_dir / "indices.npz", "w") as zf:
        for name, arr in [("indices", np.array([1, 2], dtype=np.int64)), ("aux_col", np.array([9, 8]))]:
            import io

            buf = io.BytesIO()
            np.save(buf, arr, allow_pickle=False)
            zf.writestr(f"{name}.npy", buf.getvalue())
    (extra_dir / "subview.yaml").write_text(
        f'version: 1\nid: extra_sv\nsha256: "{"b" * 64}"\nsource_size: 5\n',
        encoding="utf-8",
    )
    loaded_extra = qSubView.load(extra_dir, verify=False)
    assert np.array_equal(loaded_extra.indices, np.array([1, 2], dtype=np.int64))
    assert not hasattr(loaded_extra, "aux_col")
    assert yaml_path.is_file()


def test_bare_id_mismatch_and_cwd_shadowing(lmdb_root: Path, tmp_path: Path, monkeypatch):
    src = _SourceLmdbDataset(root=lmdb_root)
    sv_dir = lmdb_root / "subviews" / "train"
    qSubView.save(sv_dir, src, [1, 3, 5], id="train", verify_fields=["sid"])

    # Create a shadowing ./train/subview.yaml in CWD with different indices
    cwd_dir = tmp_path / "cwd"
    cwd_train = cwd_dir / "train"
    qSubView.save(cwd_train, src, [0, 2], id="train", verify_fields=["sid"])
    monkeypatch.chdir(cwd_dir)

    ds = _SourceLmdbDataset.from_subview("train", root=lmdb_root)
    try:
        assert [ds[i]["sid"] for i in range(len(ds))] == [1001, 1003, 1005]
    finally:
        ds.close()

    # Passing "./train" explicitly uses CWD path
    ds_cwd = _SourceLmdbDataset.from_subview("./train", root=lmdb_root)
    try:
        assert [ds_cwd[i]["sid"] for i in range(len(ds_cwd))] == [1000, 1002]
    finally:
        ds_cwd.close()

    # Manifest id != rel_path raises ValueError
    mismatch_dir = lmdb_root / "subviews" / "other_name"
    qSubView.save(mismatch_dir, src, [0, 1], id="wrong_id")
    with pytest.raises(ValueError, match="id mismatch"):
        _SourceLmdbDataset.from_subview("other_name", root=lmdb_root)


def test_legacy_regression_readonly_root_and_leftover_rewrite_isolation(lmdb_root: Path):
    # Legacy subview=None
    legacy = _SourceLmdbDataset.from_subview(None, root=lmdb_root, balance_mode="runtime")
    try:
        assert len(legacy) == 20
        assert legacy.sample_costs.shape == (20,)
    finally:
        legacy.close()

    # Leftover full-dataset balance_rewrite.lmdb must NOT hijack subview reads (line 497 guard)
    full_rewrite = _ZeroBoilerplateLmdbDataset(root=lmdb_root, balance_mode="rewrite")
    try:
        assert (lmdb_root / "processed" / "balance_rewrite.lmdb").exists()
    finally:
        full_rewrite.close()

    src = _ZeroBoilerplateLmdbDataset(root=lmdb_root)
    sv = qSubView.save(lmdb_root / "subviews" / "s1", src, [2, 12], id="s1", verify_fields=["sid"])
    src.close()

    sub_view = _ZeroBoilerplateLmdbDataset.from_subview(sv, root=lmdb_root)
    try:
        assert sub_view._lmdb_paths != (sub_view.rewrite_path,)
        assert [sub_view[i]["sid"] for i in range(len(sub_view))] == [1002, 1102]
    finally:
        sub_view.close()

    # Read-only <root> (chmod 0o555) and blocked processed_dir (works even under uid 0)
    ro_root = lmdb_root / "ro_case"
    _write_lmdb(ro_root / "raw" / "shard0.lmdb", _make_samples(6))
    ro_src = _SourceLmdbDataset(root=ro_root, files=["raw/shard0.lmdb"])
    qSubView.save(ro_root / "subviews" / "ro_sv", ro_src, [4, 1], id="ro_sv", verify_fields=["sid"])
    ro_src.close()
    shutil.rmtree(ro_root / "processed", ignore_errors=True)
    (ro_root / "processed").write_text("read-only-sentinel", encoding="utf-8")

    ro_root.chmod(stat.S_IRUSR | stat.S_IXUSR | stat.S_IRGRP | stat.S_IXGRP | stat.S_IROTH | stat.S_IXOTH)
    try:
        ro_ds = _SourceLmdbDataset.from_subview("ro_sv", root=ro_root, files=["raw/shard0.lmdb"])
        try:
            assert [ro_ds[i]["sid"] for i in range(len(ro_ds))] == [1004, 1001]
        finally:
            ro_ds.close()

        # materialize=False, runtime falls back to in-memory logical_costs with warning
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            ro_bal = _SourceLmdbDataset.from_subview(
                "ro_sv",
                root=ro_root,
                files=["raw/shard0.lmdb"],
                balance_mode="runtime",
            )
        try:
            assert any("keeping logical_costs in memory" in str(w.message) for w in caught)
            assert np.allclose(ro_bal.sample_costs, [12.0, 23.0])
        finally:
            ro_bal.close()
    finally:
        ro_root.chmod(0o755)


def test_qdictdataset_load_data_cache_hit_offline_and_future_warning(tmp_path: Path):
    _LoadDataDictDataset.load_calls = 0
    full = _LoadDataDictDataset(root=tmp_path)
    assert _LoadDataDictDataset.load_calls == 1
    sv = qSubView.save(tmp_path / "subviews" / "dsub", full, [10, 3, 7], id="dsub", verify_fields=["sid"])

    # Cold materialization calls load_data() once
    mat1 = _LoadDataDictDataset.from_subview("dsub", root=tmp_path, materialize=True)
    assert _LoadDataDictDataset.load_calls == 2
    assert [x["sid"] for x in mat1] == [10, 3, 7]
    assert mat1._indices is None
    assert (tmp_path / "processed" / "subviews" / "dsub" / "data.pt").is_file()

    # Warm hit skips load_data()
    mat2 = _LoadDataDictDataset.from_subview("dsub", root=tmp_path, materialize=True)
    assert _LoadDataDictDataset.load_calls == 2
    assert [x["sid"] for x in mat2] == [10, 3, 7]

    # Offline reload after raw/processed items and subviews removed
    (tmp_path / "processed" / "items.pt").unlink()
    shutil.rmtree(tmp_path / "subviews")
    offline = _LoadDataDictDataset.from_subview("dsub", root=tmp_path, materialize=True)
    assert _LoadDataDictDataset.load_calls == 2
    assert [x["sid"] for x in offline] == [10, 3, 7]

    # Plain qDictDataset offline reload
    plain_offline = qDictDataset.from_subview("dsub", root=tmp_path, materialize=True)
    assert [x["sid"] for x in plain_offline] == [10, 3, 7]

    # One-time FutureWarning per class (# QQTOOLS-COMPAT-0034)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _LegacyDictDatasetNoLoadData(root=tmp_path)
        _LegacyDictDatasetNoLoadData(root=tmp_path)
    fw = [w for w in caught if issubclass(w.category, FutureWarning)]
    assert len(fw) == 1
    assert "load_data()" in str(fw[0].message)
    assert "1.6.0" in str(fw[0].message)

    # Guardrails for get() override & custom __init__ without load_data()
    with pytest.raises(NotImplementedError):
        _OverrideGetDictDataset.from_subview(sv, root=tmp_path, materialize=True)
    with pytest.raises(ValueError, match="load_data"):
        _CustomInitDictDataset.from_subview(sv, root=tmp_path, materialize=True)


def test_helper_spawning_lmdb_subclass_and_with_subview_iter_slice_shuffle(lmdb_root: Path):
    src = _SourceLmdbDataset(root=lmdb_root)
    sv = qSubView.save(lmdb_root / "subviews" / "sub_a", src, [14, 2, 11, 5], id="sub_a", verify_fields=["sid"])
    src.close()

    # Internal helper dataset constructed inside __init__ must not steal _subview_request
    helper_ds = _HelperSpawningLmdbDataset.from_subview("sub_a", root=lmdb_root)
    try:
        assert len(helper_ds) == 4
        assert len(helper_ds.helper) == 20
        assert [x["sid"] for x in helper_ds] == [1104, 1002, 1101, 1005]
    finally:
        helper_ds.helper.close()
        helper_ds.close()

    # Post-init subclass attribute set after super().__init__ is visible to finalizer
    post_attr_ds = _PostInitAttrLmdbDataset.from_subview("sub_a", root=lmdb_root, scale=2.0, balance_mode="runtime")
    try:
        expected_scaled = [post_attr_ds[i]["natoms"] * 2.0 for i in range(len(post_attr_ds))]
        assert np.allclose(post_attr_ds.sample_costs, expected_scaled)
    finally:
        post_attr_ds.close()

    # with_subview on full dataset, slicing, shuffle, and __iter__
    full = _SourceLmdbDataset(root=lmdb_root, scale=2.0)
    try:
        view = full.with_subview("sub_a")
        assert [x["sid"] for x in view] == [1104, 1002, 1101, 1005]
        sliced = view[1:3]
        assert [x["sid"] for x in sliced] == [1002, 1101]
        shuffled = view.shuffle()
        assert sorted(x["sid"] for x in shuffled) == [1002, 1005, 1101, 1104]

        # Invalid with_subview targets
        with pytest.raises(ValueError, match="already-indexed"):
            view.with_subview(sv)
    finally:
        full.close()

    mat = _ZeroBoilerplateLmdbDataset.from_subview("sub_a", root=lmdb_root, materialize=True)
    try:
        with pytest.raises(ValueError, match="already-materialized"):
            mat.with_subview(sv)
    finally:
        mat.close()

    # qLmdbDatasetBase supports materialize=False and rejects materialize=True
    base = _PlainLmdbBase.from_subview(sv, root=lmdb_root, files=["raw/shard0.lmdb", "raw/shard1.lmdb"])
    try:
        assert [x["sid"] for x in base] == [1104, 1002, 1101, 1005]
    finally:
        base.close()
    with pytest.raises(NotImplementedError):
        _PlainLmdbBase.from_subview(sv, root=lmdb_root, files=["raw/shard0.lmdb", "raw/shard1.lmdb"], materialize=True)

    # qLmdbDatasetSimple __iter__ preserves lazy _init_db()
    simple_lmdb_path = lmdb_root / "simple.lmdb"
    env = lmdb.open(str(simple_lmdb_path), subdir=False, map_size=1 << 20)
    with env.begin(write=True) as txn:
        for i in range(5):
            txn.put(str(i).encode("ascii"), pickle.dumps({"sid": i}))
    env.close()
    simple = _SimpleLmdb(simple_lmdb_path)
    try:
        sub_simple = simple.index_select([3, 1])
        assert not sub_simple._initialized
        assert [item["sid"] for item in sub_simple] == [3, 1]
    finally:
        simple.close()


def test_lmdb_balance_matrix_bidirectional_reuse_and_seed_independent_offline_reload(lmdb_root: Path):
    src = _SourceLmdbDataset(root=lmdb_root)
    sv = qSubView.save(
        lmdb_root / "subviews" / "bal_sv",
        src,
        [18, 3, 14, 1, 9, 12, 6, 17],
        id="bal_sv",
        verify_fields=["sid"],
    )
    src.close()

    # Invalid argument combinations
    with pytest.raises(ValueError, match="materialize=True"):
        _ZeroBoilerplateLmdbDataset.from_subview(sv, root=lmdb_root, materialize=False, balance_mode="rewrite")
    with pytest.raises(ValueError, match="rewrite_staging_dir"):
        _ZeroBoilerplateLmdbDataset.from_subview(
            sv,
            root=lmdb_root,
            materialize=True,
            balance_mode="rewrite",
            rewrite_staging_dir=lmdb_root / "stage",
        )
    with pytest.raises(ValueError, match="non-None `subview`"):
        _ZeroBoilerplateLmdbDataset.from_subview(None, root=lmdb_root, materialize=True)
    with pytest.raises(ValueError, match="non-None `subview`"):
        _ZeroBoilerplateLmdbDataset.from_subview(None, root=lmdb_root, subview_processed_dir=lmdb_root / "x")
    with pytest.raises(ValueError, match="Unsupported strategy"):
        _ZeroBoilerplateLmdbDataset.from_subview(sv, root=lmdb_root, balance_strategy="bad_strategy")

    # 1. materialize=False, runtime caches logical_costs (only 8 calls, not 20!)
    _CountingCostLmdbDataset.cost_calls = []
    rt_view = _CountingCostLmdbDataset.from_subview("bal_sv", root=lmdb_root, balance_mode="runtime", balance_seed=0)
    try:
        assert len(_CountingCostLmdbDataset.cost_calls) == 8
        expected_logical = np.array([rt_view[i]["natoms"] for i in range(8)], dtype=np.float64)
        assert np.allclose(rt_view.sample_costs, expected_logical)
        # Slicing/shuffling projects subview-local costs accurately
        sliced = rt_view[2:6]
        assert np.allclose(sliced.sample_costs, expected_logical[2:6])
        assert set(sliced.sample_order.tolist()) == {0, 1, 2, 3}
    finally:
        rt_view.close()

    # 2. Seamless upgrade to materialize=True, rewrite reuses cached logical_costs without rescanning!
    _CountingCostLmdbDataset.cost_calls = []
    rw_ds = _CountingCostLmdbDataset.from_subview(
        "bal_sv",
        root=lmdb_root,
        materialize=True,
        balance_mode="rewrite",
        balance_seed=0,
    )
    try:
        assert _CountingCostLmdbDataset.cost_calls == []
        physical_costs = np.array([rw_ds[i]["natoms"] for i in range(len(rw_ds))], dtype=np.float64)
        assert np.allclose(rw_ds.sample_costs, physical_costs)
        assert np.array_equal(rw_ds.sample_order, np.arange(8, dtype=np.int64))
        assert np.array_equal(rw_ds[2:5].sample_order, np.arange(3, dtype=np.int64))
        # Dataloader works with num_workers=2
        loader = rw_ds.to_dataloader(batch_size=4, shuffle=True, num_workers=2, multiprocessing_context="spawn")
        observed = sorted(int(sid) for batch in loader for sid in batch["sid"])
        assert observed == sorted(rw_ds[i]["sid"] for i in range(8))
    finally:
        rw_ds.close()

    # 3. Incompatible kind mismatch fails fast without overwriting
    with pytest.raises(ValueError, match="Incompatible materialized subview"):
        _CountingCostLmdbDataset.from_subview("bal_sv", root=lmdb_root, materialize=True, balance_mode="none")

    # 4. Seed-independent reload + offline reload after raw/ and subviews/ deleted
    shutil.rmtree(lmdb_root / "raw")
    shutil.rmtree(lmdb_root / "subviews")
    reloaded = _CountingCostLmdbDataset.from_subview(
        "bal_sv",
        root=lmdb_root,
        materialize=True,
        balance_mode="rewrite",
        balance_seed=7,
    )
    try:
        assert len(reloaded) == 8
        assert np.allclose(reloaded.sample_costs, physical_costs)
    finally:
        reloaded.close()


def test_immutable_mismatch_leaf_collision_and_mismatched_runtime_fallback(lmdb_root: Path):
    src = _SourceLmdbDataset(root=lmdb_root)
    sv1 = qSubView.save(lmdb_root / "subviews" / "foo", src, [0, 1, 2], id="foo")
    sv_child = qSubView.save(lmdb_root / "subviews" / "foo" / "train", src, [3, 4], id="foo/train")
    src.close()

    ds_foo = _ZeroBoilerplateLmdbDataset.from_subview("foo", root=lmdb_root, materialize=True)
    ds_foo.close()

    # Ancestor collision: foo is materialized, foo/train must fail
    with pytest.raises(ValueError, match="collision"):
        _ZeroBoilerplateLmdbDataset.from_subview("foo/train", root=lmdb_root, materialize=True)

    # Descendant collision: bar/train materialized, bar must fail
    sv_bar_child = qSubView.save(lmdb_root / "subviews" / "bar" / "train", src, [5, 6], id="bar/train")
    sv_bar = qSubView.save(lmdb_root / "subviews" / "bar_tmp", src, [7, 8], id="bar")
    ds_bar_child = _ZeroBoilerplateLmdbDataset.from_subview(sv_bar_child, root=lmdb_root, materialize=True)
    ds_bar_child.close()
    with pytest.raises(ValueError, match="collision"):
        _ZeroBoilerplateLmdbDataset.from_subview(sv_bar, root=lmdb_root, materialize=True)

    # Overwriting sv1 with new indices changes npz_sha256 -> materialize=True raises ValueError
    sv1_v2 = qSubView.save(lmdb_root / "subviews" / "foo", src, [0, 1, 3], id="foo", overwrite=True)
    with pytest.raises(ValueError, match="npz_sha256"):
        _ZeroBoilerplateLmdbDataset.from_subview(sv1_v2, root=lmdb_root, materialize=True)

    # materialize=False, balance_mode="runtime" warns and keeps in-memory costs without modifying target
    old_meta = (lmdb_root / "processed" / "subviews" / "foo" / "meta.json").read_text(encoding="utf-8")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        rt_v2 = _ZeroBoilerplateLmdbDataset.from_subview(sv1_v2, root=lmdb_root, balance_mode="runtime")
    try:
        assert any("different npz_sha256" in str(w.message) for w in caught)
        assert len(rt_v2) == 3
        assert (lmdb_root / "processed" / "subviews" / "foo" / "meta.json").read_text(encoding="utf-8") == old_meta
        assert not (lmdb_root / "processed" / "subviews" / "foo" / "balance_meta.npz").exists()
    finally:
        rt_v2.close()

    # root=None with materialize=False, runtime falls back to in-memory
    class _RootlessLmdbDataset(qLmdbDataset):
        def __init__(self, paths: list[Path], **kwargs):
            self._paths = paths
            super().__init__(root=None, **kwargs)

        def lmdb_paths(self) -> list[Path]:
            return self._paths

        def get_sample_cost(self, idx: int) -> float:
            return float(self.get(idx)["natoms"])

    sv1_path = lmdb_root / "subviews" / "foo"
    with warnings.catch_warnings(record=True) as caught_none:
        warnings.simplefilter("always")
        rt_root_none = _RootlessLmdbDataset.from_subview(
            sv1_path,
            paths=[lmdb_root / "raw" / "shard0.lmdb", lmdb_root / "raw" / "shard1.lmdb"],
            balance_mode="runtime",
        )
    try:
        assert any("keeping logical_costs in memory" in str(w.message) for w in caught_none)
        assert len(rt_root_none) == 3
    finally:
        rt_root_none.close()
    assert sv1.id == "foo" and sv_child.id == "foo/train"


def test_empty_lmdb_subview_materialization_and_mapfull_replay(tmp_path: Path, monkeypatch):
    # 1,250 samples (> 1000 chunk size) to test MapFullError chunk replay
    samples = [{"sid": i, "natoms": float(i % 25 + 1), "blob": b"x" * 256} for i in range(1250)]
    _write_lmdb(tmp_path / "raw" / "shard0.lmdb", samples)
    _write_lmdb(tmp_path / "raw" / "shard1.lmdb", [])
    src = _ZeroBoilerplateLmdbDataset(root=tmp_path)
    qSubView.save(tmp_path / "subviews" / "big", src, list(range(1250)), id="big", verify_fields=["sid"])
    qSubView.save(tmp_path / "subviews" / "empty", src, [], id="empty")
    src.close()

    # Empty subview across none, runtime, rewrite
    for mode in ("none", "runtime", "rewrite"):
        out_dir = tmp_path / f"empty_{mode}"
        ds = _ZeroBoilerplateLmdbDataset.from_subview(
            "empty",
            root=tmp_path,
            materialize=True,
            balance_mode=mode,
            subview_processed_dir=out_dir,
        )
        try:
            assert len(ds) == 0
            assert list(ds) == []
        finally:
            ds.close()

    # Force tiny initial map_size so MapFullError triggers inside 1,000-sample chunks
    monkeypatch.setattr(_ZeroBoilerplateLmdbDataset, "_estimate_subview_lmdb_map_size", lambda self, idx: 32768)
    big_ds = _ZeroBoilerplateLmdbDataset.from_subview("big", root=tmp_path, materialize=True, balance_mode="none")
    try:
        assert len(big_ds) == 1250
        assert big_ds[0]["sid"] == 0
        assert big_ds[1249]["sid"] == 1249
    finally:
        big_ds.close()


def test_readonly_environment_lease_inode_refresh(tmp_path: Path):
    from qqtools.torch.qdataset.qlmdbdataset import _ReadonlyEnvironmentLease

    lmdb_path = tmp_path / "data.lmdb"
    _write_lmdb(lmdb_path, [{"sid": 1}])
    alias_path = tmp_path / "alias.lmdb"
    os.link(lmdb_path, alias_path)

    class _SingleFile(qLmdbDataset):
        def __init__(self, root: Path, name: str):
            self._name = name
            super().__init__(root=root)

        @property
        def lmdb_files(self):
            return [self._name]

    ds1 = _SingleFile(tmp_path, "alias.lmdb")
    assert ds1[0]["sid"] == 1
    st1 = lmdb_path.stat()

    # Atomically replace data.lmdb with a new file (new inode) while alias.lmdb holds old inode
    tmp_lmdb = tmp_path / "data.lmdb.new"
    _write_lmdb(tmp_lmdb, [{"sid": 99}])
    tmp_lmdb.replace(lmdb_path)
    st2 = lmdb_path.stat()
    assert (st1.st_dev, st1.st_ino) != (st2.st_dev, st2.st_ino)

    ds2 = _SingleFile(tmp_path, "data.lmdb")
    try:
        # Both readers coexist on distinct (st_dev, st_ino) cache keys
        assert ds1[0]["sid"] == 1
        assert ds2[0]["sid"] == 99
    finally:
        ds1.close()
        ds2.close()

    # Unlinking a subdir=True LMDB while a lease is open still closes cleanly via cached _cache_key
    dir_lmdb = tmp_path / "dir_db"
    dir_lmdb.mkdir()
    env = lmdb.open(str(dir_lmdb), subdir=True, map_size=1 << 20)
    with env.begin(write=True) as txn:
        txn.put(b"0", pickle.dumps({"sid": 7}))
        txn.put(b"length", pickle.dumps(1))
    env.close()

    dir_st = (dir_lmdb / "data.mdb").stat()
    lease = _ReadonlyEnvironmentLease(dir_lmdb)
    assert lease._cache_key == (dir_st.st_dev, dir_st.st_ino)
    shutil.rmtree(dir_lmdb)
    lease.close()


@pytest.mark.slow
def test_multiprocess_filelock_materialization_concurrency(lmdb_root: Path):
    src = _SourceLmdbDataset(root=lmdb_root)
    qSubView.save(lmdb_root / "subviews" / "mp_sv", src, [19, 4, 15, 2, 10, 7], id="mp_sv", verify_fields=["sid"])
    src.close()

    ctx = multiprocessing.get_context("spawn")
    queue = ctx.Queue()
    procs = [ctx.Process(target=_mp_materialize_worker, args=(str(lmdb_root), "mp_sv", queue)) for _ in range(4)]
    for p in procs:
        p.start()
    try:
        results = [queue.get(timeout=45) for _ in procs]
        for p in procs:
            p.join(timeout=45)
            assert p.exitcode == 0
    finally:
        for p in procs:
            if p.is_alive():
                p.terminate()
                p.join(timeout=10)
        queue.close()
        queue.join_thread()

    lengths = [r[0] for r in results]
    sids = [sorted(r[1]) for r in results]
    assert lengths == [6, 6, 6, 6]
    assert all(s == [1002, 1004, 1007, 1100, 1105, 1109] for s in sids)
    meta = json.loads((lmdb_root / "processed" / "subviews" / "mp_sv" / "meta.json").read_text(encoding="utf-8"))
    assert meta["kind"] == "rewrite"
    assert meta["num_samples"] == 6


def test_concurrent_none_then_runtime_build_and_offline_rewrite_sha_check(lmdb_root: Path, monkeypatch):
    src = _SourceLmdbDataset(root=lmdb_root)
    qSubView.save(lmdb_root / "subviews" / "race_sv", src, [0, 3, 7, 12], id="race_sv")
    src.close()

    # Simulate Process A finishing materialize=True, balance_mode="none" right before Process B
    # enters _materialize_under_lock for materialize=True, balance_mode="runtime".
    from qqtools.torch.qdataset import qsubview as qsubview_mod

    original_materialize = qsubview_mod._materialize_under_lock
    triggered = {"done": False}

    def racing_materialize(*args, **kwargs):
        if not triggered["done"]:
            triggered["done"] = True
            peer = _ZeroBoilerplateLmdbDataset.from_subview(
                "race_sv", root=lmdb_root, materialize=True, balance_mode="none"
            )
            peer.close()
        return original_materialize(*args, **kwargs)

    monkeypatch.setattr(qsubview_mod, "_materialize_under_lock", racing_materialize)
    monkeypatch.setattr(
        "qqtools.torch.qdataset.qlmdbdataset._materialize_under_lock",
        racing_materialize,
    )
    ds_rt = _ZeroBoilerplateLmdbDataset.from_subview(
        "race_sv", root=lmdb_root, materialize=True, balance_mode="runtime"
    )
    try:
        assert len(ds_rt) == 4
        assert ds_rt.sample_costs.shape == (4,)
        assert (lmdb_root / "processed" / "subviews" / "race_sv" / "balance_meta.npz").exists()
    finally:
        ds_rt.close()

    # Offline rewrite reload must reject balance_meta.npz whose npz_sha256 disagrees with meta.json
    rw_dir = lmdb_root / "rw_out"
    ds_rw = _ZeroBoilerplateLmdbDataset.from_subview(
        "race_sv",
        root=lmdb_root,
        materialize=True,
        balance_mode="rewrite",
        subview_processed_dir=rw_dir,
    )
    ds_rw.close()
    np.savez_compressed(
        rw_dir / "balance_meta.npz",
        sample_costs=np.ones(4, dtype=np.float64),
        logical_costs=np.ones(4, dtype=np.float64),
        npz_sha256=np.asarray("0" * 64),
    )
    shutil.rmtree(lmdb_root / "raw")
    shutil.rmtree(lmdb_root / "subviews")
    with pytest.raises(ValueError, match="sample_costs"):
        _ZeroBoilerplateLmdbDataset.from_subview(
            "race_sv",
            root=lmdb_root,
            materialize=True,
            balance_mode="rewrite",
            subview_processed_dir=rw_dir,
        )


def test_qdictdataset_materialization_from_readonly_root_to_custom_dir(tmp_path: Path):
    ro_root = tmp_path / "ro_root"
    (ro_root / "raw").mkdir(parents=True)
    torch.save([{"id": i, "val": float(i)} for i in range(6)], ro_root / "raw" / "data.pt")

    class _RawLoadDictDataset(qDictDataset):
        def load_data(self):
            return torch.load(self.raw_dir / "data.pt", weights_only=False)

    base = _RawLoadDictDataset(root=ro_root)
    qSubView.save(ro_root / "subviews" / "ro_sv", base, [1, 4], id="ro_sv", verify_fields=["id"])
    shutil.rmtree(ro_root / "processed", ignore_errors=True)

    out_dir = tmp_path / "writable_cache"
    ro_root.chmod(0o555)
    try:
        ds = _RawLoadDictDataset.from_subview(
            "ro_sv",
            root=ro_root,
            materialize=True,
            subview_processed_dir=out_dir,
        )
        assert [ds[i]["id"] for i in range(len(ds))] == [1, 4]
        assert (out_dir / "data.pt").exists()
    finally:
        ro_root.chmod(0o755)
