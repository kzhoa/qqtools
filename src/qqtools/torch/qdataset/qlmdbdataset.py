from __future__ import annotations

import bisect
import copy
import hashlib
import json
import multiprocessing
import os
import pickle
import shutil
import threading
import uuid
import warnings
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from multiprocessing.context import BaseContext
from pathlib import Path
from typing import Any, Literal, Self

import numpy as np
import torch

from ...data.qbalance import compute_global_even_sort_order, validate_balance_strategy
from ...qimport import LazyImport
from ...utils.qfilelock import _FileLockWriteGuard
from ..ddp.qbalancedsampler import BalancedBatchSampler
from .qbalanceddataset import _BalancedDatasetProvider
from .qdictdataset import qDictDataloader, qDictDataset
from .qsubview import (
    _atomic_write_text,
    _build_meta_payload,
    _ensure_no_subview_dir_collision,
    _materialize_under_lock,
    _read_meta_json,
    _resolve_subview_source_and_target,
    _validate_offline_meta,
    _validate_online_meta,
    qSubView,
)

lmdb = LazyImport("lmdb")
tqdm = LazyImport("tqdm", "tqdm")

__all__ = ["qLmdbDataset", "qLmdbDatasetBase"]


_environment_lock = threading.RLock()
_environment_pid = os.getpid()
_environments: dict[tuple[int, int], tuple[Any, int]] = {}
_environment_update_active = False
_pending_environment_closes: list[Any] = []


def _reset_environment_registry_after_fork() -> None:
    global _environment_lock, _environment_pid, _environments
    global _environment_update_active, _pending_environment_closes
    _environment_lock = threading.RLock()
    # Do not close inherited native handles in the child: forked transactions may
    # still reference them. The child registry is discarded and readers reopen lazily.
    _environments = {}
    _environment_pid = os.getpid()
    _environment_update_active = False
    _pending_environment_closes = []


@contextmanager
def _environment_registry_update() -> Iterator[None]:
    """Defer GC-triggered closes until reference-count updates are complete."""
    global _environment_update_active
    with _environment_lock:
        _environment_update_active = True
        try:
            yield
        finally:
            try:
                while _pending_environment_closes:
                    _pending_environment_closes.pop()._close_locked()
            finally:
                _environment_update_active = False


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_environment_registry_after_fork)


class _ReadonlyEnvironmentLease:
    """Own one reference to a process-local LMDB reader with compatible read options."""

    def __init__(self, path: Path, *, readahead: bool = False) -> None:
        global _environment_pid, _environments
        self._path = path.resolve()
        is_dir = self._path.is_dir()
        stat_target = (self._path / "data.mdb") if is_dir else self._path
        st = stat_target.stat()
        self._cache_key = (st.st_dev, st.st_ino)
        self._pid = os.getpid()
        self._is_closed = False
        with _environment_registry_update():
            if _environment_pid != self._pid:
                _environments = {}
                _environment_pid = self._pid
            entry = _environments.get(self._cache_key)
            if entry is None:
                environment = lmdb.open(
                    str(self._path),
                    subdir=is_dir,
                    readonly=True,
                    lock=False,
                    readahead=readahead,
                    meminit=False,
                    max_readers=128,
                )
                entry = (environment, 0)
            self._environment, references = entry
            _environments[self._cache_key] = (self._environment, references + 1)

    def begin(self, *, write: bool = False):
        return self._environment.begin(write=write)

    def close(self) -> None:
        with _environment_lock:
            if self._is_closed or self._pid != os.getpid():
                return
            if _environment_update_active:
                # RLock alone would permit a finalizer to invalidate an entry
                # between another lease's lookup and reference-count increment.
                _pending_environment_closes.append(self)
                return
            with _environment_registry_update():
                self._close_locked()

    def _close_locked(self) -> None:
        if self._is_closed:
            return
        self._is_closed = True
        environment, references = _environments[self._cache_key]
        if references == 1:
            del _environments[self._cache_key]
            environment.close()
        else:
            _environments[self._cache_key] = (environment, references - 1)


class qLmdbDatasetBase(qDictDataset):
    """Generic read-only dataset for one or more LMDB shards.

    The default storage contract matches the production datasets extracted into this class:
    samples use contiguous ASCII integer keys (``b"0"``, ``b"1"``, ...), and an optional
    pickled integer at ``b"length"`` records the shard length. Subclasses normally only declare
    :attr:`lmdb_files`; custom payload formats can override :meth:`parse_value`.

    Readers in one process share environments but own separate transactions. Close all readers
    before opening their files directly with ``lmdb.open`` or modifying them. Worker processes
    reopen storage independently. The first reader chooses the shared readahead hint.
    """

    def __init__(
        self,
        root: str | Path | None = None,
        *,
        sort_lmdb_files: bool = True,
    ) -> None:
        self.root = Path(root).expanduser() if root is not None else None
        self.sort_lmdb_files = bool(sort_lmdb_files)
        if getattr(self, "_skip_source_resolution", False):
            self._source_lmdb_paths = ()
        else:
            self._source_lmdb_paths = tuple(self._resolve_lmdb_paths())
        self._lmdb_paths = self._source_lmdb_paths
        self._shard_lengths: tuple[int, ...] | None = None
        self._cumulative_sizes: tuple[int, ...] | None = None
        self._environments: list[Any] | None = None
        self._transactions: list[Any] | None = None
        self._storage_pid: int | None = None
        self._prefetched_raw_blob: tuple[int, int, bytes] | None = None
        super().__init__(root=self.root)

    @property
    def lmdb_files(self) -> list[str | Path]:
        """Return dataset-local LMDB paths relative to ``root``."""
        raise NotImplementedError("`lmdb_files` is not defined. Override `lmdb_files` or `lmdb_paths()`.")

    def lmdb_paths(self) -> list[Path]:
        """Resolve and optionally sort :attr:`lmdb_files` under ``root``."""
        if self.root is None:
            raise ValueError("`root` is required when using the default `lmdb_paths()`.")
        files = list(self.lmdb_files)
        if self.sort_lmdb_files:
            files = sorted(files, key=lambda item: str(item))
        return [self.root / Path(name) for name in files]

    @staticmethod
    def parse_value(blob: bytes) -> Any:
        """Decode a stored value with pickle.

        Args:
            blob: Raw LMDB value bytes.

        Returns:
            The decoded Python value.

        Raises:
            RuntimeError: If the payload is not pickle encoded.
        """
        try:
            return pickle.loads(blob)
        except Exception as exc:
            raise RuntimeError(
                "Failed to decode LMDB payload with the default pickle loader. "
                "Override `parse_value()` if this dataset uses another serialization format."
            ) from exc

    def get(self, idx: int) -> Any:
        """Read and decode one dataset sample."""
        return self.parse_value(self.get_raw_blob(idx))

    def get_raw_blob(self, idx: int) -> bytes:
        """Return one serialized LMDB value without parsing or field conversion.

        Args:
            idx: Global sample index in the active LMDB shard set. Negative indices follow
                normal Python sequence semantics.

        Returns:
            The stored LMDB value as bytes.

        Raises:
            IndexError: If the index is out of range or the resolved sample key is missing.
        """
        shard_idx, local_idx = self._resolve_true_idx(idx)
        prefetched = self._prefetched_raw_blob
        if prefetched is not None and prefetched[:2] == (shard_idx, local_idx):
            return prefetched[2]

        self._ensure_storage_open()
        key = str(local_idx).encode("ascii")
        blob = self._transactions[shard_idx].get(key)
        if blob is None:
            path = self._lmdb_paths[shard_idx]
            raise IndexError(f"Missing LMDB sample key {key!r} at local index {local_idx} in {path}")
        return blob

    def len(self) -> int:
        """Return the total number of samples across all shards."""
        self._ensure_layout_loaded()
        return self._cumulative_sizes[-1] if self._cumulative_sizes else 0

    def close(self) -> None:
        """Release this reader; close shared storage only after its last reader is closed."""
        transactions = self._transactions or []
        environments = self._environments or []
        is_local = self._storage_pid == os.getpid()
        self._transactions = None
        self._environments = None
        self._storage_pid = None

        if not is_local:
            return
        for transaction in transactions:
            try:
                transaction.abort()
            except Exception:
                pass
        for environment in environments:
            try:
                environment.close()
            except Exception:
                pass

    def __copy__(self) -> Self:
        dataset = type(self).__new__(type(self))
        dataset.__dict__ = self.__dict__.copy()
        dataset._environments = None
        dataset._transactions = None
        dataset._storage_pid = None
        dataset._prefetched_raw_blob = None
        if hasattr(self, "_balance"):
            dataset._balance = copy.copy(self._balance)
            dataset._balance.host = dataset
            hook = dataset._balance._get_sample_cost
            if getattr(hook, "__self__", None) is self:
                dataset._balance._get_sample_cost = getattr(dataset, hook.__name__)
            iterator = dataset._balance._iter_sample_costs
            if getattr(iterator, "__self__", None) is self:
                dataset._balance._iter_sample_costs = getattr(dataset, iterator.__name__)
        if hasattr(self, "_effective_costs_cache"):
            dataset._effective_costs_cache = None
            dataset._effective_order_cache = None
        return dataset

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_environments"] = None
        state["_transactions"] = None
        state["_storage_pid"] = None
        state["_prefetched_raw_blob"] = None
        return state

    def __del__(self) -> None:
        if hasattr(self, "_environments"):
            self.close()

    def _resolve_lmdb_paths(self) -> list[Path]:
        paths = [Path(path).expanduser().absolute() for path in self.lmdb_paths()]
        if not paths:
            raise ValueError("At least one LMDB path is required.")
        missing_paths = [path for path in paths if not path.exists()]
        if missing_paths:
            formatted = ", ".join(str(path) for path in missing_paths)
            raise FileNotFoundError(f"Missing LMDB input(s): {formatted}")
        return paths

    def _ensure_layout_loaded(self) -> None:
        if self._shard_lengths is not None:
            return

        lengths = tuple(self._read_lmdb_length(path) for path in self._lmdb_paths)
        cumulative_sizes = []
        running_total = 0
        for length in lengths:
            running_total += length
            cumulative_sizes.append(running_total)
        self._shard_lengths = lengths
        self._cumulative_sizes = tuple(cumulative_sizes)

    def _read_lmdb_length(self, path: Path) -> int:
        environment = self._open_readonly_environment(path)
        try:
            with environment.begin(write=False) as transaction:
                raw_length = transaction.get(b"length")
                if raw_length is not None:
                    try:
                        decoded_length = pickle.loads(raw_length)
                    except Exception as exc:
                        raise RuntimeError(f"Failed to decode LMDB length metadata in {path}") from exc
                    if isinstance(decoded_length, (bool, np.bool_)) or not isinstance(
                        decoded_length,
                        (int, np.integer),
                    ):
                        raise RuntimeError(f"LMDB length metadata must be an integer in {path}, got {decoded_length!r}")
                    length = int(decoded_length)
                else:
                    length = sum(1 for key in transaction.cursor().iternext(keys=True, values=False) if key.isdigit())
        finally:
            environment.close()

        if length < 0:
            raise RuntimeError(f"LMDB length must be non-negative, got {length} in {path}")
        return length

    def _ensure_storage_open(self) -> None:
        current_pid = os.getpid()
        if self._storage_pid == current_pid and self._transactions is not None:
            return
        if self._transactions is not None or self._environments is not None:
            self.close()

        environments = []
        transactions = []
        try:
            for path in self._lmdb_paths:
                environment = self._open_readonly_environment(path)
                environments.append(environment)
                transactions.append(environment.begin(write=False))
        except Exception:
            for transaction in transactions:
                transaction.abort()
            for environment in environments:
                environment.close()
            raise

        self._environments = environments
        self._transactions = transactions
        self._storage_pid = current_pid

    @staticmethod
    def _open_readonly_environment(path: Path):
        return _ReadonlyEnvironmentLease(path)

    def _resolve_true_idx(self, idx: int) -> tuple[int, int]:
        self._ensure_layout_loaded()
        total = self._cumulative_sizes[-1] if self._cumulative_sizes else 0
        idx = int(idx)
        if idx < 0:
            idx += total
        if idx < 0 or idx >= total:
            raise IndexError(f"Sample index out of range: {idx} for dataset of length {total}")

        shard_idx = bisect.bisect_right(self._cumulative_sizes, idx)
        shard_start = 0 if shard_idx == 0 else self._cumulative_sizes[shard_idx - 1]
        return shard_idx, idx - shard_start

    @contextmanager
    def _use_prefetched_raw_blob(self, idx: int, blob: bytes) -> Iterator[None]:
        """Expose one already-read blob through the standard indexed read path."""
        shard_idx, local_idx = self._resolve_true_idx(idx)
        previous = self._prefetched_raw_blob
        self._prefetched_raw_blob = (shard_idx, local_idx, blob)
        try:
            yield
        finally:
            self._prefetched_raw_blob = previous

    def _set_lmdb_paths(self, paths: tuple[Path, ...]) -> None:
        self.close()
        self._lmdb_paths = paths
        self._shard_lengths = None
        self._cumulative_sizes = None


class qLmdbDataset(qLmdbDatasetBase):
    """Read, balance, and optionally materialize one or more LMDB shards.

    Subclasses define :attr:`lmdb_files` and, when balance or rewrite is enabled, implement the
    single cost hook ``get_sample_cost(idx)``. Implement the hook through ``self.get(idx)`` or
    ``self.get_raw_blob(idx)`` so sequential staged rewrites can reuse the blob already obtained
    by the source cursor without changing the public hook.

    Example::

        class AtomDataset(qLmdbDataset):
            @property
            def lmdb_files(self):
                return ["raw/shard-0.lmdb", "raw/shard-1.lmdb"]

            def get_sample_cost(self, idx: int) -> float:
                return float(self.get(idx)["natoms"])

        dataset = AtomDataset(
            root="/data/atoms",
            balance_mode="rewrite",
            rewrite_staging_dir="/local-scratch/atoms",
        )

    The default ``parse_value()`` decodes pickle payloads; override it for another serialization
    format. ``balance_mode="rewrite"`` uses direct rewrite by default. Providing a staging
    directory selects sequential staged rewrite, which requires source shards with canonical
    contiguous ASCII decimal sample keys.
    """

    rewrite_file_name = "balance_rewrite.lmdb"

    def __init__(
        self,
        root: str | Path | None = None,
        *,
        is_graph: bool = False,
        balance_mode: Literal["none", "runtime", "rewrite"] = "none",
        balance_seed: int = 0,
        balance_strategy: str = "v3",
        sort_lmdb_files: bool = True,
        rewrite_staging_dir: str | Path | None = None,
    ) -> None:
        self.root = Path(root).expanduser() if root is not None else None
        self.is_graph = bool(is_graph)
        self.balance_mode = str(balance_mode)
        if self.balance_mode not in {"none", "runtime", "rewrite"}:
            raise ValueError(f"balance_mode must be 'none', 'runtime', or 'rewrite', got {balance_mode!r}")
        self._has_balance = self.balance_mode != "none"
        self._has_rewrite = self.balance_mode == "rewrite"
        self.balance_seed = int(balance_seed)
        self.balance_strategy = validate_balance_strategy(str(balance_strategy))
        if not self._has_rewrite and rewrite_staging_dir is not None:
            raise ValueError("rewrite_staging_dir requires balance_mode='rewrite'")
        if rewrite_staging_dir is not None:
            rewrite_staging_dir = Path(rewrite_staging_dir).expanduser().absolute()
        self.rewrite_staging_dir = rewrite_staging_dir
        self._uses_staged_rewrite = self._has_rewrite and rewrite_staging_dir is not None
        self._effective_costs_cache: np.ndarray | None = None
        self._effective_order_cache: np.ndarray | None = None
        self._subview_materialized = False
        self._balance_is_subview_local = False
        self._subview_source_indices: np.ndarray | None = None

        req = getattr(self, "_subview_request", None)
        if req is not None:
            self._init_with_subview_request(req=req, sort_lmdb_files=sort_lmdb_files)
            return

        iter_sample_costs = self._iter_sample_costs_sequential if self._uses_staged_rewrite else None
        self._balance = _BalancedDatasetProvider(
            host=self,
            enabled=self._has_balance,
            is_graph=self.is_graph,
            balance_seed=self.balance_seed,
            balance_strategy=self.balance_strategy,
            iter_sample_costs=iter_sample_costs,
        )
        super().__init__(root=self.root, sort_lmdb_files=sort_lmdb_files)
        if self._has_rewrite and self.rewrite_path.exists():
            self._activate_rewrite()

    def _init_with_subview_request(self, *, req: Any, sort_lmdb_files: bool) -> None:
        if not req.materialize and self._has_rewrite:
            raise ValueError("balance_mode='rewrite' requires materialize=True when loading a subview.")
        if self.rewrite_staging_dir is not None:
            raise ValueError(
                "rewrite_staging_dir is not supported with qSubView (subview rewrite is already single-pass)."
            )
        if req.materialize and self.root is None and req.subview_processed_dir is None:
            raise ValueError("`materialize=True` requires `root` or `subview_processed_dir`.")

        self._suppress_base_process = True
        req.handled = True
        processed_dir = Path(self.processed_dir) if self.processed_dir is not None else None
        sv, target, used_bare_id = _resolve_subview_source_and_target(
            req.subview,
            root=self.root,
            processed_dir=processed_dir,
            materialize=req.materialize,
            subview_processed_dir=req.subview_processed_dir,
            verify=req.verify,
        )

        # Disabled placeholder until post-init finalization or cache-hit activation.
        self._balance = _BalancedDatasetProvider(
            host=self,
            enabled=False,
            is_graph=self.is_graph,
            balance_seed=self.balance_seed,
            balance_strategy=self.balance_strategy,
        )

        if not req.materialize:
            assert sv is not None
            super().__init__(root=self.root, sort_lmdb_files=sort_lmdb_files)
            self._indices = sv.indices
            self._subview_source_indices = sv.indices
            self._balance_is_subview_local = True
            req.finalize = lambda: self._finalize_subview_view(sv=sv, target=target, verify=req.verify)
            return

        assert target is not None
        expected_kind = "rewrite" if self._has_rewrite else "view"

        if sv is None:
            meta = _validate_offline_meta(
                target / "meta.json",
                expected_kind=expected_kind,
                expected_storage="lmdb",
                expected_subview_id=str(req.subview) if used_bare_id else None,
            )
            data_lmdb = target / "data.lmdb"
            if not data_lmdb.exists():
                raise ValueError(f"Missing materialized LMDB payload: {data_lmdb}")
            sample_costs: np.ndarray | None = None
            if self._has_rewrite:
                sample_costs = self._load_cached_balance_costs(
                    target / "balance_meta.npz",
                    key="sample_costs",
                    expected_sha256=str(meta["npz_sha256"]),
                    expected_len=None,
                )
                if sample_costs is None:
                    raise ValueError(f"Missing or corrupt sample_costs in {target / 'balance_meta.npz'}")

            self._skip_source_resolution = True
            super().__init__(root=self.root, sort_lmdb_files=sort_lmdb_files)
            self._set_lmdb_paths((data_lmdb,))
            self._indices = None
            self._subview_materialized = True
            if self._has_rewrite:
                assert sample_costs is not None
                actual_len = self.len()
                if sample_costs.shape[0] != actual_len:
                    raise ValueError(
                        f"Materialized sample_costs length mismatch: {sample_costs.shape[0]} != {actual_len}"
                    )
                self._balance = _BalancedDatasetProvider(
                    host=self,
                    enabled=True,
                    is_graph=self.is_graph,
                    balance_seed=self.balance_seed,
                    balance_strategy=self.balance_strategy,
                    precomputed_costs=sample_costs,
                )
            elif self.balance_mode == "runtime":
                npz_sha = str(meta["npz_sha256"])
                req.finalize = lambda: self._finalize_materialized_runtime_balance(
                    target=target,
                    npz_sha256=npz_sha,
                )
            return

        if self._is_materialized_ready(
            target, sv=sv, expected_kind=expected_kind, require_sample_costs=self._has_rewrite
        ):
            self._skip_source_resolution = True
            super().__init__(root=self.root, sort_lmdb_files=sort_lmdb_files)
            self._set_lmdb_paths((target / "data.lmdb",))
            self._indices = None
            self._subview_materialized = True
            if self._has_rewrite:
                sample_costs = self._load_cached_balance_costs(
                    target / "balance_meta.npz",
                    key="sample_costs",
                    expected_sha256=sv.sha256,
                    expected_len=len(sv),
                )
                assert sample_costs is not None
                self._balance = _BalancedDatasetProvider(
                    host=self,
                    enabled=True,
                    is_graph=self.is_graph,
                    balance_seed=self.balance_seed,
                    balance_strategy=self.balance_strategy,
                    precomputed_costs=sample_costs,
                )
            elif self.balance_mode == "runtime":
                req.finalize = lambda: self._finalize_materialized_runtime_balance(
                    target=target,
                    npz_sha256=sv.sha256,
                )
            return

        self._check_materialized_mismatch(target, sv=sv, expected_kind=expected_kind)
        super().__init__(root=self.root, sort_lmdb_files=sort_lmdb_files)
        req.finalize = lambda: self._finalize_materialized_build(sv=sv, target=target, verify=req.verify)

    @property
    def processed_file_names(self) -> list[str]:
        names = list(self._balance.processed_file_names())
        if self._has_rewrite:
            names.append(self.rewrite_file_name)
        return names

    @property
    def rewrite_path(self) -> Path:
        if self.processed_dir is None:
            raise RuntimeError("LMDB rewrite requires the dataset to define `root`.")
        return Path(self.processed_dir) / self.rewrite_file_name

    @property
    def _process_lock_path(self) -> Path:
        if self.processed_dir is None:
            raise RuntimeError("LMDB artifact processing requires the dataset to define `root`.")
        return Path(self.processed_dir) / ".qlmdbdataset.process.lock"

    def _resolve_local_balance_indices(self) -> np.ndarray | None:
        if self._indices is None:
            return None
        if not self._balance_is_subview_local:
            return np.asarray(list(self._indices), dtype=np.int64)
        if self._indices is self._subview_source_indices:
            return None
        assert self._subview_source_indices is not None
        selected = np.asarray(list(self._indices), dtype=np.int64)
        if selected.size == 0:
            return np.empty(0, dtype=np.int64)
        src = self._subview_source_indices
        sort_order = np.argsort(src, kind="stable")
        sorted_src = src[sort_order]
        positions = np.searchsorted(sorted_src, selected)
        if np.any(positions >= sorted_src.size) or not np.array_equal(sorted_src[positions], selected):
            raise ValueError("Subset indices contain elements outside the active subview.")
        return np.ascontiguousarray(sort_order[positions], dtype=np.int64)

    @property
    def sample_costs(self) -> np.ndarray:
        """Return read-only costs aligned with the effective dataset index space."""
        if self._effective_costs_cache is None:
            costs = self._balance.sample_costs()
            if self._is_rewrite_active:
                costs = np.ascontiguousarray(costs[self._balance.sample_order()])
            local_indices = self._resolve_local_balance_indices()
            if local_indices is not None:
                costs = np.ascontiguousarray(costs[local_indices])
            costs.setflags(write=False)
            self._effective_costs_cache = costs
        return self._effective_costs_cache

    @property
    def sample_order(self) -> np.ndarray:
        """Return the read-only stable order for the effective dataset index space."""
        if self._effective_order_cache is None:
            if self._is_rewrite_active:
                materialization_order = self._balance.sample_order()
                full_order = np.arange(materialization_order.shape[0], dtype=np.int64)
            elif self._subview_materialized and self._has_rewrite:
                costs = self._balance.sample_costs()
                full_order = np.arange(costs.shape[0], dtype=np.int64)
            else:
                full_order = self._balance.sample_order()
            local_indices = self._resolve_local_balance_indices()
            if local_indices is None:
                order = full_order
            else:
                global_positions = np.empty(full_order.shape[0], dtype=np.int64)
                global_positions[full_order] = np.arange(full_order.shape[0], dtype=np.int64)
                order = np.argsort(global_positions[local_indices], kind="stable").astype(np.int64)
                order = np.ascontiguousarray(order)
            order.setflags(write=False)
            self._effective_order_cache = order
        return self._effective_order_cache

    def process(self) -> None:
        guard = _FileLockWriteGuard(
            self._process_lock_path,
            self.processed_files_exist,
        )
        guard.ensure(self._write_processed_artifacts)

    def _write_processed_artifacts(self) -> None:
        self._balance.process()
        if self._has_rewrite:
            self._materialize_rewrite_if_needed()

    @staticmethod
    def _open_sequential_environment(path: Path):
        return _ReadonlyEnvironmentLease(path, readahead=True)

    def _iter_source_blobs_sequential(self) -> Iterator[tuple[int, bytes]]:
        """Yield source blobs in cursor order while validating shard keys."""
        self._ensure_layout_loaded()
        shard_lengths = self._shard_lengths or ()
        source_start = 0
        for shard_idx, (path, shard_length) in enumerate(zip(self._source_lmdb_paths, shard_lengths, strict=True)):
            environment = self._open_sequential_environment(path)
            sample_count = 0
            try:
                with environment.begin(write=False) as transaction:
                    for key, blob in transaction.cursor().iternext(
                        keys=True,
                        values=True,
                    ):
                        if not key.isdigit():
                            continue
                        local_idx = int(key)
                        canonical_key = str(local_idx).encode("ascii")
                        if key != canonical_key:
                            raise RuntimeError(
                                f"Sequential rewrite requires canonical ASCII sample keys; found {key!r} in {path}"
                            )
                        if local_idx < 0 or local_idx >= shard_length:
                            raise RuntimeError(
                                f"Sample key {key!r} is outside shard {shard_idx} range [0, {shard_length}) in {path}"
                            )
                        sample_count += 1
                        yield source_start + local_idx, bytes(blob)
            finally:
                environment.close()
            if sample_count != shard_length:
                raise RuntimeError(f"Shard {path} contains {sample_count} canonical samples, expected {shard_length}")
            source_start += shard_length

    def _iter_sample_costs_sequential(self) -> Iterator[tuple[int, int | float]]:
        """Yield costs while exposing each cursor blob through indexed reads."""
        self._ensure_layout_loaded()
        if not self._cumulative_sizes or self._cumulative_sizes[-1] == 0:
            return
        for idx, blob in self._iter_source_blobs_sequential():
            with self._use_prefetched_raw_blob(idx, blob):
                cost = self.get_sample_cost(idx)
            yield idx, cost

    def to_dataloader(
        self,
        batch_size: int,
        *,
        shuffle: bool = True,
        drop_last: bool = False,
        pad: bool | None = None,
        num_workers: int = 0,
        pin_memory: bool = False,
        persistent_workers: bool = False,
        multiprocessing_context: str | BaseContext | None = None,
        collate_fn: Callable[[list[Any]], Any] | None = None,
        is_graph: bool | None = None,
    ) -> torch.utils.data.DataLoader:
        """Build a plain or balance-aware dataloader.

        Balanced loaders use the sampler's default strategy, independently of the
        dataset's balance_strategy and cached sample_order. ``pad`` defaults to
        ``True`` unless ``drop_last=True`` (where it resolves to ``False`` for
        compatibility with fixed-size training loaders).

        Args:
            batch_size: Number of samples assigned to each rank-local batch.
            shuffle: Whether to generate a seed- and epoch-dependent balanced order.
            drop_last: Whether to drop an incomplete global batch window.
            pad: Whether to repeat tail occurrences to equalize DDP steps. When omitted,
                defaults to True unless ``drop_last`` is enabled.
            num_workers: Number of dataloader worker processes.
            pin_memory: Whether dataloader workers should pin returned tensors.
            persistent_workers: Whether workers should remain alive between epochs.
            multiprocessing_context: Optional explicit worker start context. When omitted and
                workers are enabled, ``forkserver`` is preferred with ``spawn`` as fallback.
            collate_fn: Optional caller-provided batch collation function.
            is_graph: Optional per-loader override for graph collation.

        Returns:
            A configured PyTorch dataloader.

        Raises:
            ValueError: If batch or worker settings are invalid.
        """
        batch_size = int(batch_size)
        num_workers = int(num_workers)
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        if num_workers < 0:
            raise ValueError(f"num_workers must be non-negative, got {num_workers}")
        if persistent_workers and num_workers == 0:
            raise ValueError("persistent_workers=True requires num_workers > 0")
        worker_context = self._resolve_multiprocessing_context(
            num_workers,
            multiprocessing_context,
        )

        if pad is not None and not isinstance(pad, (bool, np.bool_)):
            raise TypeError(f"pad must be a boolean or None, got {pad!r}")

        graph_mode = self.is_graph if is_graph is None else bool(is_graph)
        if not self._balance.enabled:
            return qDictDataloader(
                dataset=self,
                batch_size=batch_size,
                shuffle=bool(shuffle),
                drop_last=bool(drop_last),
                num_workers=num_workers,
                pin_memory=bool(pin_memory),
                persistent_workers=bool(persistent_workers),
                multiprocessing_context=worker_context,
                collate_fn=collate_fn,
                is_graph=graph_mode,
            )

        effective_pad = (not bool(drop_last)) if pad is None else bool(pad)
        batch_sampler = BalancedBatchSampler(
            self.sample_costs,
            batch_size=batch_size,
            shuffle=bool(shuffle),
            seed=self.balance_seed,
            drop_last=bool(drop_last),
            pad=effective_pad,
        )
        return qDictDataloader(
            dataset=self,
            batch_size=None,
            batch_sampler=batch_sampler,
            num_workers=num_workers,
            pin_memory=bool(pin_memory),
            persistent_workers=bool(persistent_workers),
            multiprocessing_context=worker_context,
            collate_fn=collate_fn,
            is_graph=graph_mode,
        )

    @staticmethod
    def _resolve_multiprocessing_context(
        num_workers: int,
        context: str | BaseContext | None,
    ) -> str | BaseContext | None:
        if num_workers == 0:
            if context is not None:
                raise ValueError("multiprocessing_context requires num_workers > 0")
            return None
        if context is not None:
            return context

        available_methods = multiprocessing.get_all_start_methods()
        if "forkserver" in available_methods:
            return "forkserver"
        if "spawn" in available_methods:
            return "spawn"
        return None

    @property
    def _is_rewrite_active(self) -> bool:
        if self._subview_materialized:
            return False
        return self._has_rewrite and self._lmdb_paths == (self.rewrite_path,)

    @staticmethod
    def _load_cached_balance_costs(
        balance_meta_path: Path,
        *,
        key: str,
        expected_sha256: str | None,
        expected_len: int | None,
    ) -> np.ndarray | None:
        if not balance_meta_path.is_file():
            return None
        try:
            archive = np.load(balance_meta_path, allow_pickle=False)
        except (OSError, ValueError):
            return None
        if not isinstance(archive, np.lib.npyio.NpzFile):
            return None
        try:
            if key not in archive.files or "npz_sha256" not in archive.files:
                return None
            stored_sha = str(archive["npz_sha256"].item())
            if expected_sha256 is not None and stored_sha != expected_sha256:
                return None
            costs = np.asarray(archive[key], dtype=np.float64)
        except (OSError, ValueError, KeyError):
            return None
        finally:
            archive.close()
        if costs.ndim != 1 or not np.all(np.isfinite(costs)) or np.any(costs < 0):
            return None
        if expected_len is not None and costs.shape[0] != expected_len:
            return None
        costs = np.ascontiguousarray(costs)
        costs.setflags(write=False)
        return costs

    @classmethod
    def _is_materialized_ready(
        cls,
        target: Path,
        *,
        sv: qSubView,
        expected_kind: str,
        require_sample_costs: bool,
    ) -> bool:
        meta_path = target / "meta.json"
        data_lmdb = target / "data.lmdb"
        if not meta_path.is_file() or not data_lmdb.exists():
            return False
        meta = _read_meta_json(meta_path)
        if meta is None:
            return False
        if not (
            meta.get("kind") == expected_kind
            and meta.get("storage") == "lmdb"
            and meta.get("subview_id") == sv.id
            and meta.get("source_size") == sv.source_size
            and meta.get("npz_sha256") == sv.sha256
        ):
            return False
        if require_sample_costs:
            costs = cls._load_cached_balance_costs(
                target / "balance_meta.npz",
                key="sample_costs",
                expected_sha256=sv.sha256,
                expected_len=len(sv),
            )
            if costs is None:
                return False
        return True

    @staticmethod
    def _check_materialized_mismatch(target: Path, *, sv: qSubView, expected_kind: str) -> None:
        meta_path = target / "meta.json"
        if not meta_path.is_file():
            return
        meta = _read_meta_json(meta_path)
        if meta is not None:
            _validate_online_meta(meta, sv=sv, expected_kind=expected_kind, expected_storage="lmdb", target=target)

    def _compute_subview_logical_costs(self, source_indices: np.ndarray) -> np.ndarray:
        costs = np.empty(int(source_indices.shape[0]), dtype=np.float64)
        was_open = self._environments is not None
        try:
            for pos, idx in enumerate(source_indices):
                costs[pos] = _BalancedDatasetProvider._normalize_cost(
                    self.get_sample_cost(int(idx)),
                    int(idx),
                )
        finally:
            if not was_open:
                self.close()
        return costs

    def _cache_logical_costs(
        self,
        *,
        target: Path | None,
        npz_sha256: str,
        indices_to_scan: np.ndarray,
        expected_len: int,
    ) -> np.ndarray:
        cached = (
            self._load_cached_balance_costs(
                target / "balance_meta.npz",
                key="logical_costs",
                expected_sha256=npz_sha256,
                expected_len=expected_len,
            )
            if target is not None
            else None
        )
        if cached is not None:
            return cached

        if target is None:
            warnings.warn(
                "No target directory available for subview balance_meta.npz; keeping logical_costs in memory.",
                UserWarning,
                stacklevel=2,
            )
            return self._compute_subview_logical_costs(indices_to_scan)

        meta_path = target / "meta.json"
        if meta_path.is_file():
            existing_meta = _read_meta_json(meta_path)
            if existing_meta is not None and existing_meta.get("npz_sha256") != npz_sha256:
                warnings.warn(
                    f"Existing {meta_path} has a different npz_sha256; keeping logical_costs in memory without modifying {target}.",
                    UserWarning,
                    stacklevel=2,
                )
                return self._compute_subview_logical_costs(indices_to_scan)

        subviews_root = (Path(self.processed_dir) / "subviews") if self.processed_dir is not None else None
        _ensure_no_subview_dir_collision(target, subviews_root)

        def is_ready() -> bool:
            return (
                self._load_cached_balance_costs(
                    target / "balance_meta.npz",
                    key="logical_costs",
                    expected_sha256=npz_sha256,
                    expected_len=expected_len,
                )
                is not None
            )

        computed_holder: list[np.ndarray] = []

        def writer() -> None:
            _ensure_no_subview_dir_collision(target, subviews_root)
            logical_costs = self._compute_subview_logical_costs(indices_to_scan)
            arrays: dict[str, np.ndarray] = {
                "logical_costs": logical_costs,
                "npz_sha256": np.array(npz_sha256),
            }
            existing_sample = self._load_cached_balance_costs(
                target / "balance_meta.npz",
                key="sample_costs",
                expected_sha256=npz_sha256,
                expected_len=expected_len,
            )
            if existing_sample is not None:
                arrays["sample_costs"] = existing_sample
            target.mkdir(parents=True, exist_ok=True)
            _BalancedDatasetProvider._atomic_save_npz(target / "balance_meta.npz", **arrays)
            computed_holder.append(logical_costs)

        try:
            guard = _FileLockWriteGuard(target.parent / f".lock.{target.name}", is_ready)
            wrote = guard.ensure(writer)
        except OSError as exc:
            warnings.warn(
                f"Unable to cache subview balance_meta.npz at {target} ({exc}); keeping logical_costs in memory.",
                UserWarning,
                stacklevel=2,
            )
            return self._compute_subview_logical_costs(indices_to_scan)

        if wrote and computed_holder:
            return computed_holder[0]
        loaded = self._load_cached_balance_costs(
            target / "balance_meta.npz",
            key="logical_costs",
            expected_sha256=npz_sha256,
            expected_len=expected_len,
        )
        assert loaded is not None
        return loaded

    def _finalize_subview_view(self, *, sv: qSubView, target: Path | None, verify: bool) -> None:
        if verify:
            sv.verify_against_dataset(self)
        if not self._has_balance:
            return
        logical_costs = self._cache_logical_costs(
            target=target,
            npz_sha256=sv.sha256,
            indices_to_scan=sv.indices,
            expected_len=len(sv),
        )
        self._balance = _BalancedDatasetProvider(
            host=self,
            enabled=True,
            is_graph=self.is_graph,
            balance_seed=self.balance_seed,
            balance_strategy=self.balance_strategy,
            precomputed_costs=logical_costs,
        )

    def _finalize_materialized_runtime_balance(self, *, target: Path, npz_sha256: str) -> None:
        total = self.len()
        logical_costs = self._cache_logical_costs(
            target=target,
            npz_sha256=npz_sha256,
            indices_to_scan=np.arange(total, dtype=np.int64),
            expected_len=total,
        )
        self._balance = _BalancedDatasetProvider(
            host=self,
            enabled=True,
            is_graph=self.is_graph,
            balance_seed=self.balance_seed,
            balance_strategy=self.balance_strategy,
            precomputed_costs=logical_costs,
        )

    def _estimate_subview_lmdb_map_size(self, src_indices: np.ndarray) -> int:
        total = int(src_indices.shape[0])
        if total == 0:
            return 1 << 20
        sample_count = min(256, total)
        positions = np.linspace(0, total - 1, num=sample_count, dtype=np.int64)
        was_open = self._environments is not None
        total_bytes = 0
        try:
            for pos in positions:
                total_bytes += len(self.get_raw_blob(int(src_indices[int(pos)])))
        finally:
            if not was_open:
                self.close()
        avg_bytes = total_bytes / sample_count
        return max(64 << 20, int(avg_bytes * total * 4.0) + (64 << 20))

    def _write_subview_lmdb(self, dest_lmdb: Path, src_indices: np.ndarray) -> None:
        total = int(src_indices.shape[0])
        map_size = self._estimate_subview_lmdb_map_size(src_indices)
        environment = None
        transaction = None
        was_open = self._environments is not None
        try:
            environment = lmdb.open(
                str(dest_lmdb),
                subdir=False,
                map_size=map_size,
                readonly=False,
                lock=True,
                readahead=False,
                meminit=False,
                max_readers=1,
            )
            chunk_size = 1000
            start = 0
            while start < total:
                end = min(start + chunk_size, total)
                transaction = environment.begin(write=True)
                try:
                    for new_idx in range(start, end):
                        blob = self.get_raw_blob(int(src_indices[new_idx]))
                        transaction.put(str(new_idx).encode("ascii"), blob)
                    transaction.commit()
                    transaction = None
                    start = end
                except Exception as exc:
                    if transaction is not None:
                        transaction.abort()
                        transaction = None
                    if exc.__class__.__name__ == "MapFullError":
                        map_size *= 2
                        environment.set_mapsize(map_size)
                        continue
                    raise

            while True:
                transaction = environment.begin(write=True)
                try:
                    transaction.put(b"length", pickle.dumps(total))
                    transaction.commit()
                    transaction = None
                    break
                except Exception as exc:
                    if transaction is not None:
                        transaction.abort()
                        transaction = None
                    if exc.__class__.__name__ == "MapFullError":
                        map_size *= 2
                        environment.set_mapsize(map_size)
                        continue
                    raise

            environment.sync()
            environment.close()
            environment = None
        finally:
            if transaction is not None:
                transaction.abort()
            if environment is not None:
                environment.close()
            if not was_open:
                self.close()
            Path(f"{dest_lmdb}-lock").unlink(missing_ok=True)

    def _finalize_materialized_build(self, *, sv: qSubView, target: Path, verify: bool) -> None:
        if verify:
            sv.verify_against_dataset(self)

        expected_kind = "rewrite" if self._has_rewrite else "view"
        subviews_root = (Path(self.processed_dir) / "subviews") if self.processed_dir is not None else None

        def is_ready() -> bool:
            return self._is_materialized_ready(
                target,
                sv=sv,
                expected_kind=expected_kind,
                require_sample_costs=self._has_rewrite,
            )

        def check_existing_mismatch() -> None:
            self._check_materialized_mismatch(target, sv=sv, expected_kind=expected_kind)

        def build_into_staging(staging: Path) -> tuple[np.ndarray | None, np.ndarray | None]:
            existing_logical = self._load_cached_balance_costs(
                target / "balance_meta.npz",
                key="logical_costs",
                expected_sha256=sv.sha256,
                expected_len=len(sv),
            )
            logical_costs: np.ndarray | None = existing_logical
            sample_costs: np.ndarray | None = None

            if self._has_rewrite:
                if logical_costs is None:
                    logical_costs = self._compute_subview_logical_costs(sv.indices)
                perm = compute_global_even_sort_order(
                    logical_costs,
                    seed=self.balance_seed,
                    strategy=self.balance_strategy,
                )
                sample_costs = np.ascontiguousarray(logical_costs[perm], dtype=np.float64)
                _BalancedDatasetProvider._atomic_save_npz(
                    staging / "balance_meta.npz",
                    logical_costs=logical_costs,
                    sample_costs=sample_costs,
                    npz_sha256=np.array(sv.sha256),
                )
                write_src_indices = sv.indices[perm]
            else:
                write_src_indices = sv.indices
                if self.balance_mode == "runtime":
                    if logical_costs is None:
                        logical_costs = self._compute_subview_logical_costs(sv.indices)
                    _BalancedDatasetProvider._atomic_save_npz(
                        staging / "balance_meta.npz",
                        logical_costs=logical_costs,
                        npz_sha256=np.array(sv.sha256),
                    )
                elif logical_costs is not None:
                    _BalancedDatasetProvider._atomic_save_npz(
                        staging / "balance_meta.npz",
                        logical_costs=logical_costs,
                        npz_sha256=np.array(sv.sha256),
                    )

            self._write_subview_lmdb(staging / "data.lmdb", write_src_indices)
            _atomic_write_text(
                staging / "meta.json",
                json.dumps(
                    _build_meta_payload(
                        kind=expected_kind,
                        storage="lmdb",
                        sv=sv,
                        balance_strategy=self.balance_strategy,
                        balance_seed=self.balance_seed,
                    ),
                    indent=2,
                ),
            )
            return logical_costs, sample_costs

        wrote, built_costs = _materialize_under_lock(
            target=target,
            subviews_root=subviews_root,
            is_ready=is_ready,
            check_existing_mismatch=check_existing_mismatch,
            build_into_staging=build_into_staging,
        )

        self._set_lmdb_paths((target / "data.lmdb",))
        self._indices = None
        self._subview_materialized = True
        self._balance_is_subview_local = False
        self._subview_source_indices = None
        self._effective_costs_cache = None
        self._effective_order_cache = None

        if self._has_rewrite:
            sample_costs = built_costs[1] if wrote and built_costs is not None else None
            if sample_costs is None:
                sample_costs = self._load_cached_balance_costs(
                    target / "balance_meta.npz",
                    key="sample_costs",
                    expected_sha256=sv.sha256,
                    expected_len=len(sv),
                )
            assert sample_costs is not None
            self._balance = _BalancedDatasetProvider(
                host=self,
                enabled=True,
                is_graph=self.is_graph,
                balance_seed=self.balance_seed,
                balance_strategy=self.balance_strategy,
                precomputed_costs=sample_costs,
            )
        elif self.balance_mode == "runtime":
            logical_costs = built_costs[0] if wrote and built_costs is not None else None
            if logical_costs is None:
                self._finalize_materialized_runtime_balance(
                    target=target,
                    npz_sha256=sv.sha256,
                )
            else:
                self._balance = _BalancedDatasetProvider(
                    host=self,
                    enabled=True,
                    is_graph=self.is_graph,
                    balance_seed=self.balance_seed,
                    balance_strategy=self.balance_strategy,
                    precomputed_costs=logical_costs,
                )

    def _materialize_rewrite_if_needed(self) -> None:
        if self.rewrite_path.exists():
            self._activate_rewrite()
            return

        order = self._balance.sample_order()
        if self._uses_staged_rewrite:
            self._materialize_rewrite_sequential_staged(order)
            return

        target_path = self.rewrite_path
        target_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = target_path.with_name(f".{target_path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
        temporary_lock_path = Path(f"{temporary_path}-lock")
        map_size = self._estimate_rewrite_map_size()
        environment = None
        transaction = None
        try:
            environment = lmdb.open(
                str(temporary_path),
                subdir=False,
                map_size=map_size,
                readonly=False,
                lock=True,
                readahead=False,
                meminit=False,
                max_readers=1,
            )
            transaction = environment.begin(write=True)
            progress = tqdm(
                enumerate(order),
                total=int(order.shape[0]),
                desc="Rewrite LMDB",
                unit="sample",
                disable=None,
            )
            for new_idx, source_idx in progress:
                transaction.put(
                    str(new_idx).encode("ascii"),
                    self.get_raw_blob(int(source_idx)),
                )
                if (new_idx + 1) % 1000 == 0:
                    transaction.commit()
                    transaction = environment.begin(write=True)
            transaction.put(b"length", pickle.dumps(int(order.shape[0])))
            transaction.commit()
            transaction = None
            environment.sync()
            environment.close()
            environment = None
            self.close()

            if target_path.exists():
                raise FileExistsError(f"LMDB rewrite already exists: {target_path}")
            temporary_path.replace(target_path)
        except Exception as exc:
            raise RuntimeError(f"Failed to materialize rewritten LMDB at {target_path}") from exc
        finally:
            if transaction is not None:
                transaction.abort()
            if environment is not None:
                environment.close()
            self.close()
            temporary_path.unlink(missing_ok=True)
            temporary_lock_path.unlink(missing_ok=True)

        self._activate_rewrite()

    @property
    def _staged_workspace(self) -> Path:
        """Return the isolated temporary workspace for this rewrite target."""
        if self.rewrite_staging_dir is None:
            raise RuntimeError("staged rewrite requires rewrite_staging_dir")
        target = str(self.rewrite_path.absolute()).encode("utf-8")
        digest = hashlib.sha256(target).hexdigest()[:20]
        return self.rewrite_staging_dir / f"qlmdbdataset-{digest}"

    @staticmethod
    def _remove_path(path: Path) -> None:
        """Remove a controlled temporary file or directory if it exists."""
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
        else:
            path.unlink(missing_ok=True)

    def _prepare_staged_workspace(self) -> None:
        """Create and clean the staged workspace before any payload is moved."""
        workspace = self._staged_workspace
        workspace.mkdir(parents=True, exist_ok=True)
        residuals: list[Path] = []

        for path in workspace.iterdir():
            if path.name.startswith(("staging-", "inverse-")):
                try:
                    self._remove_path(path)
                except Exception:
                    residuals.append(path)

        target_dir = self.rewrite_path.parent
        digest = workspace.name.removeprefix("qlmdbdataset-")
        final_prefix = f".{self.rewrite_path.name}.{digest}."
        for path in target_dir.glob(f"{final_prefix}*"):
            try:
                self._remove_path(path)
            except Exception:
                residuals.append(path)

        if residuals:
            formatted = ", ".join(str(path) for path in residuals)
            raise RuntimeError(f"Unable to clean stale staged rewrite assets before building: {formatted}")
        self._ensure_layout_loaded()
        if not self._cumulative_sizes or self._cumulative_sizes[-1] == 0:
            return
        self._check_staged_space()

    def _check_staged_space(self) -> None:
        """Perform a conservative free-space check for staged and final LMDBs."""
        if self.rewrite_staging_dir is None:
            raise RuntimeError("staged rewrite requires rewrite_staging_dir")
        staging_dir = self.rewrite_staging_dir
        staging_dir.mkdir(parents=True, exist_ok=True)
        processed_dir = self.rewrite_path.parent
        processed_dir.mkdir(parents=True, exist_ok=True)

        map_size = self._estimate_rewrite_map_size()
        self._ensure_layout_loaded()
        total = int(self._cumulative_sizes[-1] if self._cumulative_sizes else 0)
        inverse_bytes = total * np.dtype(np.int64).itemsize
        overhead = 64 << 20
        staging_required = map_size + inverse_bytes + overhead
        final_required = map_size + overhead

        checks = [(staging_dir, staging_required), (processed_dir, final_required)]
        try:
            staging_device = staging_dir.stat().st_dev
            processed_device = processed_dir.stat().st_dev
        except OSError:
            staging_device = processed_device = None
        if staging_device is not None and staging_device == processed_device:
            checks = [(staging_dir, staging_required + final_required)]

        for directory, required in checks:
            free = shutil.disk_usage(directory).free
            if free < required:
                raise OSError(
                    "Insufficient free space for staged rewrite at "
                    f"{directory}: requires at least {required} bytes, has {free}"
                )

    def _create_inverse_map(self, order: np.ndarray) -> tuple[Path, np.memmap | None]:
        """Create a source-indexed inverse permutation in a temporary memmap."""
        total = int(order.shape[0])
        if total >= 2**64:
            raise ValueError("Staged rewrite supports fewer than 2**64 samples")
        if total == 0:
            return self._staged_workspace / "inverse-empty.mmap", None
        if order.ndim != 1:
            raise RuntimeError(f"Balance order must be 1D, got {order.shape}")
        if order.min(initial=0) != 0 or order.max(initial=-1) != total - 1:
            raise RuntimeError("Balance order does not cover the source index range")
        inverse_path = self._staged_workspace / f"inverse-{os.getpid()}-{uuid.uuid4().hex}.mmap"
        inverse = None
        try:
            inverse = np.memmap(inverse_path, dtype=np.int64, mode="w+", shape=(total,))
            inverse[np.asarray(order, dtype=np.int64)] = np.arange(total, dtype=np.int64)
            inverse.flush()
            return inverse_path, inverse
        except Exception:
            if inverse is not None:
                try:
                    inverse._mmap.close()
                except Exception:
                    pass
            inverse_path.unlink(missing_ok=True)
            raise

    def _stage_source_blobs(self, inverse: np.memmap, total: int) -> tuple[Path, int]:
        """Scan source shards once and write blobs keyed by target index."""
        if total >= 2**64:
            raise ValueError("Staged rewrite supports fewer than 2**64 samples")
        workspace = self._staged_workspace
        staging_path = workspace / f"staging-{os.getpid()}-{uuid.uuid4().hex}.lmdb"
        map_size = self._estimate_rewrite_map_size()
        environment = None
        transaction = None
        staged_count = 0
        batch_count = 0
        batch_bytes = 0
        succeeded = False
        try:
            environment = lmdb.open(
                str(staging_path),
                subdir=False,
                map_size=map_size,
                readonly=False,
                lock=True,
                readahead=False,
                meminit=False,
                max_readers=1,
            )
            transaction = environment.begin(write=True)
            for source_idx, blob in self._iter_source_blobs_sequential():
                if source_idx < 0 or source_idx >= total:
                    raise RuntimeError(f"Source index {source_idx} is outside [0, {total})")
                target_idx = int(inverse[source_idx])
                if target_idx < 0 or target_idx >= total:
                    raise RuntimeError(f"Invalid target index {target_idx} for source {source_idx}")
                stage_key = target_idx.to_bytes(8, "big")
                if not transaction.put(stage_key, bytes(blob), overwrite=False):
                    raise RuntimeError(f"Duplicate staging key for target index {target_idx}")
                staged_count += 1
                batch_count += 1
                batch_bytes += len(blob)
                if batch_count >= 1000 or batch_bytes >= (64 << 20):
                    transaction.commit()
                    transaction = environment.begin(write=True)
                    batch_count = 0
                    batch_bytes = 0
            if transaction is not None:
                transaction.commit()
                transaction = None
            if staged_count != total:
                raise RuntimeError(f"Staging contains {staged_count} samples, expected {total}")
            environment.sync()
            environment.close()
            environment = None
            succeeded = True
            return staging_path, staged_count
        except Exception as exc:
            if exc.__class__.__name__ == "MapFullError":
                raise RuntimeError(f"Staging LMDB map is full (estimated map_size={map_size})") from exc
            raise
        finally:
            if transaction is not None:
                transaction.abort()
            if environment is not None:
                environment.close()
            if not succeeded:
                self._remove_path(staging_path)
                self._remove_path(Path(f"{staging_path}-lock"))

    def _write_final_from_staging(self, staging_path: Path, total: int) -> Path:
        """Validate staging continuity and stream it into the public LMDB format."""
        target_path = self.rewrite_path
        digest = self._staged_workspace.name.removeprefix("qlmdbdataset-")
        temporary_path = target_path.with_name(f".{target_path.name}.{digest}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
        temporary_lock_path = Path(f"{temporary_path}-lock")
        source_environment = None
        final_environment = None
        transaction = None
        expected_idx = 0
        final_map_size = self._estimate_rewrite_map_size()
        try:
            source_environment = self._open_sequential_environment(staging_path)
            final_environment = lmdb.open(
                str(temporary_path),
                subdir=False,
                map_size=final_map_size,
                readonly=False,
                lock=True,
                readahead=False,
                meminit=False,
                max_readers=1,
            )
            transaction = final_environment.begin(write=True)
            with source_environment.begin(write=False) as source_transaction:
                for key, blob in source_transaction.cursor().iternext(keys=True, values=True):
                    if key == b"length":
                        raise RuntimeError("Staging contains reserved key b'length'")
                    if len(key) != 8:
                        raise RuntimeError(f"Invalid staging key {key!r}")
                    actual_idx = int.from_bytes(key, "big")
                    if actual_idx != expected_idx:
                        raise RuntimeError(
                            f"Staging key continuity violation: expected {expected_idx}, found {actual_idx}"
                        )
                    transaction.put(str(expected_idx).encode("ascii"), bytes(blob))
                    expected_idx += 1
                    if expected_idx % 1000 == 0:
                        transaction.commit()
                        transaction = final_environment.begin(write=True)
            if expected_idx != total:
                raise RuntimeError(f"Staging contains {expected_idx} samples, expected {total}")
            transaction.put(b"length", pickle.dumps(total))
            transaction.commit()
            transaction = None
            final_environment.sync()
            final_environment.close()
            final_environment = None
            source_environment.close()
            source_environment = None
            if target_path.exists():
                raise FileExistsError(f"LMDB rewrite already exists: {target_path}")
            temporary_path.replace(target_path)
            return temporary_path
        except Exception as exc:
            if exc.__class__.__name__ == "MapFullError":
                raise RuntimeError(f"Final rewrite LMDB map is full (estimated map_size={final_map_size})") from exc
            raise
        finally:
            if transaction is not None:
                transaction.abort()
            if source_environment is not None:
                source_environment.close()
            if final_environment is not None:
                final_environment.close()
            temporary_path.unlink(missing_ok=True)
            temporary_lock_path.unlink(missing_ok=True)

    def _materialize_empty_rewrite(self) -> None:
        """Publish an empty rewrite without creating inverse or staging assets."""
        target_path = self.rewrite_path
        target_path.parent.mkdir(parents=True, exist_ok=True)
        digest = self._staged_workspace.name.removeprefix("qlmdbdataset-")
        temporary_path = target_path.with_name(f".{target_path.name}.{digest}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
        environment = None
        transaction = None
        try:
            environment = lmdb.open(
                str(temporary_path),
                subdir=False,
                map_size=1 << 20,
                readonly=False,
                lock=True,
                readahead=False,
                meminit=False,
                max_readers=1,
            )
            transaction = environment.begin(write=True)
            transaction.put(b"length", pickle.dumps(0))
            transaction.commit()
            transaction = None
            environment.sync()
            environment.close()
            environment = None
            if target_path.exists():
                raise FileExistsError(f"LMDB rewrite already exists: {target_path}")
            temporary_path.replace(target_path)
        finally:
            if transaction is not None:
                transaction.abort()
            if environment is not None:
                environment.close()
            temporary_path.unlink(missing_ok=True)
            Path(f"{temporary_path}-lock").unlink(missing_ok=True)

    def _materialize_rewrite_sequential_staged(self, order: np.ndarray) -> None:
        """Materialize rewrite using sequential source scans and one staging LMDB."""
        self._prepare_staged_workspace()
        total = int(order.shape[0])
        if total == 0:
            self._materialize_empty_rewrite()
            self._activate_rewrite()
            return

        inverse_path = self._staged_workspace / "inverse-uncreated.mmap"
        inverse: np.memmap | None = None
        staging_path: Path | None = None
        build_error: RuntimeError | None = None
        try:
            inverse_path, inverse = self._create_inverse_map(order)
            assert inverse is not None
            staging_path, staged_count = self._stage_source_blobs(inverse, total)
            if staged_count != total:
                raise RuntimeError(f"Staging count {staged_count} != expected {total}")
            self._write_final_from_staging(staging_path, total)
        except Exception as exc:
            build_error = RuntimeError(f"Failed to materialize staged rewritten LMDB at {self.rewrite_path}")
            build_error.__cause__ = exc
        finally:
            cleanup_errors: list[str] = []
            if inverse is not None:
                try:
                    inverse.flush()
                    inverse._mmap.close()
                except Exception as exc:
                    cleanup_errors.append(f"{inverse_path}: {exc}")
            for path in (
                (staging_path if staging_path is not None else None),
                (Path(f"{staging_path}-lock") if staging_path is not None else None),
                inverse_path,
            ):
                if path is None:
                    continue
                try:
                    self._remove_path(path)
                except Exception as exc:
                    cleanup_errors.append(f"{path}: {exc}")
            if cleanup_errors:
                message = "Staged rewrite cleanup left residual assets: " + "; ".join(cleanup_errors)
                if build_error is None:
                    build_error = RuntimeError(message)
                else:
                    build_error.add_note(message)
        if build_error is not None:
            raise build_error
        self._activate_rewrite()

    def _estimate_rewrite_map_size(self) -> int:
        source_size = 0
        for path in self._source_lmdb_paths:
            data_path = path / "data.mdb" if path.is_dir() else path
            source_size += data_path.stat().st_size
        return max(1 << 30, int(source_size * 1.5) + (64 << 20))

    def _activate_rewrite(self) -> None:
        self._set_lmdb_paths((self.rewrite_path,))
        self._effective_costs_cache = None
        self._effective_order_cache = None
